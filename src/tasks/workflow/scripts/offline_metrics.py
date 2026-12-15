"""
offline_metrics.py
------------------
Metrics of the offline filtering (change offline-filter-spatial-metrics, design of
2026-12-09, population by sectors and shape of 2026-12-10). Two steps (design D1):

  compute    reads the offline store (output/sampling/store), one row per
             simulation:
               initial_cells   cells at frame 0
               live_cells      live cells at the final frame (frame 36, t = 2160 min)
               live_s0..live_s8  live cells in the 9 sectors (3x3) of the domain
               centroid_x_um   centroid of the live cells (um, 2 decimals); empty if 0 live
               centroid_y_um
               aggregates      connected components of the contact graph of the live cells
                               (centres at distance <= contact_um) with >= min_cells cells
               elongation      1 - b^2/a^2 of the ellipse of the cells of these aggregates,
                               all together (4 decimals); empty without aggregates
             Live cells and sectors are checked against the store index.
             The result does not depend on any threshold. It writes
             <out>/parts/<parameters id>/<attempt>.csv.gz (one per attempt,
             resumable: D11), then <out>/per_simulation.csv.gz and
             <out>/parameters.json.

  summarize  from the per-simulation table (rounded values, the released ones: D5)
             the four metrics per model (D6), sigma with ddof = 0 over the contexts:
               population     per sector, sigma of live_sk/(initial/9) over the 215 contexts
                              (extinct = 0); passes with enough sectors above threshold
               position       standard distance sqrt(sx^2 + sy^2) of the context
                              centroids, only over contexts with mean_r live >= minimum;
                              not evaluable if these contexts are fewer than the minimum
               fragmentation  sigma of the number of aggregates over the 215 contexts (extinct = 0)
               shape          sigma of elongation over contexts with at least one aggregate;
                              not evaluable if these contexts are fewer than the minimum
             Passes if value >= threshold; recommended = OR,
             passes_all_metrics = AND (information only).

No random operation: output identical byte by byte across runs and with
any number of processes (D10).
"""

import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from initial_positions import SECTOR_DOMAIN_HALF, SECTOR_GRID  # noqa: E402

VERSION = "offline_metrics 3"

# --------------------------------------------------------------------------- constants
HALF = float(SECTOR_DOMAIN_HALF)      # 206 um
GRID = int(SECTOR_GRID)               # 3
N_SECTORS = GRID * GRID
SIDE = 2 * HALF / GRID
N_FRAMES = 37                         # frames 0..36, max_time 2160 min, every 60 min
CONTACT_TOLERANCE = 1e-6              # relative: a pair at exactly contact_um is in contact
CENTROID_DECIMALS = 2                 # precision of the store (D5)
ELONGATION_DECIMALS = 4

SECTOR_COLS = [f"s{k}" for k in range(N_SECTORS)]
LIVE_SECTOR_COLS = [f"live_s{k}" for k in range(N_SECTORS)]
COLUMNS = (["subject", "context", "replicate", "initial_cells", "live_cells"] + LIVE_SECTOR_COLS
           + ["centroid_x_um", "centroid_y_um", "aggregates", "elongation"])

STORE_SUFFIX = ".jsonl.gz"
INDEX_SUFFIX = ".index.csv"
PARTS = "parts"
PER_SIMULATION = "per_simulation.csv.gz"
PARAMETERS = "parameters.json"


class MetricsError(RuntimeError):
    pass


def check_measurement_params(contact_um, min_cells):
    if contact_um is None or not float(contact_um) > 0:
        raise ValueError(f"offline_filter.fragmentation_contact_um = {contact_um!r}: a number > 0 is required")
    if min_cells is None or float(min_cells) != int(float(min_cells)) or int(float(min_cells)) < 1:
        raise ValueError(f"offline_filter.fragmentation_min_cells = {min_cells!r}: an integer >= 1 is required")
    return float(contact_um), int(float(min_cells))


def parameters(contact_um, min_cells):
    return {"version": VERSION, "domain_half_um": HALF, "final_frame": N_FRAMES - 1,
            "n_frames": N_FRAMES, "live_phase_code": "a",
            "fragmentation_contact_um": contact_um, "fragmentation_min_cells": min_cells,
            "contact_tolerance_relative": CONTACT_TOLERANCE,
            "centroid_decimals": CENTROID_DECIMALS, "elongation_decimals": ELONGATION_DECIMALS}


def parameters_text(contact_um, min_cells):
    return json.dumps(parameters(contact_um, min_cells), indent=2) + "\n"


def parts_path(out_dir, contact_um, min_cells):
    """Folder of the parts of this measurement (D11): different versions and parameters have
    different folders, so a resume never reuses parts of another measurement."""
    return os.path.join(out_dir, PARTS,
                        hashlib.sha256(parameters_text(contact_um, min_cells).encode()).hexdigest()[:12])


# --------------------------------------------------------------------------- measurements
def sectors(x, y):
    i = np.clip(((x + HALF) // SIDE).astype(int), 0, GRID - 1)
    j = np.clip(((y + HALF) // SIDE).astype(int), 0, GRID - 1)
    return np.bincount(j * GRID + i, minlength=N_SECTORS)


def aggregates(x, y, contact_um, min_cells):
    """Connected components of the contact graph (centres at distance <= contact_um,
    relative tolerance CONTACT_TOLERANCE) with at least min_cells cells: how many there are and
    which cells belong to them (mask)."""
    n = len(x)
    if n < min_cells:
        return 0, np.zeros(n, bool)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(contact_um * (1 + CONTACT_TOLERANCE),
                                                         output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    counted = np.bincount(labels) >= min_cells
    return int(counted.sum()), counted[labels]


def elongation(x, y):
    """1 - b^2/a^2, with a^2 and b^2 the larger and smaller eigenvalues of the covariance of
    the positions: 0 = round, close to 1 = a line. Closed form for the 2x2 matrix."""
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = (dx * dx).mean(), (dy * dy).mean(), (dx * dy).mean()
    t, d = sxx + syy, np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2)
    if not t > 0:
        raise MetricsError("elongation: all cells at the same point")
    return 2 * d / (t + d)


def _fmt(v, nd):
    return "" if v is None else f"{round(float(v), nd):.{nd}f}"


def measure_record(rec, contact_um, min_cells):
    """(subject, context, replicate), live cells and sectors of the last saved frame (for the
    check against the index), table row as strings."""
    job = rec["job"]
    try:
        s, rest = job.replace("subject_", "", 1).split("_context_")
        c, r = rest.split("_rep_")
        s, c, r = int(s), int(c), int(r)
    except ValueError:
        raise MetricsError(f"unexpected job name: {job!r}")
    frames = rec["frames"]
    initial = len(frames[0][1])
    _, _ids, xs, ys, codes = frames[-1]
    alive = np.frombuffer(codes.encode(), np.uint8) == ord("a")
    x = np.asarray(xs, float)[alive] / 100
    y = np.asarray(ys, float)[alive] / 100
    last_live = len(x)
    last_sec = sectors(x, y) if len(x) else np.zeros(N_SECTORS, int)
    if len(frames) != N_FRAMES:          # fewer frames than expected: extinct at the final frame
        x, y = x[:0], y[:0]
    n = len(x)
    final_sec = sectors(x, y) if n else np.zeros(N_SECTORS, int)
    n_agg, member = aggregates(x, y, contact_um, min_cells)
    try:
        elong = elongation(x[member], y[member]) if n_agg else None
    except MetricsError as e:
        raise MetricsError(f"{job}: {e}")
    cx = cy = None
    if n >= 1:
        cx, cy = x.mean(), y.mean()
    row = ([str(s), str(c), str(r), str(initial), str(n)] + [str(v) for v in final_sec]
           + [_fmt(cx, CENTROID_DECIMALS), _fmt(cy, CENTROID_DECIMALS), str(n_agg),
              _fmt(elong, ELONGATION_DECIMALS)])
    return (s, c, r), last_live, last_sec, row


def _gzip_writer(path):
    """Gzip text reproducible byte by byte: date 0 and no file name in the header (D10)."""
    import io
    return io.TextIOWrapper(gzip.GzipFile(filename="", mode="wb", fileobj=open(path, "wb"), mtime=0),
                            encoding="utf-8", newline="")


def attempt_names(store_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(store_dir, "*" + INDEX_SUFFIX))):
        name = os.path.basename(p)[:-len(INDEX_SUFFIX)]
        if os.path.isfile(os.path.join(store_dir, name + STORE_SUFFIX)):
            out.append(name)
    return out


def measure_attempt(store_dir, name, parts_dir, contact_um, min_cells):
    """Measures one attempt and writes its part (tmp + rename). Error, and no part,
    if the measured live cells or sectors do not match the index or if store and index do not have
    the same jobs."""
    with open(os.path.join(store_dir, name + INDEX_SUFFIX), newline="") as f:
        idx = {row["job"]: row for row in csv.DictReader(f)}
    rows, seen = [], set()
    with gzip.open(os.path.join(store_dir, name + STORE_SUFFIX), "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            job = rec["job"]
            if job in seen:
                raise MetricsError(f"{name}: {job} appears twice in the store")
            seen.add(job)
            if job not in idx:
                raise MetricsError(f"{name}: {job} is in the store but not in the index")
            _key, last_live, last_sec, row = measure_record(rec, contact_um, min_cells)
            if last_live != int(idx[job]["live_last"]):
                raise MetricsError(f"{name}: {job}: measured live cells {last_live} != index {idx[job]['live_last']}")
            want = [int(idx[job][c]) for c in SECTOR_COLS]
            if last_sec.tolist() != want:
                raise MetricsError(f"{name}: {job}: measured sectors {last_sec.tolist()} != index {want}")
            rows.append(row)
    missing = set(idx) - seen
    if missing:
        raise MetricsError(f"{name}: {len(missing)} jobs in the index but not in the store, e.g. {sorted(missing)[0]}")
    os.makedirs(parts_dir, exist_ok=True)
    final = os.path.join(parts_dir, name + ".csv.gz")
    tmp = final + ".tmp"
    with _gzip_writer(tmp) as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    os.replace(tmp, final)
    return name, len(rows)


def _measure_job(args):
    return measure_attempt(*args)


def expected_jobs(subjects_csv, n_contexts, replicates):
    with open(subjects_csv, newline="") as f:
        n_subjects = sum(1 for _ in csv.DictReader(f))
    return {(s, c, r) for s in range(n_subjects) for c in range(n_contexts) for r in range(replicates)}


def merge_parts(parts_dir, names, out_csv, expected):
    """Merges the parts into out_csv sorted by (model, context, replicate). Error if
    a simulation is missing or appears twice."""
    rows, where = [], {}
    for name in names:
        with gzip.open(os.path.join(parts_dir, name + ".csv.gz"), "rt", encoding="utf-8", newline="") as f:
            rd = csv.reader(f)
            if next(rd) != COLUMNS:
                raise MetricsError(f"{name}: header of the part differs from {COLUMNS}")
            for row in rd:
                key = (int(row[0]), int(row[1]), int(row[2]))
                if key in where:
                    raise MetricsError(f"subject_{key[0]}_context_{key[1]}_rep_{key[2]} appears in "
                                       f"{where[key]} and in {name}")
                where[key] = name
                rows.append((key, row))
    missing = expected - set(where)
    if missing:
        k = sorted(missing)[0]
        raise MetricsError(f"{len(missing)} missing simulations, e.g. subject_{k[0]}_context_{k[1]}_rep_{k[2]}")
    extra = set(where) - expected
    if extra:
        k = sorted(extra)[0]
        raise MetricsError(f"{len(extra)} simulations outside the campaign, e.g. subject_{k[0]}_context_{k[1]}_rep_{k[2]}")
    rows.sort(key=lambda kr: kr[0])
    tmp = out_csv + ".tmp"
    with _gzip_writer(tmp) as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(r for _, r in rows)
    os.replace(tmp, out_csv)
    return len(rows)


def compute(store_dir, out_dir, expected, contact_um, min_cells, workers=16, names=None, log=print):
    contact_um, min_cells = check_measurement_params(contact_um, min_cells)
    names = attempt_names(store_dir) if names is None else list(names)
    parts_dir = parts_path(out_dir, contact_um, min_cells)
    os.makedirs(parts_dir, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(parts_dir, n + ".csv.gz"))]
    log(f"[offline_metrics] attempts {len(names)}, to measure {len(todo)}")
    if todo:
        with ProcessPoolExecutor(max(1, workers)) as ex:
            for i, (n, k) in enumerate(ex.map(_measure_job, [(store_dir, n, parts_dir, contact_um, min_cells) for n in todo])):
                log(f"[offline_metrics] {i + 1}/{len(todo)} {n} {k}")
    n_rows = merge_parts(parts_dir, names, os.path.join(out_dir, PER_SIMULATION), expected)
    tmp = os.path.join(out_dir, PARAMETERS + ".tmp")
    with open(tmp, "w") as f:
        f.write(parameters_text(contact_um, min_cells))
    os.replace(tmp, os.path.join(out_dir, PARAMETERS))
    log(f"[offline_metrics] {n_rows} simulations in {os.path.join(out_dir, PER_SIMULATION)}")
    return n_rows


# --------------------------------------------------------------------------- summarize (D6)
METRICS = ("population", "position", "fragmentation", "shape")
FILTER_KEYS = ("population_sector_sigma_min", "population_min_sectors", "position_min_cells",
               "position_min_contexts", "position_sd_min_um", "fragmentation_sigma_min",
               "shape_min_contexts", "shape_sigma_min")
MEASUREMENT_KEYS = ("fragmentation_contact_um", "fragmentation_min_cells")
VALUE_DECIMALS = 6


def parse_filter_params(params):
    """The filter keys are mandatory: missing, None or empty -> error
    naming the key."""
    out = {}
    for k in FILTER_KEYS:
        v = params.get(k) if params is not None else None
        if v is None or (isinstance(v, str) and v.strip() in ("", "None", "null")):
            raise ValueError(f"offline_filter.{k} not set: it is mandatory")
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"offline_filter.{k} = {v!r}: a number is required")
        if out[k] < 0:
            raise ValueError(f"offline_filter.{k} = {v!r}: a number >= 0 is required")
    if out["population_min_sectors"] not in range(1, N_SECTORS + 1):
        raise ValueError(f"offline_filter.population_min_sectors = {params['population_min_sectors']!r}: "
                         f"an integer between 1 and {N_SECTORS} is required")
    return out


def load_per_simulation(path):
    """Array (S, C, R) per column; empty values are NaN."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        if next(rd) != COLUMNS:
            raise MetricsError(f"{path}: header differs from {COLUMNS}")
        raw = [row for row in rd]
    key = np.array([[int(r[0]), int(r[1]), int(r[2])] for r in raw])
    S, C, R = key.max(0) + 1
    if len(raw) != S * C * R:
        raise MetricsError(f"{path}: {len(raw)} rows, expected {S}x{C}x{R} = {S * C * R}")
    data = {}
    for j, col in enumerate(COLUMNS[3:], start=3):
        a = np.full((S, C, R), np.nan)
        a[key[:, 0], key[:, 1], key[:, 2]] = [float(r[j]) if r[j] != "" else np.nan for r in raw]
        data[col] = a
    for col in ["initial_cells", "live_cells", "aggregates"] + LIVE_SECTOR_COLS:
        if np.isnan(data[col]).any():
            raise MetricsError(f"{path}: {col} empty in some simulation")
    return data


def summarize(data, params):
    """data: from load_per_simulation. params: the filter keys (FILTER_KEYS).
    -> dict with arrays per model."""
    p = parse_filter_params(params)
    live, init, agg = data["live_cells"], data["initial_cells"], data["aggregates"]
    S = live.shape[0]
    n0 = init[:, 0, 0]
    bad = np.flatnonzero((init != n0[:, None, None]).any((1, 2)))
    if len(bad):
        raise MetricsError(f"model {bad[0]}: initial_cells differs among its simulations "
                           f"({len(bad)} models in total)")
    if (n0 <= 0).any():
        raise MetricsError(f"model {np.flatnonzero(n0 <= 0)[0]}: initial_cells = 0")

    sec = np.stack([data[c] for c in LIVE_SECTOR_COLS], axis=-1)          # (S, C, R, 9)
    if (sec.sum(-1) != live).any():
        raise MetricsError("the live cells of the 9 sectors do not sum to live_cells in some simulation")
    population = (sec.mean(2) / (n0[:, None, None] / N_SECTORS)).std(1)   # (S, 9)
    population_sectors = (population >= p["population_sector_sigma_min"]).sum(1)
    fragmentation = agg.mean(2).std(1)

    has = live >= 1
    if np.isnan(data["centroid_x_um"][has]).any() or np.isnan(data["centroid_y_um"][has]).any():
        raise MetricsError("empty centroid in a simulation with live cells")
    n_rep = has.sum(2)
    # Contexts with few live cells (mean over replicates): almost random centroid, left out
    # of the position (rule of 2026-12-10, per context and not per model).
    ctx = (live.mean(2) >= p["position_min_cells"]) & (n_rep >= 1)
    gx = np.where(has, data["centroid_x_um"], 0.0).sum(2) / np.maximum(n_rep, 1)
    gy = np.where(has, data["centroid_y_um"], 0.0).sum(2) / np.maximum(n_rep, 1)
    evaluable = ctx.sum(1) >= max(2, p["position_min_contexts"])
    position = np.full(S, np.nan)
    for s in np.flatnonzero(evaluable):
        position[s] = np.sqrt(gx[s, ctx[s]].var() + gy[s, ctx[s]].var())

    # Shape: contexts with at least one replicate with aggregates, mean over these replicates.
    el = data["elongation"]
    if (np.isnan(el) != (agg == 0)).any():
        raise MetricsError("elongation empty with aggregates, or present without aggregates")
    n_el = (agg >= 1).sum(2)
    ec = np.where(agg >= 1, el, 0.0).sum(2) / np.maximum(n_el, 1)
    shape_evaluable = (n_el >= 1).sum(1) >= max(2, p["shape_min_contexts"])
    shape = np.full(S, np.nan)
    for s in np.flatnonzero(shape_evaluable):
        shape[s] = ec[s, n_el[s] >= 1].std()

    # One value per context and metric, with the contexts used: they are needed to choose the
    # dataset models (dataset_selection.py). Population: live/initial, that is the
    # mean of the 9 sectors. Position: distance from the mean centre of the model.
    every = np.ones(ctx.shape, bool)
    pos_used, shape_used = ctx & evaluable[:, None], (n_el >= 1) & shape_evaluable[:, None]
    dist = np.zeros(ctx.shape)
    for s in np.flatnonzero(evaluable):
        u = pos_used[s]
        dist[s, u] = np.hypot(gx[s, u] - gx[s, u].mean(), gy[s, u] - gy[s, u].mean())
    profiles = {"population": ((live / n0[:, None, None]).mean(2), every), "position": (dist, pos_used),
                "fragmentation": (agg.mean(2), every), "shape": (ec, shape_used)}

    passes = {"population": population_sectors >= p["population_min_sectors"],
              "position": evaluable & (np.where(evaluable, position, -np.inf) >= p["position_sd_min_um"]),
              "fragmentation": fragmentation >= p["fragmentation_sigma_min"],
              "shape": shape_evaluable & (np.where(shape_evaluable, shape, -np.inf) >= p["shape_sigma_min"])}
    return {"initial_cells": n0.astype(int), "population_sigma": population,
            "population_sectors": population_sectors,
            "position_evaluable": evaluable, "position_sd_um": position,
            "fragmentation_sigma": fragmentation, "shape_evaluable": shape_evaluable,
            "shape_sigma": shape, "pass": passes,
            "recommended": np.any([passes[m] for m in METRICS], 0),
            "passes_all_metrics": np.all([passes[m] for m in METRICS], 0), "profiles": profiles,
            "params": p}


def read_subjects(subjects_csv):
    with open(subjects_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if int(r["index"]) != i:
            raise MetricsError(f"{subjects_csv}: row {i} with index {r['index']}")
    return rows


def _val(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.{VALUE_DECIMALS}f}"


FINAL_POOL_COLUMNS = (["model_ID", "family", "model", "interface", "initial_condition", "initial_cells"]
                      + [f"population_sigma_s{k}" for k in range(N_SECTORS)]
                      + ["population_sectors", "position_evaluable", "position_sd_um", "fragmentation_sigma",
                         "shape_evaluable", "shape_sigma"]
                      + [f"{m}_pass" for m in METRICS] + ["recommended", "passes_all_metrics"])


def per_model_rows(summary, subjects):
    """Rows of final_pool.csv (D8), one per model in subjects.csv order;
    model_ID = position, as in suite_manifest.write_suite."""
    if len(subjects) != len(summary["recommended"]):
        raise MetricsError(f"{len(subjects)} models in subjects.csv, {len(summary['recommended'])} in the table")
    rows = []
    for s, subj in enumerate(subjects):
        rows.append([s, subj["family"], subj["model"], subj["interface"], subj["initial_condition"],
                     int(summary["initial_cells"][s])]
                    + [_val(v) for v in summary["population_sigma"][s]]
                    + [int(summary["population_sectors"][s]),
                       bool(summary["position_evaluable"][s]), _val(summary["position_sd_um"][s]),
                       _val(summary["fragmentation_sigma"][s]),
                       bool(summary["shape_evaluable"][s]), _val(summary["shape_sigma"][s])]
                    + [bool(summary["pass"][m][s]) for m in METRICS]
                    + [bool(summary["recommended"][s]), bool(summary["passes_all_metrics"][s])])
    return rows


def report(summary, subjects, measurement=None):
    fam = np.array([s["family"] for s in subjects])
    P = summary["pass"]
    rep = {"n_models": len(subjects), "thresholds": summary["params"], "measurement": measurement,
           "metrics": {}}
    for m in METRICS:
        others = np.any([P[o] for o in METRICS if o != m], 0)
        rep["metrics"][m] = {"pass": int(P[m].sum()), "pass_only_through_this": int((P[m] & ~others).sum())}
    for m in ("position", "shape"):
        rep["metrics"][m]["not_evaluable"] = int((~summary[f"{m}_evaluable"]).sum())
    rep["recommended"] = int(summary["recommended"].sum())
    rep["passes_all_metrics"] = int(summary["passes_all_metrics"].sum())
    rep["by_family"] = {f: {"models": int((fam == f).sum()),
                            "recommended": int(summary["recommended"][fam == f].sum()),
                            "passes_all_metrics": int(summary["passes_all_metrics"][fam == f].sum())} for f in sorted(set(fam))}
    return rep


def _write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def write_release(summary, subjects, out_dir, measurement=None):
    """final_pool.csv, recommended_models.csv, all_metrics_models.csv and
    offline_filter_report.json in out_dir (D8)."""
    os.makedirs(out_dir, exist_ok=True)
    rows = per_model_rows(summary, subjects)
    _write_csv(os.path.join(out_dir, "final_pool.csv"), FINAL_POOL_COLUMNS, rows)
    for flag, name in (("recommended", "recommended_models.csv"), ("passes_all_metrics", "all_metrics_models.csv")):
        _write_csv(os.path.join(out_dir, name), ["model_ID", "family", "model"],
                   [r[:3] for r, ok in zip(rows, summary[flag]) if ok])
    rep = report(summary, subjects, measurement)
    tmp = os.path.join(out_dir, "offline_filter_report.json.tmp")
    with open(tmp, "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    os.replace(tmp, os.path.join(out_dir, "offline_filter_report.json"))
    return rep


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compute", help="measure all the simulations of the store")
    c.add_argument("--store", required=True)
    c.add_argument("--subjects", required=True, help="subjects.csv of the offline")
    c.add_argument("--n-contexts", type=int, required=True)
    c.add_argument("--replicates", type=int, required=True)
    c.add_argument("--output-dir", required=True)
    c.add_argument("--contact-um", type=float, required=True, help="offline_filter.fragmentation_contact_um")
    c.add_argument("--min-cells", type=int, required=True, help="offline_filter.fragmentation_min_cells")
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--attempts", nargs="*", help="TEST ONLY: attempts to measure (default: all)")
    c.add_argument("--expected", help="TEST ONLY: file with one triple 'model context replicate' per line "
                                      "in place of the whole campaign")
    a = ap.parse_args(argv)
    if a.expected:
        with open(a.expected) as f:
            expected = {tuple(int(v) for v in line.split()) for line in f if line.strip()}
    else:
        expected = expected_jobs(a.subjects, a.n_contexts, a.replicates)
    compute(a.store, a.output_dir, expected, a.contact_um, a.min_cells, a.workers, a.attempts)


if __name__ == "__main__":
    warnings.simplefilter("default")
    main()
