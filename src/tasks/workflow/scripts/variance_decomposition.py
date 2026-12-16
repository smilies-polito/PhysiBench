"""
variance_decomposition.py
-------------------------
Variance-component decomposition of the trajectory dataset (change
dataset-variance-decomposition, R3.5.a). Balanced, fully crossed random design:
A = model, B = context, C = initial configuration, n replicates as residual.

Steps:
  1. Completeness (D5): for every model of model_selection.json, the set of sim_id
     (<IC>_<context>_<replicate>) over all its store files, offline_reuse included,
     must be the full IC x context x replicate grid with no duplicate. Incomplete
     models are excluded and listed in run_info.json.
  2. Measurement (D4): per simulation, at the last frame, the live cells, the live
     cells in the 9 sectors, the centroid and the number of aggregates, with the
     functions of offline_metrics.py and the screening parameters; live cells and
     sectors are checked against the store index. Per-file parts are cached in
     <out>/parts/<hash of the parameters>/.
  3. ANOVA table from group means (D3) and variance components by the method of
     moments (D1), for each balanced output: live/initial cells, live cells per
     sector, aggregates. The centroid is decomposed only if it is defined in every
     simulation (it is undefined in extinct simulations); the elongation is never
     decomposed (undefined without aggregates). Negative estimates are flagged and
     count as zero in the shares (D2).

Outputs in --out: per_simulation.csv.gz, components.csv, run_info.json.
No random operation: the tables are byte-identical between runs (D6).
"""

import argparse
import csv
import glob
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_metrics as om  # noqa: E402

VERSION = "variance_decomposition 1"
STORE_SUFFIX = ".jsonl.gz"
INDEX_SUFFIX = ".index.csv"
PER_SIMULATION = "per_simulation.csv.gz"
COMPONENTS = "components.csv"
RUN_INFO = "run_info.json"
ADDITIVITY_TOL = 1e-9

SIM_COLUMNS = (["model", "initial_condition", "context", "replicate", "initial_cells", "live_cells"]
               + om.LIVE_SECTOR_COLS + ["centroid_x_um", "centroid_y_um", "aggregates"])
TERMS = ["model", "context", "initial_condition", "model:context", "model:initial_condition",
         "context:initial_condition", "model:context:initial_condition", "residual"]
COMPONENT_COLUMNS = ["output", "term", "df", "sum_sq", "mean_sq", "variance_component",
                     "negative", "share_percent", "note"]


class DecompositionError(RuntimeError):
    pass


# --------------------------------------------------------------------------- stores
def model_dirs(selection_path):
    with open(selection_path) as f:
        sel = json.load(f)
    return [f"{m['reference_model']}_{m['variant_ID']}_{m['model_ID']}" for m in sel]


def store_files(store_dir):
    """Names (without suffix) of the store files that have both data and index."""
    out = []
    for p in sorted(glob.glob(os.path.join(store_dir, "*" + INDEX_SUFFIX))):
        name = os.path.basename(p)[:-len(INDEX_SUFFIX)]
        if os.path.isfile(os.path.join(store_dir, name + STORE_SUFFIX)):
            out.append(name)
    return out


def parse_sim_id(sim_id):
    try:
        ic, ctx, rep = (int(v) for v in sim_id.split("_"))
    except ValueError:
        raise DecompositionError(f"unexpected sim_id {sim_id!r}")
    return ic, ctx, rep


def read_index(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def completeness(model, store_dir, grid):
    """(complete, n simulations found, store file names). Error on duplicates."""
    if not os.path.isdir(store_dir):
        return False, 0, []
    names = store_files(store_dir)
    seen = {}
    for name in names:
        for row in read_index(os.path.join(store_dir, name + INDEX_SUFFIX)):
            sid = row["sim_id"]
            if sid in seen:
                raise DecompositionError(f"{model}: simulation {sid} appears in {seen[sid]} and in {name}")
            seen[sid] = name
    keys = {parse_sim_id(s) for s in seen}
    return keys == grid, len(seen), names


# --------------------------------------------------------------------------- measurement
class _HashingReader(io.RawIOBase):
    """Raw file reader that updates a sha256 with every byte read."""

    def __init__(self, f, h):
        self.f, self.h = f, h

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        if n:
            self.h.update(memoryview(b)[:n])
        return n


def measure_record(rec, contact_um, min_cells):
    """One row (as strings) of the per-simulation table, without the model column,
    plus the live cells and sector counts of the last frame for the index check."""
    ic, ctx, rep = parse_sim_id(rec["sim_id"])
    frames = rec["frames"]
    if len(frames) != om.N_FRAMES:
        raise DecompositionError(f"{rec['sim_id']}: {len(frames)} frames, expected {om.N_FRAMES}")
    initial = len(frames[0][1])
    _, _ids, xs, ys, codes = frames[-1]
    alive = np.frombuffer(codes.encode(), np.uint8) == ord("a")
    x = np.asarray(xs, float)[alive] / 100
    y = np.asarray(ys, float)[alive] / 100
    n = len(x)
    sec = om.sectors(x, y) if n else np.zeros(om.N_SECTORS, int)
    n_agg, _member = om.aggregates(x, y, contact_um, min_cells)
    cx = cy = None
    if n >= 1:
        cx, cy = x.mean(), y.mean()
    row = ([str(ic), str(ctx), str(rep), str(initial), str(n)] + [str(int(v)) for v in sec]
           + [om._fmt(cx, om.CENTROID_DECIMALS), om._fmt(cy, om.CENTROID_DECIMALS), str(n_agg)])
    return (ic, ctx, rep), n, sec, row


def measure_file(args):
    """Measure one store file and write its part (tmp + rename) with a sidecar holding
    the sha256 of the store file and the row count."""
    model, store_dir, name, part_dir, contact_um, min_cells = args
    idx = {r["sim_id"]: r for r in read_index(os.path.join(store_dir, name + INDEX_SUFFIX))}
    h = hashlib.sha256()
    rows, seen = [], set()
    with open(os.path.join(store_dir, name + STORE_SUFFIX), "rb") as raw:
        reader = io.BufferedReader(_HashingReader(raw, h), 1 << 20)
        with gzip.open(reader, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                sid = rec["sim_id"]
                if sid in seen:
                    raise DecompositionError(f"{model}/{name}: {sid} appears twice in the store")
                seen.add(sid)
                if sid not in idx:
                    raise DecompositionError(f"{model}/{name}: {sid} is in the store but not in the index")
                key, live, sec, row = measure_record(rec, contact_um, min_cells)
                if live != int(idx[sid]["live_last"]):
                    raise DecompositionError(f"{model}/{name}: {sid}: live cells {live} != index {idx[sid]['live_last']}")
                want = [int(idx[sid][c]) for c in om.SECTOR_COLS]
                if [int(v) for v in sec] != want:
                    raise DecompositionError(f"{model}/{name}: {sid}: sectors {list(sec)} != index {want}")
                rows.append((key, row))
        # read the rest of the raw file (gzip trailer) so the hash covers the whole file
        while reader.read(1 << 20):
            pass
    missing = set(idx) - seen
    if missing:
        raise DecompositionError(f"{model}/{name}: {len(missing)} simulations in the index but not in the store, "
                                 f"e.g. {sorted(missing)[0]}")
    rows.sort(key=lambda kr: kr[0])
    os.makedirs(part_dir, exist_ok=True)
    final = os.path.join(part_dir, f"{model}__{name}.csv.gz")
    tmp = final + ".tmp"
    with om._gzip_writer(tmp) as f:
        w = csv.writer(f)
        w.writerow(SIM_COLUMNS[1:])
        w.writerows(r for _, r in rows)
    meta = {"store_file": os.path.join(store_dir, name + STORE_SUFFIX), "sha256": h.hexdigest(), "rows": len(rows)}
    with open(final + ".json.tmp", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    os.replace(final + ".json.tmp", final + ".json")
    os.replace(tmp, final)
    return model, name, len(rows)


def parameters(contact_um, min_cells):
    return {"version": VERSION, "offline_metrics": om.parameters(contact_um, min_cells)}


def part_dir_for(out_dir, contact_um, min_cells):
    text = json.dumps(parameters(contact_um, min_cells), indent=2, sort_keys=True)
    return os.path.join(out_dir, "parts", hashlib.sha256(text.encode()).hexdigest()[:12])


# --------------------------------------------------------------------------- ANOVA
def anova_table(Y):
    """Balanced three-factor ANOVA table from group means. Y has shape (a, b, c, n).
    Returns {term: (df, sum_sq, mean_sq)} for TERMS and the total sum of squares."""
    Y = np.asarray(Y, dtype=np.float64)
    a, b, c, n = Y.shape
    m = Y.mean()
    D = Y - m
    mABC = D.mean(axis=3)
    mAB, mAC, mBC = mABC.mean(axis=2), mABC.mean(axis=1), mABC.mean(axis=0)
    mA, mB, mC = mAB.mean(axis=1), mAB.mean(axis=0), mAC.mean(axis=0)
    eAB = mAB - mA[:, None] - mB[None, :]
    eAC = mAC - mA[:, None] - mC[None, :]
    eBC = mBC - mB[:, None] - mC[None, :]
    eABC = (mABC - mAB[:, :, None] - mAC[:, None, :] - mBC[None, :, :]
            + mA[:, None, None] + mB[None, :, None] + mC[None, None, :])
    ss = {
        "model": b * c * n * np.sum(mA ** 2),
        "context": a * c * n * np.sum(mB ** 2),
        "initial_condition": a * b * n * np.sum(mC ** 2),
        "model:context": c * n * np.sum(eAB ** 2),
        "model:initial_condition": b * n * np.sum(eAC ** 2),
        "context:initial_condition": a * n * np.sum(eBC ** 2),
        "model:context:initial_condition": n * np.sum(eABC ** 2),
        "residual": np.sum((D - mABC[..., None]) ** 2),
    }
    df = {
        "model": a - 1, "context": b - 1, "initial_condition": c - 1,
        "model:context": (a - 1) * (b - 1), "model:initial_condition": (a - 1) * (c - 1),
        "context:initial_condition": (b - 1) * (c - 1),
        "model:context:initial_condition": (a - 1) * (b - 1) * (c - 1),
        "residual": a * b * c * (n - 1),
    }
    total = float(np.sum(D ** 2))
    table = {t: (df[t], float(ss[t]), float(ss[t]) / df[t] if df[t] > 0 else float("nan")) for t in TERMS}
    return table, total


def variance_components(table, shape):
    """Method of moments for the balanced three-factor random model (design D1)."""
    a, b, c, n = shape
    ms = {t: table[t][2] for t in TERMS}
    return {
        "residual": ms["residual"],
        "model:context:initial_condition": (ms["model:context:initial_condition"] - ms["residual"]) / n,
        "model:context": (ms["model:context"] - ms["model:context:initial_condition"]) / (c * n),
        "model:initial_condition": (ms["model:initial_condition"] - ms["model:context:initial_condition"]) / (b * n),
        "context:initial_condition": (ms["context:initial_condition"] - ms["model:context:initial_condition"]) / (a * n),
        "model": (ms["model"] - ms["model:context"] - ms["model:initial_condition"]
                  + ms["model:context:initial_condition"]) / (b * c * n),
        "context": (ms["context"] - ms["model:context"] - ms["context:initial_condition"]
                    + ms["model:context:initial_condition"]) / (a * c * n),
        "initial_condition": (ms["initial_condition"] - ms["model:initial_condition"]
                              - ms["context:initial_condition"] + ms["model:context:initial_condition"]) / (a * b * n),
    }


def decompose(Y):
    """ANOVA table, additivity check, components, negative flags and shares (D2)."""
    table, total = anova_table(Y)
    s = sum(v[1] for v in table.values())
    if abs(s - total) > ADDITIVITY_TOL * max(abs(total), 1e-300):
        raise DecompositionError(f"sums of squares add up to {s!r}, total is {total!r}")
    comp = variance_components(table, np.shape(Y))
    pos = {t: max(comp[t], 0.0) for t in TERMS}
    tot = sum(pos.values())
    share = {t: (100.0 * pos[t] / tot if tot > 0 else float("nan")) for t in TERMS}
    return [(t, table[t][0], table[t][1], table[t][2], comp[t], comp[t] < 0, share[t]) for t in TERMS], total


def _g(v):
    return "" if v is None else f"{v:.10g}"


# --------------------------------------------------------------------------- main steps
def build_arrays(rows_by_model, models, n_ic, n_ctx, n_rep):
    """Arrays (a, b, c, n) = (model, context, IC, replicate) of the integer columns."""
    a = len(models)
    cols = ["initial_cells", "live_cells"] + om.LIVE_SECTOR_COLS + ["aggregates"]
    arr = {k: np.zeros((a, n_ctx, n_ic, n_rep), dtype=np.int64) for k in cols}
    undefined_centroid = 0
    cx = np.full((a, n_ctx, n_ic, n_rep), np.nan)
    cy = np.full((a, n_ctx, n_ic, n_rep), np.nan)
    pos = {k: SIM_COLUMNS.index(k) - 1 for k in cols + ["centroid_x_um", "centroid_y_um"]}
    for i, model in enumerate(models):
        for row in rows_by_model[model]:
            ic, ctx, rep = int(row[0]), int(row[1]), int(row[2])
            j = (i, ctx - 1, ic - 1, rep - 1)
            for k in cols:
                arr[k][j] = int(row[pos[k]])
            if row[pos["centroid_x_um"]] == "":
                undefined_centroid += 1
            else:
                cx[j] = float(row[pos["centroid_x_um"]])
                cy[j] = float(row[pos["centroid_y_um"]])
    return arr, cx, cy, undefined_centroid


def components_rows(arr, cx, cy, undefined_centroid):
    out = []
    outputs = [("live_ratio", arr["live_cells"] / arr["initial_cells"])]
    outputs += [(k, arr[k].astype(np.float64)) for k in om.LIVE_SECTOR_COLS]
    outputs += [("aggregates", arr["aggregates"].astype(np.float64))]
    for name, Y in outputs:
        rows, _total = decompose(Y)
        for t, df, ss, ms, vc, neg, sh in rows:
            out.append([name, t, str(df), _g(ss), _g(ms), _g(vc), "1" if neg else "0", _g(sh), ""])
    for name, Y in (("centroid_x_um", cx), ("centroid_y_um", cy)):
        if undefined_centroid == 0:
            rows, _total = decompose(Y)
            for t, df, ss, ms, vc, neg, sh in rows:
                out.append([name, t, str(df), _g(ss), _g(ms), _g(vc), "1" if neg else "0", _g(sh), ""])
        else:
            out.append([name, "", "", "", "", "", "", "",
                        f"not decomposed: undefined in {undefined_centroid} simulations with no live cells "
                        f"at the final frame (unbalanced design)"])
    out.append(["elongation", "", "", "", "", "", "", "",
                "not decomposed: undefined in simulations without aggregates (unbalanced design)"])
    return out


def write_csv(path, header, rows, gz=False):
    tmp = path + ".tmp"
    f = om._gzip_writer(tmp) if gz else open(tmp, "w", newline="", encoding="utf-8")
    with f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--work-dir", "--dataset-dir", dest="dataset_dir", required=True,
                    help="Working folder of the extraction (config extraction_work_dir): <work>/<model>/data/store (dataset-release-export, D4)")
    ap.add_argument("--model-selection", required=True)
    ap.add_argument("--initial-conditions", required=True)
    ap.add_argument("--n-contexts", type=int, required=True)
    ap.add_argument("--replicates", type=int, required=True)
    ap.add_argument("--contact-um", type=float, required=True)
    ap.add_argument("--min-cells", type=int, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    contact_um, min_cells = om.check_measurement_params(a.contact_um, a.min_cells)
    with open(a.initial_conditions) as f:
        n_ic = int(json.load(f)["n_conditions"])
    grid = {(i, c, r) for i in range(1, n_ic + 1) for c in range(1, a.n_contexts + 1)
            for r in range(1, a.replicates + 1)}

    models = model_dirs(a.model_selection)
    included, excluded, files = [], [], {}
    for m in models:
        ok, n, names = completeness(m, os.path.join(a.dataset_dir, m, "data", "store"), grid)
        (included if ok else excluded).append((m, n))
        if ok:
            files[m] = names
    print(f"[variance_decomposition] models {len(models)}: complete {len(included)}, excluded {len(excluded)} "
          + ", ".join(f"{m} ({n})" for m, n in excluded))
    if len(included) < 2:
        raise DecompositionError(f"only {len(included)} complete models: at least 2 are needed")

    part_dir = part_dir_for(a.out, contact_um, min_cells)
    jobs = [(m, os.path.join(a.dataset_dir, m, "data", "store"), name, part_dir, contact_um, min_cells)
            for m, _ in included for name in files[m]]
    todo = [j for j in jobs if not os.path.exists(os.path.join(part_dir, f"{j[0]}__{j[2]}.csv.gz"))]
    print(f"[variance_decomposition] store files {len(jobs)}, to measure {len(todo)}")
    if todo:
        with ProcessPoolExecutor(max(1, a.workers)) as ex:
            for i, (m, name, k) in enumerate(ex.map(measure_file, todo)):
                print(f"[variance_decomposition] {i + 1}/{len(todo)} {m} {name} {k}", flush=True)

    inc_models = [m for m, _ in included]
    rows_by_model, hashes = {}, {}
    for m in inc_models:
        rows = []
        for name in files[m]:
            p = os.path.join(part_dir, f"{m}__{name}.csv.gz")
            with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
                rd = csv.reader(f)
                if next(rd) != SIM_COLUMNS[1:]:
                    raise DecompositionError(f"{p}: header differs from {SIM_COLUMNS[1:]}")
                rows.extend(rd)
            with open(p + ".json") as f:
                meta = json.load(f)
            hashes[meta["store_file"]] = meta["sha256"]
        rows.sort(key=lambda r: (int(r[0]), int(r[1]), int(r[2])))
        keys = [(int(r[0]), int(r[1]), int(r[2])) for r in rows]
        if len(keys) != len(grid) or set(keys) != grid:
            raise DecompositionError(f"{m}: measured simulations do not match the full grid")
        rows_by_model[m] = rows

    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, PER_SIMULATION), SIM_COLUMNS,
              ([m] + r for m in inc_models for r in rows_by_model[m]), gz=True)
    arr, cx, cy, undefined = build_arrays(rows_by_model, inc_models, n_ic, a.n_contexts, a.replicates)
    comp = components_rows(arr, cx, cy, undefined)
    write_csv(os.path.join(a.out, COMPONENTS), COMPONENT_COLUMNS, comp)
    for r in comp:
        if r[1] and r[6] == "1":
            print(f"[variance_decomposition] negative estimate: {r[0]} {r[1]} {r[5]}")

    info = {
        "change": "dataset-variance-decomposition",
        "method": "balanced three-factor random-effects ANOVA, method of moments; negative estimates "
                  "flagged and counted as zero in the shares",
        "factors": {"model": len(inc_models), "context": a.n_contexts, "initial_condition": n_ic,
                    "replicates": a.replicates},
        "models_included": [{"model": m, "simulations": n} for m, n in included],
        "models_excluded": [{"model": m, "simulations": n} for m, n in excluded],
        "parameters": parameters(contact_um, min_cells),
        "undefined_centroid": undefined,
        "inputs": {**hashes, a.model_selection: file_sha256(a.model_selection),
                   a.initial_conditions: file_sha256(a.initial_conditions)},
        "outputs": [os.path.join(a.out, PER_SIMULATION), os.path.join(a.out, COMPONENTS)],
        "libraries": lib_versions(),
        "seconds": round(time.time() - t0, 1),
    }
    tmp = os.path.join(a.out, RUN_INFO + ".tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(a.out, RUN_INFO))
    print(f"[variance_decomposition] done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except (DecompositionError, om.MetricsError) as e:
        sys.exit(f"variance_decomposition: {e}")
