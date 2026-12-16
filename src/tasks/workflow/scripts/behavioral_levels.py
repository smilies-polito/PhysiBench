#!/usr/bin/env python3
"""
behavioral_levels.py
--------------------
Behavioral statistics at four levels (change behavioral-heterogeneity-levels; paper,
Technical Validation, "Behavioral heterogeneity of the benchmark models"; letter R3.6.a,
R1.2.b).

For each offline-screening metric (population, position, fragmentation, shape), with the
definitions and parameters of the dataset selection (offline_metrics.summarize,
dataset_selection.scores, dataset_selection.abs_correlation):
  - variability: median over the models of the standard deviation across contexts
    (standard distance for position);
  - outlier strength: median over the models of the sum, over contexts, of the
    modified-z excess over outlier_z;
  - correlation: mean of |r| (Pearson, per-context profiles) over the model pairs.
A model whose metric is not evaluable (position, shape) has neither variability nor
outlier strength for that metric; pairs without a defined r are left out. Every value is
written with the number of models or pairs it uses.

Table 1 (suite_levels.csv): screening data, each model on its screening configuration,
215 contexts: all models, recommended, not recommended.
Table 2 (dataset_levels.csv): the dataset models, from the trajectory dataset, on the
screening contexts (1..n_offline) and on the held-out contexts (n_offline+1..n_contexts);
per initial configuration (all models on configuration k), reported as min-max over the
configurations, and with each model on its own screening configuration. Outlier strength
is a sum over contexts: its absolute values on the two context sets are not comparable.
Table 3 (rank_comparison.csv): Spearman rank correlation, over the dataset models, between
the per-model values on the screening and on the held-out contexts, per metric and
per-model statistic. Own construction (user, 2026-12-15).

The dataset is measured again here, at the final frame, with the measure functions of
offline_metrics (the variance decomposition did not keep the elongation): one part per
store file, with the sha256 of the store file, so an interrupted run resumes.
No random operation.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_metrics as om  # noqa: E402
import dataset_selection as ds  # noqa: E402
import variance_decomposition as vd  # noqa: E402

VERSION = "behavioral_levels 1"
DATASET_COLUMNS = ["model", "initial_condition", "context", "replicate"] + om.COLUMNS[3:]
STATS = ("variability", "outlier_strength")
OUTLIER_NOTE = ("outlier strength is a sum over contexts: its absolute values on the screening "
                "and on the held-out contexts are not comparable; see rank_comparison.csv")


class LevelsError(RuntimeError):
    pass


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.10g}"


def write_csv(path, header, rows, gz=False):
    tmp = path + ".tmp"
    f = om._gzip_writer(tmp) if gz else open(tmp, "w", newline="", encoding="utf-8")
    with f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- dataset measures (D2)
def measure_record(rec, contact_um, min_cells):
    """Row of the dataset table (as strings, without the model column) and the live cells
    and sectors of the final frame for the index check."""
    ic, ctx, rep = vd.parse_sim_id(rec["sim_id"])
    frames = rec["frames"]
    if len(frames) != om.N_FRAMES:
        raise LevelsError(f"{rec['sim_id']}: {len(frames)} frames, expected {om.N_FRAMES}")
    initial = len(frames[0][1])
    _, _ids, xs, ys, codes = frames[-1]
    alive = np.frombuffer(codes.encode(), np.uint8) == ord("a")
    x = np.asarray(xs, float)[alive] / 100
    y = np.asarray(ys, float)[alive] / 100
    n = len(x)
    sec = om.sectors(x, y) if n else np.zeros(om.N_SECTORS, int)
    n_agg, member = om.aggregates(x, y, contact_um, min_cells)
    try:
        elong = om.elongation(x[member], y[member]) if n_agg else None
    except om.MetricsError as e:
        raise LevelsError(f"{rec['sim_id']}: {e}")
    cx = cy = None
    if n >= 1:
        cx, cy = x.mean(), y.mean()
    row = ([str(ic), str(ctx), str(rep), str(initial), str(n)] + [str(int(v)) for v in sec]
           + [om._fmt(cx, om.CENTROID_DECIMALS), om._fmt(cy, om.CENTROID_DECIMALS), str(n_agg),
              om._fmt(elong, om.ELONGATION_DECIMALS)])
    return (ic, ctx, rep), n, sec, row


def measure_file(args):
    """Measure one store file; part (tmp + rename) with a sidecar holding the sha256 of the
    store file and the row count."""
    model, store_dir, name, part_dir, contact_um, min_cells = args
    idx = {r["sim_id"]: r for r in vd.read_index(os.path.join(store_dir, name + vd.INDEX_SUFFIX))}
    h = hashlib.sha256()
    rows, seen = [], set()
    with open(os.path.join(store_dir, name + vd.STORE_SUFFIX), "rb") as raw:
        reader = io.BufferedReader(vd._HashingReader(raw, h), 1 << 20)
        with gzip.open(reader, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                sid = rec["sim_id"]
                if sid in seen:
                    raise LevelsError(f"{model}/{name}: {sid} appears twice in the store")
                seen.add(sid)
                if sid not in idx:
                    raise LevelsError(f"{model}/{name}: {sid} is in the store but not in the index")
                key, live, sec, row = measure_record(rec, contact_um, min_cells)
                if live != int(idx[sid]["live_last"]):
                    raise LevelsError(f"{model}/{name}: {sid}: live cells {live} != index {idx[sid]['live_last']}")
                want = [int(idx[sid][c]) for c in om.SECTOR_COLS]
                if [int(v) for v in sec] != want:
                    raise LevelsError(f"{model}/{name}: {sid}: sectors {list(sec)} != index {want}")
                rows.append((key, row))
        while reader.read(1 << 20):
            pass
    missing = set(idx) - seen
    if missing:
        raise LevelsError(f"{model}/{name}: {len(missing)} simulations in the index but not in the store, "
                          f"e.g. {sorted(missing)[0]}")
    rows.sort(key=lambda kr: kr[0])
    os.makedirs(part_dir, exist_ok=True)
    final = os.path.join(part_dir, f"{model}__{name}.csv.gz")
    write_csv(final + ".part", DATASET_COLUMNS[1:], (r for _, r in rows), gz=True)
    meta = {"store_file": os.path.join(store_dir, name + vd.STORE_SUFFIX), "sha256": h.hexdigest(),
            "rows": len(rows)}
    with open(final + ".json.tmp", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    os.replace(final + ".json.tmp", final + ".json")
    os.replace(final + ".part", final)
    return model, name, len(rows)


def measurement_parameters(contact_um, min_cells):
    return {"version": VERSION, "offline_metrics": om.parameters(contact_um, min_cells)}


def part_dir_for(out_dir, contact_um, min_cells):
    text = json.dumps(measurement_parameters(contact_um, min_cells), indent=2, sort_keys=True)
    return os.path.join(out_dir, "parts", hashlib.sha256(text.encode()).hexdigest()[:12])


def screening_configuration(store_dir, n_offline):
    """Initial configuration of the model's screening simulations (its offline_reuse store)."""
    p = os.path.join(store_dir, "offline_reuse" + vd.INDEX_SUFFIX)
    if not os.path.isfile(p):
        raise LevelsError(f"{store_dir}: no offline_reuse index")
    ics = set()
    for r in vd.read_index(p):
        ic, ctx, _rep = vd.parse_sim_id(r["sim_id"])
        if ctx > n_offline:
            raise LevelsError(f"{p}: context {ctx} beyond the {n_offline} screening contexts")
        ics.add(ic)
    if len(ics) != 1:
        raise LevelsError(f"{p}: {len(ics)} initial configurations, expected 1")
    return ics.pop()


def measure_dataset(dataset_dir, models, grid, part_dir, contact_um, min_cells, workers, log):
    files = {}
    for m in models:
        ok, n, names = vd.completeness(m, os.path.join(dataset_dir, m, "data", "store"), grid)
        if not ok:
            raise LevelsError(f"{m}: incomplete, {n} of {len(grid)} simulations")
        files[m] = names
    jobs = [(m, os.path.join(dataset_dir, m, "data", "store"), name, part_dir, contact_um, min_cells)
            for m in models for name in files[m]]
    todo = [j for j in jobs if not os.path.exists(os.path.join(part_dir, f"{j[0]}__{j[2]}.csv.gz"))]
    log(f"store files {len(jobs)}, to measure {len(todo)}")
    if todo:
        with ProcessPoolExecutor(max(1, workers)) as ex:
            for i, (m, name, k) in enumerate(ex.map(measure_file, todo)):
                log(f"{i + 1}/{len(todo)} {m} {name} {k}")
    rows_by_model, hashes = {}, {}
    for m in models:
        rows = []
        for name in files[m]:
            p = os.path.join(part_dir, f"{m}__{name}.csv.gz")
            with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
                rd = csv.reader(f)
                if next(rd) != DATASET_COLUMNS[1:]:
                    raise LevelsError(f"{p}: header differs from {DATASET_COLUMNS[1:]}")
                rows.extend(rd)
            with open(p + ".json") as f:
                meta = json.load(f)
            hashes[meta["store_file"]] = meta["sha256"]
        rows.sort(key=lambda r: (int(r[0]), int(r[1]), int(r[2])))
        keys = [(int(r[0]), int(r[1]), int(r[2])) for r in rows]
        if len(keys) != len(grid) or set(keys) != grid:
            raise LevelsError(f"{m}: measured simulations do not match the full grid")
        rows_by_model[m] = rows
    return rows_by_model, hashes


def dataset_arrays(rows_by_model, models, n_ic, n_ctx, n_rep):
    """{column: array (model, IC, context, replicate)} with NaN for empty values."""
    cols = om.COLUMNS[3:]
    arr = {c: np.full((len(models), n_ic, n_ctx, n_rep), np.nan) for c in cols}
    for i, m in enumerate(models):
        for row in rows_by_model[m]:
            j = (i, int(row[0]) - 1, int(row[1]) - 1, int(row[2]) - 1)
            for k, c in enumerate(cols, start=3):
                if row[k] != "":
                    arr[c][j] = float(row[k])
    return arr


# --------------------------------------------------------------------------- statistics (D1, D5)
_PROFILE = {}


def _corr_row(args):
    key, i, rest, min_common = args
    prof = _PROFILE[key]
    return [ds.abs_correlation(prof, i, j, min_common) for j in rest]


def mean_abs_correlation(profile, members, min_common, workers, key):
    """Mean |r| over the pairs of members (fixed order), number of defined pairs, total pairs.
    The pool is created after the profile is stored, so the forked workers inherit it."""
    _PROFILE[key] = profile
    members = [int(i) for i in members]
    tasks = [(key, i, members[k + 1:], min_common) for k, i in enumerate(members[:-1])]
    if workers <= 1 or len(members) < 200:
        rows = [_corr_row(t) for t in tasks]
    else:
        with Pool(workers) as pool:
            rows = pool.map(_corr_row, tasks, chunksize=8)
    vals = [v for row in rows for v in row]
    defined = [v for v in vals if not math.isnan(v)]
    _PROFILE.pop(key, None)
    mean = math.fsum(defined) / len(defined) if defined else float("nan")
    return mean, len(defined), len(vals)


def per_model_scores(summary, sel):
    """{metric: {statistic: array per model}}, NaN where the metric is not evaluable."""
    sc = ds.scores(summary, sel)
    out = {}
    for m in om.METRICS:
        var = np.asarray(sc["standard_deviation"][m], float).copy()
        out_s = np.asarray(sc["outlier_strength"][m], float).copy()
        if m in ("position", "shape"):
            ok = summary[f"{m}_evaluable"]
            var[~ok] = np.nan
            out_s[~ok] = np.nan
        out[m] = {"variability": var, "outlier_strength": out_s}
    return out


def level_stats(summary, scores_, members, sel, workers, key):
    """[(metric, var median, n, outlier median, n, mean |r|, pairs defined, pairs)]"""
    rows = []
    for m in om.METRICS:
        v = scores_[m]["variability"][members]
        o = scores_[m]["outlier_strength"][members]
        v, o = v[~np.isnan(v)], o[~np.isnan(o)]
        r, nd, nt = mean_abs_correlation(summary["profiles"][m], members, sel["min_common_contexts"], workers,
                                         f"{key}:{m}")
        rows.append((m, float(np.median(v)) if len(v) else float("nan"), len(v),
                     float(np.median(o)) if len(o) else float("nan"), len(o), r, nd, nt))
    return rows


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan"), int(ok.sum())
    return float(spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def subset_data(arr, ic_per_model, ctx_slice):
    """Arrays (model, context, replicate) for summarize: each model on its configuration."""
    idx = np.arange(arr["live_cells"].shape[0])
    return {c: a[idx, ic_per_model][:, ctx_slice, :] for c, a in arr.items()}


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--offline-per-simulation", required=True)
    ap.add_argument("--final-pool", required=True, help="output/filtering/final_pool.csv")
    ap.add_argument("--recommended", required=True, help="output/filtering/recommended_models.csv")
    ap.add_argument("--model-selection", required=True)
    ap.add_argument("--work-dir", "--dataset-dir", dest="dataset_dir", required=True,
                    help="Working folder of the extraction (config extraction_work_dir): <work>/<model>/data/store (dataset-release-export, D4)")
    ap.add_argument("--initial-conditions", required=True)
    ap.add_argument("--extraction-contexts", required=True)
    ap.add_argument("--replicates", type=int, required=True)
    ap.add_argument("--offline-filter", required=True, help="config block offline_filter, JSON")
    ap.add_argument("--dataset-selection", required=True, help="config block dataset_selection, JSON")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()

    def log(msg):
        print(f"[behavioral_levels] {msg}", flush=True)

    filt = json.loads(a.offline_filter)
    sel = ds.parse_selection_params(json.loads(a.dataset_selection))
    contact_um, min_cells = om.check_measurement_params(filt.get("fragmentation_contact_um"),
                                                        filt.get("fragmentation_min_cells"))
    with open(a.initial_conditions) as f:
        n_ic = int(json.load(f)["n_conditions"])
    with open(a.extraction_contexts) as f:
        ec = json.load(f)
    n_ctx, n_offline = len(ec["contexts"]), int(ec["n_offline"])
    if [c["number"] for c in ec["contexts"]] != list(range(1, n_ctx + 1)):
        raise LevelsError(f"{a.extraction_contexts}: contexts not numbered 1..{n_ctx}")
    os.makedirs(a.out, exist_ok=True)

    # ---- levels 1 and 2: screening data (D4)
    with open(a.final_pool, newline="") as f:
        pool_rows = list(csv.DictReader(f))
    if [int(r["model_ID"]) for r in pool_rows] != list(range(len(pool_rows))):
        raise LevelsError(f"{a.final_pool}: model_ID is not the row position")
    off = om.load_per_simulation(a.offline_per_simulation)
    if off["live_cells"].shape[0] != len(pool_rows):
        raise LevelsError(f"{len(pool_rows)} models in final_pool.csv, {off['live_cells'].shape[0]} in the screening table")
    if off["live_cells"].shape[1] != n_offline:
        raise LevelsError(f"{off['live_cells'].shape[1]} screening contexts, extraction_contexts says {n_offline}")
    summ = om.summarize(off, filt)
    with open(a.recommended, newline="") as f:
        rec_ids = sorted(int(r["model_ID"]) for r in csv.DictReader(f))
    if rec_ids != [int(i) for i in np.flatnonzero(summ["recommended"])]:
        raise LevelsError(f"recommended models differ from {a.recommended}")
    S = len(pool_rows)
    pops = [("all", np.arange(S)), ("recommended", np.flatnonzero(summ["recommended"])),
            ("not_recommended", np.flatnonzero(~summ["recommended"]))]
    if len(pops[1][1]) + len(pops[2][1]) != S:
        raise LevelsError("recommended + not recommended != all")
    off_scores = per_model_scores(summ, sel)
    log(f"screening data: {S} models, {len(pops[1][1])} recommended, {len(pops[2][1])} not recommended")

    with open(a.model_selection) as f:
        selection = json.load(f)
    for s in selection:
        i = int(s["model_ID"])
        crit = "variability" if s["selection_criterion"] == "standard_deviation" else "outlier_strength"
        got = off_scores[s["selection_metric"]][crit][i]
        if not abs(got - float(s["selection_score"])) <= 5e-7 * max(1.0, abs(got)):
            raise LevelsError(f"model {i}: {s['selection_metric']} {crit} {got} != selection score {s['selection_score']}")
    log(f"selection scores of the {len(selection)} dataset models reproduced")

    t1 = time.time()
    suite_rows = []
    for name, members in pops:
        for st in level_stats(summ, off_scores, members, sel, max(1, a.workers), name):
            suite_rows.append((name, len(members)) + st)
        log(f"level {name}: {len(members)} models ({time.time() - t1:.0f} s)")
    write_csv(os.path.join(a.out, "suite_levels.csv"),
              ["population", "models", "metric", "variability_median", "variability_models",
               "outlier_strength_median", "outlier_strength_models", "mean_abs_correlation",
               "pairs_defined", "pairs"],
              ([fmt(v) for v in r] for r in suite_rows))

    # ---- levels 3 and 4: dataset (D2, D3)
    models = vd.model_dirs(a.model_selection)
    ids = [int(s["model_ID"]) for s in selection]
    grid = {(i, c, r) for i in range(1, n_ic + 1) for c in range(1, n_ctx + 1) for r in range(1, a.replicates + 1)}
    part_dir = part_dir_for(a.out, contact_um, min_cells)
    rows_by_model, hashes = measure_dataset(a.dataset_dir, models, grid, part_dir, contact_um, min_cells,
                                            a.workers, log)
    write_csv(os.path.join(a.out, "dataset_per_simulation.csv.gz"), DATASET_COLUMNS,
              ([m] + r for m in models for r in rows_by_model[m]), gz=True)
    screen_ic = []
    for m, i in zip(models, ids):
        ic = screening_configuration(os.path.join(a.dataset_dir, m, "data", "store"), n_offline)
        if ic != int(pool_rows[i]["initial_condition"]):
            raise LevelsError(f"{m}: screening configuration {ic} != final_pool.csv {pool_rows[i]['initial_condition']}")
        screen_ic.append(ic)
    log(f"screening configurations of the {len(models)} models agree with final_pool.csv")
    arr = dataset_arrays(rows_by_model, models, n_ic, n_ctx, a.replicates)
    sets = {"screening": slice(0, n_offline), "held_out": slice(n_offline, n_ctx)}
    sources = [(f"configuration_{k}", np.full(len(models), k - 1)) for k in range(1, n_ic + 1)]
    sources.append(("screening_configuration", np.array(screen_ic) - 1))

    per_conf, per_model, ranks = [], [], []
    values = {}
    for src, ics in sources:
        for cs, sl in sets.items():
            sm = om.summarize(subset_data(arr, ics, sl), filt)
            scr = per_model_scores(sm, sel)
            values[(src, cs)] = scr
            for st in level_stats(sm, scr, np.arange(len(models)), sel, 1, f"{src}:{cs}"):
                per_conf.append((src, cs, sl.stop - sl.start) + st)
            for m in om.METRICS:
                for k, mod in enumerate(models):
                    per_model.append((mod, ids[k], src, cs, m, scr[m]["variability"][k], scr[m]["outlier_strength"][k]))
        for m in om.METRICS:
            for stat in STATS:
                rho, n = spearman(values[(src, "screening")][m][stat], values[(src, "held_out")][m][stat])
                ranks.append((src, m, stat, rho, n))
    log(f"dataset statistics: {len(sources)} sources x {len(sets)} context sets")

    # spec: screening configuration on the screening contexts = screening data
    for m in om.METRICS:
        for stat in STATS:
            a1 = values[("screening_configuration", "screening")][m][stat]
            a2 = off_scores[m][stat][ids]
            if not np.array_equal(a1, a2, equal_nan=True):
                k = int(np.flatnonzero(~((a1 == a2) | (np.isnan(a1) & np.isnan(a2))))[0])
                raise LevelsError(f"{models[k]}: {m} {stat} on the screening contexts and configuration "
                                  f"{a1[k]} != screening data {a2[k]}")
    log("screening configuration on the screening contexts equals the screening data")

    write_csv(os.path.join(a.out, "dataset_levels_per_configuration.csv"),
              ["source", "contexts", "n_contexts", "metric", "variability_median", "variability_models",
               "outlier_strength_median", "outlier_strength_models", "mean_abs_correlation", "pairs_defined",
               "pairs"], ([fmt(v) for v in r] for r in per_conf))
    write_csv(os.path.join(a.out, "per_model.csv"),
              ["model", "model_ID", "source", "contexts", "metric", "variability", "outlier_strength"],
              ([fmt(v) for v in r] for r in per_model))
    write_csv(os.path.join(a.out, "rank_comparison_per_configuration.csv"),
              ["source", "metric", "statistic", "spearman_rho", "models"], ([fmt(v) for v in r] for r in ranks))

    # Table 2 and 3: min-max over the configurations + screening-configuration value
    confs = [s for s, _ in sources if s.startswith("configuration_")]
    t2 = []
    for cs, sl in sets.items():
        for m in om.METRICS:
            # per_conf rows: source, contexts, n_contexts, metric, variability, models, outlier
            # strength, models, mean |r|, pairs defined, pairs
            row = [cs, sl.stop - sl.start, m]
            sub = [r for r in per_conf if r[1] == cs and r[3] == m]
            for j in (4, 6, 8):
                vals = [r[j] for r in sub if r[0] in confs]
                scr = [r[j] for r in sub if r[0] == "screening_configuration"][0]
                row += [min(vals), max(vals), scr]
            row += [min(r[5] for r in sub), max(r[5] for r in sub)]
            row.append(OUTLIER_NOTE)
            t2.append(row)
    write_csv(os.path.join(a.out, "dataset_levels.csv"),
              ["contexts", "n_contexts", "metric", "variability_min", "variability_max", "variability_screening_configuration",
               "outlier_strength_min", "outlier_strength_max", "outlier_strength_screening_configuration",
               "correlation_min", "correlation_max", "correlation_screening_configuration",
               "models_min", "models_max", "note"],
              ([fmt(v) for v in r] for r in t2))
    t3 = []
    for m in om.METRICS:
        for stat in STATS:
            rr = [r for r in ranks if r[1] == m and r[2] == stat]
            conf = [r[3] for r in rr if r[0] in confs]
            scr = [r for r in rr if r[0] == "screening_configuration"][0]
            t3.append([m, stat, min(conf), max(conf), scr[3], min(r[4] for r in rr), max(r[4] for r in rr)])
    write_csv(os.path.join(a.out, "rank_comparison.csv"),
              ["metric", "statistic", "spearman_min", "spearman_max", "spearman_screening_configuration",
               "models_min", "models_max"], ([fmt(v) for v in r] for r in t3))
    write_tex(os.path.join(a.out, "tables.tex"), suite_rows, t2, t3)

    info = {
        "change": "behavioral-heterogeneity-levels",
        "version": VERSION,
        "levels": {p: int(len(mm)) for p, mm in pops},
        "dataset_models": len(models),
        "contexts": {"screening": n_offline, "held_out": n_ctx - n_offline},
        "initial_configurations": n_ic,
        "screening_configuration_per_model": dict(zip(models, screen_ic)),
        "offline_filter": filt,
        "dataset_selection": sel,
        "measurement": measurement_parameters(contact_um, min_cells),
        "note": OUTLIER_NOTE,
        "inputs": {**hashes, **{p: file_sha256(p) for p in (a.offline_per_simulation, a.final_pool, a.recommended,
                                                            a.model_selection, a.initial_conditions,
                                                            a.extraction_contexts)}},
        "libraries": lib_versions(),
        "seconds": round(time.time() - t0, 1),
    }
    tmp = os.path.join(a.out, "run_info.json.tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(a.out, "run_info.json"))
    log(f"done in {time.time() - t0:.0f} s -> {a.out}")


NAMES = {"population": "Population", "position": "Position", "fragmentation": "Fragmentation", "shape": "Shape",
         "all": "All models", "recommended": "Recommended", "not_recommended": "Not recommended",
         "screening": "screening", "held_out": "held-out", "variability": "Variability",
         "outlier_strength": "Outlier strength"}


def _t(v):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3g}"


def write_tex(path, suite_rows, t2, t3):
    """The three tables as LaTeX rows (values with three significant digits)."""
    out = ["% Table 1: screening data, 215 contexts (population & models & metric & variability & outlier & correlation)"]
    for r in suite_rows:
        out.append(f"{NAMES[r[0]]} & {r[1]} & {NAMES[r[2]]} & {_t(r[3])} & {_t(r[5])} & {_t(r[7])} \\\\")
    out.append("% Table 2: dataset models (contexts & metric & variability min--max & screening conf. & outlier "
               "min--max & screening conf. & correlation min--max & screening conf.); " + OUTLIER_NOTE)
    for r in t2:
        out.append(f"{r[1]:,} {NAMES[r[0]]} & {NAMES[r[2]]} & {_t(r[3])}--{_t(r[4])} & {_t(r[5])} & "
                   f"{_t(r[6])}--{_t(r[7])} & {_t(r[8])} & {_t(r[9])}--{_t(r[10])} & {_t(r[11])} \\\\")
    out.append("% Table 3: Spearman rank correlation, screening vs held-out contexts "
               "(metric & statistic & min--max over configurations & screening conf.)")
    for r in t3:
        out.append(f"{NAMES[r[0]]} & {NAMES[r[1]]} & {_t(r[2])}--{_t(r[3])} & {_t(r[4])} \\\\")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    try:
        main()
    except (LevelsError, om.MetricsError, vd.DecompositionError, ValueError) as e:
        sys.exit(f"behavioral_levels: {e}")
