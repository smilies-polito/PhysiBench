#!/usr/bin/env python3
"""
export_dataset_files.py
-----------------------
Writes, from the model stores, the per-simulation layout of the dataset release
(paper, Data Records, "Directory organization"; changes extraction-compact-storage D8
and dataset-release-export D2):

  <dataset>/<model>/data/cell_data/cell_data_<sim_id>.json.gz
  <dataset>/<model>/data/input_parameters/input_parameters_<sim_id>.json

with sim_id = <condition>_<context>_<replicate>. cell_data with the same writer as the
store (positions at 0.01 um), input_parameters the stored text. Run records are not
released. Only models with all their simulations are exported (same completeness
check as variance_decomposition.py); incomplete models are skipped and listed.
Files already present with the same content are skipped: the export can be stopped
and restarted. The work is split by store file over a process pool.

Usage:
  python export_dataset_files.py --dataset-root ../../data/simulation_dataset \
      --model-selection ../../output/filtering/model_selection.json \
      --initial-conditions ../../data/simulation_dataset/initial_conditions.json \
      --n-contexts 2000 --replicates 3 [--workers 16] [--models m1 m2] [--done-file F]
"""

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool

import offline_store as ostore
import variance_decomposition as vd


def export_file(job):
    """(model, store file, simulations, files written) of one store file."""
    model, model_dir, work_model_dir, name = job
    data_dir = os.path.join(model_dir, "data")
    path = os.path.join(ostore.dataset_store_dir(work_model_dir), name + ostore.STORE_SUFFIX)
    n_sims = n_files = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            n_files += ostore.write_dataset_files(json.loads(line), data_dir)
            n_sims += 1
    return model, name, n_sims, n_files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, help="Dataset release folder (one folder per model)")
    ap.add_argument("--work-dir", default=None,
                    help="Working folder of the extraction (config extraction_work_dir), holding "
                         "<work>/<model>/data/store; default: the dataset release folder")
    ap.add_argument("--model-selection", required=True, help="model_selection.json: the dataset models")
    ap.add_argument("--initial-conditions", required=True, help="initial_conditions.json (n_conditions)")
    ap.add_argument("--n-contexts", type=int, required=True)
    ap.add_argument("--replicates", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=None, help="Only these models (default: all selected)")
    ap.add_argument("--done-file", default=None, help="JSON summary written at the end (Snakemake output)")
    args = ap.parse_args(argv)

    with open(args.initial_conditions) as f:
        n_ic = int(json.load(f)["n_conditions"])
    grid = {(i, c, r) for i in range(1, n_ic + 1) for c in range(1, args.n_contexts + 1)
            for r in range(1, args.replicates + 1)}
    models = vd.model_dirs(args.model_selection)
    if args.models:
        unknown = sorted(set(args.models) - set(models))
        if unknown:
            raise SystemExit(f"[export] not dataset models: {unknown}")
        models = [m for m in models if m in set(args.models)]

    t0 = time.time()
    jobs, skipped = [], {}
    for m in models:
        model_dir = os.path.join(args.dataset_root, m)
        work_model_dir = os.path.join(args.work_dir or args.dataset_root, m)
        complete, n, names = vd.completeness(m, ostore.dataset_store_dir(work_model_dir), grid)
        if not complete:
            skipped[m] = n
            print(f"[export] SKIP {m}: incomplete, {n:,} of {len(grid):,} simulations", flush=True)
            continue
        jobs += [(m, model_dir, work_model_dir, name) for name in names]
    print(f"[export] {len(models) - len(skipped)} complete models, {len(jobs)} store files, "
          f"{args.workers} workers", flush=True)

    summary = {m: {"simulations": 0, "files_written": 0} for m in models if m not in skipped}
    with Pool(args.workers) as pool:
        for k, (m, name, n_sims, n_files) in enumerate(pool.imap_unordered(export_file, jobs), 1):
            summary[m]["simulations"] += n_sims
            summary[m]["files_written"] += n_files
            print(f"[export] {k}/{len(jobs)} {name}: {n_sims:,} simulations, {n_files:,} files written "
                  f"({time.time() - t0:.0f} s)", flush=True)
    wrong = {m: s["simulations"] for m, s in summary.items() if s["simulations"] != len(grid)}
    if wrong:
        raise SystemExit(f"[export] ERROR: simulations exported differ from {len(grid):,}: {wrong}")
    for m, s in sorted(summary.items()):
        print(f"[export] {m}: {s['simulations']:,} simulations, {s['files_written']:,} files written", flush=True)
    print(f"[export] done: {len(summary)} models exported, {len(skipped)} skipped "
          f"({time.time() - t0:.0f} s)", flush=True)
    if args.done_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.done_file)), exist_ok=True)
        tmp = args.done_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"exported": summary, "skipped_incomplete": skipped}, f, indent=1)
            f.write("\n")
        os.replace(tmp, args.done_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
