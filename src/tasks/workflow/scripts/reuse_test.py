#!/usr/bin/env python3
"""
reuse_test.py -- reuse test of the offline runs (change offline-dataset-simulations, design D5).

Before converting offline runs into the dataset, we show that the extraction
path produces exactly the same simulations. Sample:
  - one model per family (7), chosen with SAMPLING_SEED;
  - 2 offline contexts per model, chosen with SAMPLING_SEED;
  - the initial condition assigned to the model in the offline;
  - the replicate rotating 1, 2, 3, 1, ... over the 14 runs, so that every PhysiCell
    seed (0, 1, 2) is tried at least once.
The 14 runs are redone with the extraction code (payload of
data_extraction_hpc, worker local_pool_chunk_worker, postprocess) and
compared with the offline ones:
  - cell_data: identical in every field and value, with no tolerance, with positions
    at 0.01 um on both sides (cell_positions: the offline runs are in the store,
    the extraction rounds at merge; change offline-compact-chunk-storage);
  - input_parameters: identical in every field, no key excluded;
  - run_info (how it stopped, how many frames: change offline-dataset-failures-cell-cap): identical.
It writes reuse_test.json with the result per run; status "passed" only if all 14
match. It must be redone if the simulation code or the container changes.

The 14 runs run on the same local-pool backend as the extraction (HPC).
"""

import argparse
import gzip
import json
import os
import shutil

from initial_positions import model_stream, load_initial_conditions
from convert_sampling_to_dataset import read_subjects_csv
from cell_positions import round_cell_data
import offline_store as ostore

N_CONTEXTS_PER_MODEL = 2


def choose_sample(subjects_rows, seed, candidate_contexts):
    """[(family, model, subject_index, condition, context_number, replicate)], 14 run.

    Model and contexts come from seeded streams per family (model_stream), not
    from a shared generator: the choice for one family does not depend on the others."""
    by_family = {}
    for row in subjects_rows:
        by_family.setdefault(row["family"], []).append(row)
    sample = []
    for family in sorted(by_family):
        rows = sorted(by_family[family], key=lambda r: int(r["index"]))
        rng = model_stream(seed, "reuse_test", family)
        row = rows[rng.randrange(len(rows))]
        for context in sorted(rng.sample(list(candidate_contexts), N_CONTEXTS_PER_MODEL)):
            sample.append([family, row["model"], int(row["index"]), int(row["initial_condition"]), context])
    return [tuple(s) + ((j % 3) + 1,) for j, s in enumerate(sample)]


def offline_job(subject_index, context_number, replicate):
    return f"subject_{subject_index}_context_{context_number - 1}_rep_{replicate - 1}"


def offline_runs(sampling_dir, sample):
    """{job: (cell_data, input_parameters, run_info)} of the offline runs of the sample
    present in the store, with all three files. cell_data rebuilt from the store
    (positions at 0.01 um, z = 0), the other two from their original text."""
    store = ostore.OfflineStore(os.path.join(sampling_dir, "store"))
    jobs = {offline_job(s[2], s[4], s[5]) for s in sample}
    out = {}
    for job, record in store.iter_records(jobs):
        files = record["files"]
        ip, ri = f"input_parameters_{job}.json", f"run_info_{job}.json"
        if ip in files and ri in files:
            out[job] = (ostore.decode_cell_data(record), json.loads(files[ip]), json.loads(files[ri]))
    return out


def first_difference(a, b, path=""):
    """The first field where two JSON structures differ, or None."""
    if type(a) != type(b):
        return f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}: present on one side only"
            d = first_difference(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def run_extraction_path(sample, args, conditions):
    """Redoes the runs of the sample with the extraction code. Returns
    {(family, model, cond, ctx, rep): (cell_data, input_parameters, run_info) or None},
    read from the model store (change extraction-compact-storage, D7)."""
    import data_extraction_hpc as d
    d.CONDITIONS = conditions
    d.GRID_SEED, d.SUBSAMPLE_SEED, d.N_OFFLINE, d.GRID_SIZE = args.grid_seed, args.sampling_seed, args.n_offline, args.grid_size
    d.N_REPLICATES, d.SAVE_TIME = args.replicates, args.save_time
    d.MAX_LIVE_CELLS = args.max_live_cells
    # A new folder for every execution: with runs already present the extraction
    # would skip them and the test would pass without redoing anything.
    import time
    d.base_mount_path = os.path.join(os.path.abspath(args.scratch_dir), time.strftime("run_%Y%m%d_%H%M%S"))
    if os.path.exists(d.base_mount_path):
        raise SystemExit(f"{d.base_mount_path} already exists: wait a second and rerun")
    os.makedirs(d.base_mount_path)
    print(f"Reuse test runs in {d.base_mount_path}")
    d.times_dir = os.path.join(d.base_mount_path, "times")
    # Accounts of the EXTRACTION_HPC block and a check at startup (change two-hpc-accounts-offline).
    d.prepare_accounts(args.accounts, args.pool_script_name, preflight=not args.no_preflight)
    combos = d.planned_contexts(args.grid_seed, args.sampling_seed, args.n_offline, args.grid_size,
                                sorted({s[4] for s in sample}))
    by_model = {}
    for family, model, _, cond, ctx, rep in sample:
        by_model.setdefault((family, model), []).append((cond, ctx, rep, combos[ctx]))
    out = {}
    for (family, model), units in sorted(by_model.items()):
        os.makedirs(os.path.join(d.base_mount_path, family), exist_ok=True)
        for ext in ("bnd", "cfg"):
            shutil.copyfile(os.path.join(args.pool, family, f"{model}.{ext}"),
                            os.path.join(d.base_mount_path, family, f"{model}.{ext}"))
        model_tag = f"{family}_{model}"
        base_model_dir = os.path.join(d.base_mount_path, model_tag)
        d.run_for_one_model_local_pool(family, model, None, poll_interval_seconds=args.poll_interval,
                                       work_units=units, label="reuse_test")
        out.update({(family, model, *key): v for key, v in extraction_runs(
            base_model_dir, [(cond, ctx, rep) for cond, ctx, rep, _ in units]).items()})
    return out


def extraction_runs(base_model_dir, units):
    """{(cond, ctx, rep): (cell_data, input_parameters, run_info) or None} from the model
    store: None if the run is not there or lacks a file."""
    stems = {f"{cond}_{ctx}_{rep}": (cond, ctx, rep) for cond, ctx, rep in units}
    store = ostore.OfflineStore(ostore.dataset_store_dir(base_model_dir), key="sim_id")
    out = {key: None for key in stems.values()}
    for stem, record in store.iter_records(stems):
        job, files = record["job"], record["files"]
        ip, ri = f"input_parameters_{job}.json", f"run_info_{job}.json"
        if ip in files and ri in files:
            out[stems[stem]] = (ostore.decode_cell_data(record), json.loads(files[ip]), json.loads(files[ri]))
    return out


def compare_run(off, ext):
    """Fields of the comparison of one run: offline (cell_data, input_parameters, run_info)
    against extraction (same triple or None)."""
    if ext is None:
        return dict(cell_data_equal=False, input_parameters_equal=False, run_info_equal=False,
                    difference="extraction run produced no files")
    # round_cell_data on the extraction side changes nothing if the merge has already
    # rounded (idempotent): it is made explicit here.
    cd = first_difference(off[0], round_cell_data(ext[0]))
    ipd = first_difference(off[1], ext[1])
    rid = first_difference(off[2], ext[2])
    return dict(cell_data_equal=cd is None, input_parameters_equal=ipd is None, run_info_equal=rid is None,
                difference=("cell_data " + cd) if cd else (("input_parameters " + ipd) if ipd else
                                                           (("run_info " + rid) if rid else None)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True)
    ap.add_argument("--pool", required=True, help="selected_pool (the .bnd/.cfg of the models of the sample)")
    ap.add_argument("--initial-conditions", required=True)
    ap.add_argument("--sampling-seed", type=int, required=True)
    ap.add_argument("--grid-seed", type=int, required=True)
    ap.add_argument("--n-offline", type=int, required=True)
    ap.add_argument("--grid-size", type=int, required=True)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--save-time", type=int, default=60)
    ap.add_argument("--max-live-cells", type=int, required=True,
                    help="OFFLINE_EXTRACTION_MAX_LIVE_CELLS: the same cap as the offline")
    ap.add_argument("--scratch-dir", required=True,
                    help="Where to write the redone runs (outside the dataset), in a new subfolder per execution")
    ap.add_argument("--output", required=True, help="reuse_test.json")
    ap.add_argument("--pool-script-name", default="extraction_pool_job.sh")
    ap.add_argument("--poll-interval", type=int, default=30)
    ap.add_argument("--accounts", required=True,
                    help="JSON of the EXTRACTION_HPC block of the config plus remote_url of the default account "
                         "(change two-hpc-accounts-offline)")
    ap.add_argument("--no-preflight", action="store_true", help="TEST ONLY: skips the account check")
    ap.add_argument("--stale-minutes", type=int, default=1500)
    ap.add_argument("--test-contexts", default=None,
                    help="TEST ONLY (task 8.1): contexts to choose from instead of 1..n-offline")
    args = ap.parse_args()

    import data_extraction_hpc as d
    import pool_accounts as pa
    try:
        pa.parse_accounts(args.accounts, "EXTRACTION_HPC")
    except ValueError as e:
        ap.error(str(e))
    d.STALE_MINUTES = args.stale_minutes

    conditions = load_initial_conditions(args.initial_conditions)
    rows = read_subjects_csv(os.path.join(args.sampling_dir, "subjects.csv"))
    candidates = (range(1, args.n_offline + 1) if args.test_contexts is None
                  else [int(x) for x in args.test_contexts.split(",")])
    sample = choose_sample(rows, args.sampling_seed, candidates)
    print(f"Reuse test: {len(sample)} runs, replicates used {sorted({s[5] for s in sample})}")

    offline = offline_runs(args.sampling_dir, sample)
    missing = [s for s in sample if offline_job(s[2], s[4], s[5]) not in offline]
    if missing:
        raise SystemExit(f"Offline runs of the sample not available yet ({len(missing)} of {len(sample)}, "
                         f"e.g. {missing[0]}). Run the reuse test once they exist.")

    redone = run_extraction_path(sample, args, conditions)
    runs, passed = [], True
    for family, model, subject_index, cond, ctx, rep in sample:
        entry = {"family": family, "model": model, "subject_index": subject_index, "initial_condition": cond,
                 "context": ctx, "replicate": rep}
        entry.update(compare_run(offline[offline_job(subject_index, ctx, rep)],
                                 redone[(family, model, cond, ctx, rep)]))
        passed &= entry["cell_data_equal"] and entry["input_parameters_equal"] and entry["run_info_equal"]
        runs.append(entry)
        print(f"  {family}/{model} cond {cond} ctx {ctx} rep {rep}: "
              f"{'identical' if entry['difference'] is None else 'DIFFERENT -- ' + entry['difference']}")

    result = {"status": "passed" if passed else "failed", "sampling_seed": args.sampling_seed,
              "n_runs": len(runs), "replicates_used": sorted({r["replicate"] for r in runs}), "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=1)
    print(f"Reuse test {result['status']}: {sum(r['difference'] is None for r in runs)}/{len(runs)} identical. "
          f"Wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
