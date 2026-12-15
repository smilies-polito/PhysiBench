#!/usr/bin/env python3
"""
convert_sampling_to_dataset.py
------------------------------
Brings into the trajectory dataset the simulations already run during the
offline filtering, for the models selected for the dataset.

Why it exists
-------------
Contexts 1-215 of the filtering are the first 215 of the single numbering
(doe_covering_array.numbered_contexts), and the two phases run with the same
parameters, the same replicate seeds and the same postprocess on the node. For a
selected model, its offline runs under the initial condition assigned to it
are therefore the same ones that the extraction would produce: reusing them
saves 60 x 215 x 3 = 38,700 simulations. The other 4 conditions are simulated
by the extraction (change offline-dataset-simulations).

That they really are the same is shown by the reuse test (reuse_test.py): without
a passed reuse_test.json the conversion does not start.

What it does
------------
Copies every offline run from the offline store (store/*.jsonl.gz, change
offline-compact-chunk-storage) into the model store in the dataset, with the
dataset sim_id (change extraction-compact-storage, D5):
  job subject_{i}_context_{c}_rep_{r} in the offline store
    -> <model>/data/store/offline_reuse.jsonl.gz, sim_id {condition}_{c+1}_{r+1}
Offline index c = context number c + 1; 0-based replicate r = replicate r + 1.
The content stays that of the offline (positions at 0.01 um, original text
of the other files); no file per simulation. The sim_ids already in the model
store are skipped, so the conversion can be rerun.
For each model it writes converted.json with the list of copied simulations: the
manifest reads it to mark those simulations with origin "offline".
It also writes the compute times of each run (from its CPU_time_<job>.csv) into the
times file of the model, as the extraction does for its own (change
pre-offline-fixes, D6): without this, the dataset lacked the times of contexts 1-215.
A sim_id already in the file is not rewritten.

What it does NOT do
-------------------
It does not adapt or repair: a missing run is still to be simulated, and the
extraction simulates it.
"""

import argparse
import json
import os

import dataset_times
import offline_store as ostore

CONVERTED_FILE = "converted.json"


def load_selected_models(selection_path):
    """[(reference_model, variant_ID, model_ID)] da model_selection.json."""
    with open(selection_path) as f:
        records = json.load(f)
    return [(r["reference_model"], r["variant_ID"], None if r.get("model_ID") is None else str(r["model_ID"]))
            for r in records]


def model_dir_name(family, variant, model_id):
    return f"{family}_{variant}" if model_id is None else f"{family}_{variant}_{model_id}"


SUBJECTS_HEADER = ["index", "family", "model", "interface", "initial_condition"]  # = offline_sampling.SUBJECTS_HEADER


def read_subjects_csv(path):
    """subjects.csv in the format with a header (offline_sampling.write_subjects_csv).
    Read here without importing offline_sampling, which brings scipy along."""
    import csv
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != SUBJECTS_HEADER:
            raise SystemExit(f"{path}: header {header}, expected {SUBJECTS_HEADER} (old format?)")
        return [dict(zip(SUBJECTS_HEADER, row)) for row in reader if row]


def require_passed_reuse_test(path):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"Reuse test result {path!r} not found: run reuse_test.py first. Nothing converted.")
    with open(path) as f:
        result = json.load(f)
    if result.get("status") != "passed":
        raise SystemExit(f"Reuse test {path} has status {result.get('status')!r}, not 'passed'. Nothing converted.")


def offline_job_name(subject_idx, ctx_idx, rep_idx):
    """The same scheme as offline_sampling._job_name."""
    return f"subject_{subject_idx}_context_{ctx_idx}_rep_{rep_idx}"


def convert_model(subject_idx, condition, model_key, n_offline, store, dataset_root, n_replicates,
                  dry_run=False, times_dir=None):
    """Copies the offline runs of a model from the offline store (ostore.OfflineStore)
    into the model store in the dataset (D5). Returns (copied, missing)."""
    model_store_dir = ostore.dataset_store_dir(os.path.join(dataset_root, model_key))
    present = set(ostore.OfflineStore(model_store_dir, key="sim_id").where)
    writer = None
    if not dry_run:
        writer = ostore.StoreWriter(model_store_dir, ostore.free_name(model_store_dir, "offline_reuse"), key="sim_id")

    # Offline index c = context c + 1 of the single numbering (the first n_offline).
    # contexts.pickle is not read again: it is written by offline_sampling run as
    # __main__ and another script does not reopen it.
    stems = {}
    for ctx_idx in range(n_offline):
        for rep_idx in range(n_replicates):
            stems[offline_job_name(subject_idx, ctx_idx, rep_idx)] = f"{condition}_{ctx_idx + 1}_{rep_idx + 1}"

    # One pass over the stores that hold the runs of the model. All four files
    # must be there; how it stopped and how many frames it has are in run_info
    # (change offline-dataset-failures-cell-cap, D4), the times in CPU_time (pre-offline-fixes, D6).
    cpu_rows = {}
    try:
        for job, record in store.iter_records(stems):
            files = record["files"]
            names = {k: f"{k}_{job}.{ext}" for k, ext in (("input_parameters", "json"), ("run_info", "json"),
                                                          ("CPU_time", "csv"))}
            if not all(n in files for n in names.values()):
                continue
            stem = stems[job]
            if writer is not None and stem not in present:
                writer.add(job, ostore.decode_cell_data(record), files, sim_id=stem)
            cpu_rows[job] = dataset_times.parse_cpu_time_text(files[names["CPU_time"]])
        if writer is not None:
            writer.close()
    except BaseException:
        if writer is not None:
            writer.abort()
        raise

    copied, missing = [], []
    if not dry_run:
        times_csv = dataset_times.times_csv_path(times_dir, model_key)
    for job, stem in stems.items():
        if job not in cpu_rows:
            missing.append(stem)
            continue
        if not dry_run:
            # Also for runs copied earlier, if their sim_id is missing (D7: no duplicates).
            dataset_times.append_times_row(times_csv, {"job_name": job, "sim_id": stem, **cpu_rows[job]})
        copied.append(stem)

    if not dry_run:
        dataset_times.update_total_row(times_csv)
        record = {"origin": "offline", "initial_condition": condition, "subject_index": subject_idx,
                  "simulations": copied}
        tmp = os.path.join(dataset_root, model_key, f"{CONVERTED_FILE}.tmp")
        with open(tmp, "w") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, os.path.join(dataset_root, model_key, CONVERTED_FILE))
    return copied, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True,
                    help="Sampling directory (subjects.csv, store/)")
    ap.add_argument("--n-offline", type=int, required=True,
                    help="sampling_number_of_contexts (215): the offline contexts are 1..n-offline")
    ap.add_argument("--selected-models", required=True,
                    help="model_selection.json: the models selected for the dataset")
    ap.add_argument("--initial-conditions", required=True,
                    help="initial_conditions.json: checks that the conditions of the subjects exist")
    ap.add_argument("--reuse-test", required=True, help="reuse_test.json: must have status 'passed'")
    ap.add_argument("--work-dir", "--dataset-root", dest="dataset_root", required=True,
                    help="Working folder of the extraction (config extraction_work_dir): writes "
                         "<work>/<model>/data/store and <work>/<model>/converted.json")
    ap.add_argument("--times-dir", required=True,
                    help="Times folder of the dataset (config extraction_times_dir): one row per copied run")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--done-marker", default=None,
                    help="File written when the conversion is finished (output of the Snakemake rule)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Checks matches and reports, without writing anything")
    args = ap.parse_args()

    require_passed_reuse_test(args.reuse_test)
    from initial_positions import load_initial_conditions
    conditions = load_initial_conditions(args.initial_conditions)

    subjects = {(row["family"], row["model"]): (int(row["index"]), int(row["initial_condition"]))
                for row in read_subjects_csv(os.path.join(args.sampling_dir, "subjects.csv"))}
    store = ostore.OfflineStore(os.path.join(args.sampling_dir, "store"))
    models = load_selected_models(args.selected_models)

    print(f"{len(models)} selected models, {args.n_offline} offline contexts, {args.replicates} replicates "
          f"-> up to {args.n_offline * args.replicates} reused simulations per model (assigned condition)")

    total_copied = total_missing = 0
    summary = []
    for family, variant, model_id in models:
        model_key = model_dir_name(family, variant, model_id)
        if (family, variant) not in subjects:
            raise SystemExit(f"{model_key}: not among the offline subjects; the selected list and "
                             f"subjects.csv do not match.")
        subject_idx, condition = subjects[(family, variant)]
        if condition not in conditions:
            raise SystemExit(f"{model_key}: condition {condition} is not in {args.initial_conditions}")
        copied, missing = convert_model(subject_idx, condition, model_key, args.n_offline, store,
                                        args.dataset_root, args.replicates, dry_run=args.dry_run,
                                        times_dir=args.times_dir)
        total_copied += len(copied)
        total_missing += len(missing)
        summary.append({"model": model_key, "initial_condition": condition, "copied": len(copied),
                        "missing": missing})
        note = "" if not missing else f", {len(missing)} missing ({missing[0]}...) to simulate"
        print(f"  {model_key} (condition {condition}): {len(copied)} copied{note}")

    print(f"\nTotal: {total_copied} copied, {total_missing} missing (the extraction simulates them)")
    if args.dry_run:
        print("(dry run: no file written)")
    elif args.done_marker:
        os.makedirs(os.path.dirname(os.path.abspath(args.done_marker)), exist_ok=True)
        with open(args.done_marker, "w") as f:
            json.dump({"copied": total_copied, "missing": total_missing, "models": summary}, f, indent=1)


if __name__ == "__main__":
    main()
