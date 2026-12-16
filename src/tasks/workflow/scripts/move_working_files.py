"""Move the working files of the extraction out of the released dataset folder.

Change dataset-release-export, D4. After the campaign, the released folder
(config extraction_results_dir) must hold only the files declared in the paper.
The working files move to config extraction_work_dir, with the same layout:

    <root>/<model>/data/store/   -> <work>/<model>/data/store/
    <root>/<model>/converted.json -> <work>/<model>/converted.json
    <root>/times/                 -> <work>/times/
    <root>/extraction.done        -> <work>/extraction.done

Every move is a rename on the same file system, so no file is copied. The script
refuses to start if a destination already exists or if the two folders are on
different file systems. The number of index rows of every model store is counted
before and after the move and must be unchanged; nothing may be left behind.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_store as ostore  # noqa: E402


def model_keys(selection_path):
    with open(selection_path) as f:
        return [f"{m['reference_model']}_{m['variant_ID']}_{m['model_ID']}" for m in json.load(f)]


def index_rows(store_dir):
    return len(ostore.OfflineStore(store_dir, key="sim_id").rows)


def plan(root, work, models):
    """(source, destination) pairs, in order."""
    moves = []
    for m in models:
        moves.append((ostore.dataset_store_dir(os.path.join(root, m)),
                      ostore.dataset_store_dir(os.path.join(work, m))))
        moves.append((os.path.join(root, m, "converted.json"), os.path.join(work, m, "converted.json")))
    moves.append((os.path.join(root, "times"), os.path.join(work, "times")))
    moves.append((os.path.join(root, "extraction.done"), os.path.join(work, "extraction.done")))
    return moves


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-root", required=True, help="Released dataset folder (extraction_results_dir)")
    ap.add_argument("--work-dir", required=True, help="Working folder (extraction_work_dir)")
    ap.add_argument("--model-selection", required=True, help="model_selection.json: the dataset models")
    ap.add_argument("--dry-run", action="store_true", help="Print the moves and check them, move nothing")
    args = ap.parse_args(argv)

    root, work = os.path.abspath(args.dataset_root), os.path.abspath(args.work_dir)
    models = model_keys(args.model_selection)
    moves = plan(root, work, models)

    missing = [s for s, _ in moves if not os.path.exists(s)]
    if missing:
        raise SystemExit(f"[move] {len(missing)} source(s) missing, e.g. {missing[0]}. Nothing moved.")
    present = [d for _, d in moves if os.path.exists(d)]
    if present:
        raise SystemExit(f"[move] {len(present)} destination(s) already exist, e.g. {present[0]}. Nothing moved.")
    os.makedirs(work, exist_ok=True)
    if os.stat(root).st_dev != os.stat(work).st_dev:
        raise SystemExit(f"[move] {root} and {work} are on different file systems: a rename is not "
                         "possible. Nothing moved.")

    before = {m: index_rows(ostore.dataset_store_dir(os.path.join(root, m))) for m in models}
    print(f"[move] {len(models)} models, {sum(before.values()):,} index rows, {len(moves)} moves", flush=True)
    if args.dry_run:
        for s, d in moves:
            print(f"  {s} -> {d}")
        return 0

    for s, d in moves:
        os.makedirs(os.path.dirname(d), exist_ok=True)
        os.rename(s, d)

    left = [s for s, _ in moves if os.path.exists(s)]
    after = {m: index_rows(ostore.dataset_store_dir(os.path.join(work, m))) for m in models}
    changed = {m: (before[m], after[m]) for m in models if before[m] != after[m]}
    if left or changed:
        raise SystemExit(f"[move] FAILED: left behind {left[:3]}, index rows changed {list(changed.items())[:3]}")
    print(f"[move] done: {sum(after.values()):,} index rows in {work}, nothing left in {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
