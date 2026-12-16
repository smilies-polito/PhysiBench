#!/usr/bin/env python3
"""
migrate_results_to_store.py
---------------------------
Moves, once only, the simulations already unpacked in results/ into the offline store
(change offline-compact-chunk-storage, design D8). Runs in the background, even while
the client is running.

  - Each job in results/ goes into the store of the attempt that submitted it, read from
    chunk_logs/<attempt>/submitted.json. If a job is in several attempts, the last one
    submitted wins. A job that belongs to no known attempt goes into store/legacy.
  - The stores are named <attempt>.migrated: it can run while the client is running
    (user decision of 2026-12-04), and the client never saves a job that is in results/,
    so the two never write the same file or the same simulation.
  - It skips jobs that are already in an index: it can be stopped and restarted.
  - Each attempt is first written to store/.migrating/, then read back and compared with
    the original: cell_data equal after rounding (cell_positions), the other files equal
    byte for byte. Only if everything matches do the store and the index move to store/,
    the store first. At the first difference it stops and reports it. That attempt is
    not published.
  - It reads results/ and never writes to it.

Usage:
  python migrate_results_to_store.py --sampling-dir output/sampling [--workers 4]
"""

import argparse
import glob
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from cell_positions import round_cell_data
import offline_store as ostore

LEGACY = "legacy"
SUFFIX = ".migrated"
STAGING = ".migrating"


def attempt_of_jobs(chunk_logs):
    """{job: attempt} from chunk_logs/*/submitted.json; the last one submitted wins."""
    recs = []
    for path in glob.glob(os.path.join(chunk_logs, "*", "submitted.json")):
        with open(path) as f:
            r = json.load(f)
        recs.append((float(r.get("submitted_at") or 0), r["attempt"], r.get("job_names") or []))
    out = {}
    for _, attempt, jobs in sorted(recs):
        for j in jobs:
            out[j] = attempt
    return out


def verify(store_path, originals):
    """Read the store back and compare each row with the digest of the original.
    Return None or the first difference."""
    seen = set()
    with gzip.open(store_path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            job = rec["job"]
            if job not in originals:
                return f"{job}: in the store but not among the jobs read"
            if ostore.record_digest(ostore.decode_cell_data(rec), rec["files"]) != originals[job]:
                return f"{job}: the reconstruction differs from the original"
            seen.add(job)
    if seen != set(originals):
        return f"{len(set(originals) - seen)} jobs read but not in the store (e.g. {sorted(set(originals) - seen)[0]})"
    return None


def migrate_attempt(results_dir, store_dir, name, jobs):
    """Store and index of attempt `name` with the given jobs. Return (name, n, seconds, error)."""
    t0 = time.time()
    staging = os.path.join(store_dir, STAGING)
    originals = {}

    def remember(job, cell_data, files):
        originals[job] = ostore.record_digest(round_cell_data(cell_data), files)

    name = name + SUFFIX
    published = ostore.store_from_dir(results_dir, staging, name, jobs=jobs, on_record=remember)
    if not published:
        return name, 0, time.time() - t0, None
    err = verify(os.path.join(staging, name + ostore.STORE_SUFFIX), originals)
    if err is not None:
        return name, len(published), time.time() - t0, err
    final = ostore.free_name(store_dir, name)
    os.replace(os.path.join(staging, name + ostore.STORE_SUFFIX), os.path.join(store_dir, final + ostore.STORE_SUFFIX))
    os.replace(os.path.join(staging, name + ostore.INDEX_SUFFIX), os.path.join(store_dir, final + ostore.INDEX_SUFFIX))
    return final, len(published), time.time() - t0, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True, help="output/sampling (results/, chunk_logs/, store/)")
    ap.add_argument("--workers", type=int, default=4, help="attempts converted in parallel")
    args = ap.parse_args()

    results_dir = os.path.join(args.sampling_dir, "results")
    store_dir = os.path.join(args.sampling_dir, "store")
    t0 = time.time()
    print(f"[migrate] reading {results_dir}", flush=True)
    in_results = sorted(e.name for e in os.scandir(results_dir) if e.is_dir())
    print(f"[migrate] {len(in_results):,} folders in results/ ({time.time() - t0:.0f} s)", flush=True)

    store = ostore.OfflineStore(store_dir)
    owner = attempt_of_jobs(os.path.join(args.sampling_dir, "chunk_logs"))
    groups = {}
    skipped = 0
    for job in in_results:
        if store.has(job):
            skipped += 1
            continue
        groups.setdefault(owner.get(job, LEGACY), []).append(job)
    print(f"[migrate] {skipped:,} already in the store; to convert {sum(map(len, groups.values())):,} "
          f"in {len(groups)} attempts", flush=True)

    os.makedirs(os.path.join(store_dir, STAGING), exist_ok=True)
    total, failed = 0, None
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(migrate_attempt, results_dir, store_dir, name, jobs): name
                for name, jobs in sorted(groups.items())}
        for fut in as_completed(futs):
            name, n, secs, err = fut.result()
            if err is not None:
                failed = failed or f"{futs[fut]}: {err}"
                print(f"[migrate] DIFFERENCE in {futs[fut]}: {err}. Not published.", flush=True)
                for f in futs:
                    f.cancel()
                continue
            total += n
            print(f"[migrate] {name}: {n:,} jobs verified and saved in {secs:.0f} s "
                  f"(total {total:,}, {time.time() - t0:.0f} s)", flush=True)

    try:
        os.rmdir(os.path.join(store_dir, STAGING))
    except OSError:
        pass
    # Final check: no job in two indexes (OfflineStore raises StoreError).
    final = ostore.OfflineStore(store_dir)
    missing = [j for j in in_results if not final.has(j)]
    print(f"[migrate] store: {len(final.where):,} jobs in {len(final.names())} indexes; "
          f"in results/ but not in the store: {len(missing):,}"
          + (f" (es. {missing[:3]}: without finished.ok or cell_data, as for the client)" if missing else ""),
          flush=True)
    if failed:
        print(f"[migrate] STOPPED: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
