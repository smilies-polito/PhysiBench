#!/usr/bin/env python3
"""
release_suite_files.py
----------------------
Copies the screening results released with the benchmark suite (paper, Data
Records, "Benchmark model suite") into the suite folder:

  final_pool.csv          output/filtering
  per_simulation.csv.gz   output/offline_metrics (offline-screening measurements)
  model_selection.json    output/filtering

The sources stay where they are (other rules read them). Each copy is written to a
temporary file, renamed, and checked against the sha256 of its source. A JSON record
of the copies (source, destination, sha256, bytes) is written last.

Usage:
  python release_suite_files.py --suite-dir D --final-pool F --per-simulation P \
      --model-selection M --record R
"""

import argparse
import hashlib
import json
import os
import shutil
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_checked(src, dst):
    """Copy src to dst (temp then rename); fail if the sha256 differ."""
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    s, d = sha256(src), sha256(dst)
    if s != d:
        raise SystemExit(f"copy of {src} to {dst}: sha256 differs ({s} vs {d})")
    return {"source": os.path.abspath(src), "destination": os.path.abspath(dst),
            "sha256": d, "bytes": os.path.getsize(dst)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite-dir", required=True)
    ap.add_argument("--final-pool", required=True)
    ap.add_argument("--per-simulation", required=True)
    ap.add_argument("--model-selection", required=True)
    ap.add_argument("--record", required=True, help="JSON record of the copies (written last)")
    args = ap.parse_args()

    if not os.path.isfile(os.path.join(args.suite_dir, "variant_models_manifest.json")):
        raise SystemExit(f"{args.suite_dir}: no variant_models_manifest.json, not a suite folder")
    copies = []
    for src in (args.final_pool, args.per_simulation, args.model_selection):
        if not os.path.isfile(src):
            raise SystemExit(f"missing source {src}")
        copies.append(copy_checked(src, os.path.join(args.suite_dir, os.path.basename(src))))
        print(f"[release_suite_files] {os.path.basename(src)}: {copies[-1]['bytes']:,} bytes, "
              f"sha256 {copies[-1]['sha256']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
    tmp = args.record + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"suite_dir": os.path.abspath(args.suite_dir), "copies": copies}, f, indent=1)
        f.write("\n")
    os.replace(tmp, args.record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
