"""Structural distances on subsets of the suite (change structural-distance-subset-figures).

Reads the full matrices saved by protocols_distance_static.py (no distance is recomputed)
and makes, for the 944 models recommended by offline screening and for the 60 models of
the trajectory dataset, the same figures as for the whole suite: heatmaps ordered by
family and within-family versus between-family distributions with the ratio of means.
The figure and ratio functions are imported from protocols_distance_static.py.

Outputs in --out: subset_models.csv, within_between_subsets.csv, figures/, run_info.json.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import protocols_distance_static as pds

MEASURES = pds.MEASURES
TITLES = {"recommended": "Recommended models", "dataset": "Dataset models"}


class SubsetError(RuntimeError):
    pass


def load_matrices(static_dir):
    with open(os.path.join(static_dir, "models.csv")) as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["model"].rsplit("_", 1)[1]) for r in rows]
    families = [r["family"] for r in rows]
    mats = {}
    for m in MEASURES:
        D = np.load(os.path.join(static_dir, f"distances_{m}.npy"), allow_pickle=False)
        n = len(rows)
        if D.shape != (n, n):
            raise SubsetError(f"{m}: matrix {D.shape} but {n} models")
        if not np.array_equal(D, D.T):
            raise SubsetError(f"{m}: matrix not symmetric")
        if np.any(np.diag(D) != 0):
            raise SubsetError(f"{m}: non-zero diagonal")
        mats[m] = D
    return rows, ids, families, mats


def subsets(final_pool, selection):
    with open(final_pool) as f:
        rec = [int(r["model_ID"]) for r in csv.DictReader(f) if r["recommended"] == "True"]
    with open(selection) as f:
        ds = [int(r["model_ID"]) for r in json.load(f)]
    return {"recommended": rec, "dataset": ds}


def ratio_rows(name, mats, families):
    out = []
    for m, D in mats.items():
        w, b = pds.within_between(D, families)
        out.append({"set": name, "measure": m, "pairs_within": len(w), "pairs_between": len(b),
                    "mean_within": float(w.mean()), "mean_between": float(b.mean()),
                    "ratio_of_means": float(w.mean() / b.mean())})
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "matplotlib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def write_rows(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--static-dir", required=True)
    ap.add_argument("--final-pool", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    rows, ids, families, mats = load_matrices(a.static_dir)
    pos = {mid: i for i, mid in enumerate(ids)}
    subs = subsets(a.final_pool, a.selection)
    missing = sorted({mid for s in subs.values() for mid in s if mid not in pos})
    if missing:
        raise SubsetError(f"models not in the saved matrices: {missing}")

    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    table = ratio_rows("suite", mats, families)
    members = []
    for name, sel in subs.items():
        idx = sorted(pos[mid] for mid in sel)   # order of models.csv: family blocks stay contiguous
        fam = [families[i] for i in idx]
        sub = {m: D[np.ix_(idx, idx)] for m, D in mats.items()}
        table += ratio_rows(name, sub, fam)
        members += [{"subset": name, "index": i, "model": rows[i]["model"], "family": families[i]}
                    for i in idx]
        pds.plot_heatmaps(sub, fam, os.path.join(a.out, "figures", f"{name}_heatmaps.png"),
                          f"{TITLES[name]} ({len(idx)}): structural distances")
        pds.plot_within_between(sub, fam, os.path.join(a.out, "figures", f"{name}_within_between.png"),
                                f"{TITLES[name]} ({len(idx)}): within vs between families")
        print(f"{name}: {len(idx)} models, families " +
              ", ".join(f"{f} {fam.count(f)}" for f in dict.fromkeys(fam)))
    for r in table:
        print(f"{r['set']:12s} {r['measure']:19s} within {r['pairs_within']:7d} between "
              f"{r['pairs_between']:8d} ratio {r['ratio_of_means']:.3f}")

    write_rows(os.path.join(a.out, "subset_models.csv"), members, ["subset", "index", "model", "family"])
    write_rows(os.path.join(a.out, "within_between_subsets.csv"), table,
               ["set", "measure", "pairs_within", "pairs_between", "mean_within", "mean_between",
                "ratio_of_means"])
    inputs = [os.path.join(a.static_dir, "models.csv"), a.final_pool, a.selection] + \
             [os.path.join(a.static_dir, f"distances_{m}.npy") for m in MEASURES]
    info = {"change": "structural-distance-subset-figures",
            "inputs": {p: sha256(p) for p in inputs},
            "sizes": {k: len(v) for k, v in subs.items()},
            "libraries": lib_versions(), "seconds": round(time.time() - t0, 1)}
    tmp = os.path.join(a.out, "run_info.json.tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(a.out, "run_info.json"))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except SubsetError as e:
        sys.exit(f"structural_distance_subsets: {e}")
