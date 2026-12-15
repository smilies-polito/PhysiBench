"""What the interface assignment changes in each source model (change interface-effect-quantification).

Answers R3.3.a ("quantify how the interface reassignment changes the source model's
dynamics") with two parts only, as answered to the co-author on 2026-12-12 (question 16):

  A. structure   for each of the 57 parent interfaces, the regulatory graph of the source
                 reference model against that of the interface model, arc by arc, after
                 mapping the four source nodes to their role names. make_generic renames the
                 four role nodes and sets the input rule to itself (input_sub = input_sub) so
                 that the simulator can set it: the arcs entering the input node are removed
                 and a positive self-regulation is added. Nothing else should change; the
                 table reports it per interface.
  B. behaviour   per family, the pairwise distances between the interface candidates of the
                 same source network on the 48 phase-1 protocols, with the distance of the
                 batch max-min selection used as it is: D = sqrt(E), E = energy distance
                 (V-statistic) between the replicate signatures (selection_maxmin). The
                 candidates are those of the selection pool: complete candidates in draw
                 order, the rows of <family>/D.npy. Families taken in full without D.npy are
                 computed with the same function; a family with one interface has no distance.

No other comparison (mutants, other scales) and no randomness.

Graph: regulatory_graph.regulatory_graph (Richard 2019), signed arcs: a regulator acting both
ways on a target gives one positive and one negative arc, as in the released edge list.

Outputs in --out: input_cut.csv, interface_distances.csv, interface_pairs.csv.gz,
figure_interface_distances.pdf|png, run_info.json.
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import physibench_palette as pal
import numpy as np
import pandas as pd

import regulatory_graph as rg
import selection_maxmin as sm

FAMILY_ORDER = ["EGFTNF", "cell_cycle", "drosophila", "gastric_cancer", "macrophage",
                "prostate_cancer", "tnf_cell_fate"]
FAMILY_LABEL = {"EGFTNF": "EGF/TNF", "cell_cycle": "Cell cycle", "drosophila": "Drosophila",
                "gastric_cancer": "Gastric cancer", "macrophage": "Macrophage",
                "prostate_cancer": "Prostate cancer", "tnf_cell_fate": "TNF cell fate"}
ROLES = ["input_sub", "Survival", "Apoptosis", "NonACD"]
INPUT = "input_sub"
CHECK_TOL = 1e-9


class InterfaceEffectError(RuntimeError):
    pass


# ---------------------------------------------------------------- part A
def signed_arcs(bnd, rename=None):
    """{(regulator, target, sign)} of the regulatory graph of bnd, node names mapped by rename."""
    rename = rename or {}
    P, N, names = rg.regulatory_graph(bnd, bnd[:-4] + ".cfg")
    names = [rename.get(n, n) for n in names]
    out = set()
    for sign, M in (("+", P), ("-", N)):
        for t, r in zip(*np.nonzero(M)):
            out.add((names[r], names[t], sign))
    return out


def compare_arcs(source_arcs, interface_arcs, input_name=INPUT):
    """Counts of part A for one interface, from the two signed arc sets (source already renamed)."""
    removed = source_arcs - interface_arcs
    added = interface_arcs - source_arcs
    into = {a for a in source_arcs if a[1] == input_name}

    def fmt(arcs):
        return ";".join(f"{r}{s}>{t}" for r, t, s in sorted(arcs))

    return {
        "arcs_source": len(source_arcs),
        "arcs_interface": len(interface_arcs),
        "arcs_into_input_before": len(into),
        "regulators_of_input_before": len({r for r, _, _ in into if r != input_name}),
        "arcs_removed": len(removed),
        "arcs_added": len(added),
        "removed_outside_input": sum(1 for a in removed if a[1] != input_name),
        "added_outside_input": sum(1 for a in added if a[1] != input_name),
        "removed_arcs": fmt(removed),
        "added_arcs": fmt(added),
    }


def part_a(assignment_path, reference_dir, interface_dir, read):
    rows = []
    with open(assignment_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    missing = []
    for a in records:
        fam, iid = a["family"], a["interface"]
        src = os.path.join(reference_dir, fam, fam + ".bnd")
        itf = os.path.join(interface_dir, fam, "models", iid + ".bnd")
        if set(a.get("roles", {})) != set(ROLES):
            missing.append(f"{iid} (assignment record)")
        for p in (src, src[:-4] + ".cfg", itf, itf[:-4] + ".cfg"):
            if not os.path.isfile(p):
                missing.append(f"{iid} ({p})")
    if missing:
        raise InterfaceEffectError("missing inputs for interfaces: " + ", ".join(missing))
    cache = {}
    for a in records:
        fam, iid = a["family"], a["interface"]
        src = os.path.join(reference_dir, fam, fam + ".bnd")
        itf = os.path.join(interface_dir, fam, "models", iid + ".bnd")
        read += [src, src[:-4] + ".cfg", itf, itf[:-4] + ".cfg"]
        rename = {v["source_node"]: r for r, v in a["roles"].items()}
        key = (fam, tuple(sorted(rename.items())))
        if key not in cache:
            cache[key] = signed_arcs(src, rename)
        row = {"family": fam, "interface": iid}
        for r in ROLES:
            row[f"{r}_source_node"] = a["roles"][r]["source_node"]
            row[f"{r}_reused"] = bool(a["roles"][r]["reused"])
        row.update(compare_arcs(cache[key], signed_arcs(itf)))
        rows.append(row)
    rows.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]) if r["family"] in FAMILY_ORDER else 99,
                             r["interface"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- part B
def _draw_index(cid):
    return int(cid.rsplit("__I", 1)[1])


def pool_ids(sim_dir):
    """Complete candidates in draw order (the rows of the selection matrices)."""
    ids = []
    for name in os.listdir(os.path.join(sim_dir, "state")):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(sim_dir, "state", name)) as f:
            st = json.load(f)
        if st["status"] == "done":
            ids.append(st["id"])
    return sorted(ids, key=_draw_index)


def check_pairs(sim_dir, ids, D, idx):
    """Recompute D on the candidates idx from their signatures; max abs difference to D."""
    sub = [ids[i] for i in idx]
    sigs = sm.load_signatures(sim_dir, sub)
    _, Dr = sm.energy_matrix([sigs[c] for c in sub])
    return float(np.max(np.abs(Dr - D[np.ix_(idx, idx)])))


def family_distances(fam_dir, family, read):
    """(ids, D, kept, note, check) for one family."""
    sim = os.path.join(fam_dir, "sim")
    kept_path = os.path.join(fam_dir, "kept.json")
    with open(kept_path) as f:
        kept_rec = json.load(f)
    read.append(kept_path)
    kept = list(kept_rec["kept"])
    ids = pool_ids(sim)
    d_path = os.path.join(fam_dir, "D.npy")
    if os.path.isfile(d_path):
        read.append(d_path)
        D = np.load(d_path, allow_pickle=False)
        n = int(kept_rec["n_effective"])
        if D.shape != (n, n) or len(ids) < n:
            raise InterfaceEffectError(f"{family}: D.npy {D.shape} does not match n_effective {n} "
                                       f"({len(ids)} complete candidates)")
        ids = ids[:n]
        pos = {c: i for i, c in enumerate(ids)}
        if any(k not in pos for k in kept):
            raise InterfaceEffectError(f"{family}: kept interfaces outside the selection pool")
        idx = sorted({0, n - 1} | {pos[k] for k in kept})
        diff = check_pairs(sim, ids, D, idx)
        if diff > CHECK_TOL:
            raise InterfaceEffectError(f"{family}: recomputed distances differ from D.npy by {diff:.3g}")
        return ids, D, kept, "saved selection matrix (D.npy)", diff
    if len(ids) < 2:
        return ids, None, kept, f"{len(ids)} admissible interface, no pair", None
    sigs = sm.load_signatures(sim, ids)
    for c in ids:
        read.append(os.path.join(sim, "counts", c + ".jsonl"))
    _, D = sm.energy_matrix([sigs[c] for c in ids])
    return ids, D, kept, "all admissible interfaces taken, computed from phase-1 signatures", None


def stats(x, prefix):
    if len(x) == 0:
        return {f"{prefix}_{k}": np.nan for k in ("min", "q25", "median", "q75", "max")}
    q = np.quantile(np.asarray(x, float), [0.25, 0.5, 0.75])
    return {f"{prefix}_min": float(np.min(x)), f"{prefix}_q25": q[0], f"{prefix}_median": q[1],
            f"{prefix}_q75": q[2], f"{prefix}_max": float(np.max(x))}


def part_b(interface_dir, read):
    summary, pairs, checks = [], [], {}
    fams = [f for f in FAMILY_ORDER if os.path.isdir(os.path.join(interface_dir, f))]
    for fam in fams:
        ids, D, kept, note, diff = family_distances(os.path.join(interface_dir, fam), fam, read)
        checks[fam] = diff
        ks = set(kept)
        row = {"family": fam, "n_candidates": len(ids), "n_pairs": 0, "n_kept": len(kept),
               "n_kept_pairs": 0, "source": note}
        allv, keptv = [], []
        if D is not None:
            iu = np.triu_indices(len(ids), 1)
            for i, j in zip(*iu):
                both = ids[i] in ks and ids[j] in ks
                pairs.append({"family": fam, "a": ids[i], "b": ids[j], "both_kept": both,
                              "distance": float(D[i, j])})
                allv.append(D[i, j])
                if both:
                    keptv.append(D[i, j])
        row["n_pairs"], row["n_kept_pairs"] = len(allv), len(keptv)
        row.update(stats(allv, "all"))
        row.update(stats(keptv, "kept"))
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(pairs, columns=["family", "a", "b", "both_kept", "distance"]), checks


# ---------------------------------------------------------------- outputs
def write_csv(df, path):
    tmp = path + ".tmp"
    if path.endswith(".gz"):
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
            gz.write(df.to_csv(index=False, lineterminator="\n", float_format="%.6g").encode())
    else:
        df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.6g")
    os.replace(tmp, path)


def figure(summary, pairs, out_dir):
    fams = list(summary["family"])
    fig, ax = plt.subplots(figsize=(8, 4))
    for x, fam in enumerate(fams, start=1):
        sel = pairs[pairs["family"] == fam]
        if len(sel) == 0:
            ax.text(x, 0.02, "one interface", rotation=90, ha="center", va="bottom",
                    fontsize=8, color=pal.GREY_DARK, transform=ax.get_xaxis_transform())
            continue
        ax.boxplot([sel["distance"].to_numpy()], positions=[x], widths=0.55, showfliers=False,
                   medianprops={"color": pal.GREY}, boxprops={"color": pal.GREY_DARK},
                   whiskerprops={"color": pal.GREY_DARK}, capprops={"color": pal.GREY_DARK})
        k = np.sort(sel.loc[sel["both_kept"], "distance"].to_numpy())
        if len(k):
            off = np.linspace(-0.18, 0.18, len(k)) if len(k) > 1 else np.zeros(1)
            ax.scatter(x + off, k, s=6, color=pal.ACCENT, zorder=3,
                       label="pairs of kept interfaces" if x == 1 else None)
    ax.set_xticks(range(1, len(fams) + 1), [FAMILY_LABEL.get(f, f) for f in fams], rotation=35, ha="right")
    ax.set_ylabel("Distance between interfaces\n(48 phase-1 protocols)")
    ax.set_xlim(0.4, len(fams) + 0.6)
    ax.grid(axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1))
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"figure_interface_distances.{ext}")
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(path, dpi=200, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "matplotlib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interface-dir", required=True)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    read = []
    assignment = os.path.join(a.interface_dir, "interface_assignment.jsonl")
    if not os.path.isfile(assignment):
        raise InterfaceEffectError(f"missing {assignment}")
    read.append(assignment)

    cut = part_a(assignment, a.reference_dir, a.interface_dir, read)
    print(f"A: {len(cut)} interfaces; arcs removed: 0 in {(cut['arcs_removed'] == 0).sum()}, "
          f"median {cut['arcs_removed'].median():g}, max {cut['arcs_removed'].max()}; "
          f"changes outside the input node: "
          f"{int(cut['removed_outside_input'].sum() + cut['added_outside_input'].sum())}")

    summary, pairs, checks = part_b(a.interface_dir, read)
    for _, r in summary.iterrows():
        print(f"B: {r['family']}: {r['n_candidates']} candidates, {r['n_pairs']} pairs, "
              f"median {r['all_median']:.4g}; kept {r['n_kept']} ({r['n_kept_pairs']} pairs), "
              f"median {r['kept_median']:.4g}; {r['source']}")

    os.makedirs(a.out, exist_ok=True)
    write_csv(cut, os.path.join(a.out, "input_cut.csv"))
    write_csv(summary, os.path.join(a.out, "interface_distances.csv"))
    write_csv(pairs, os.path.join(a.out, "interface_pairs.csv.gz"))
    figure(summary, pairs, a.out)
    info = {
        "change": "interface-effect-quantification",
        "graph": "regulatory_graph.regulatory_graph (Richard 2019), signed arcs",
        "distance": "selection_maxmin: D = sqrt(energy distance V-statistic) between replicate signatures, 48 protocols",
        "check_tolerance": CHECK_TOL,
        "check_max_abs_diff": checks,
        "inputs": {p: sha256(p) for p in sorted(set(read))},
        "libraries": lib_versions(),
        "seconds": round(time.time() - t0, 1),
    }
    tmp = os.path.join(a.out, "run_info.json.tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(a.out, "run_info.json"))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except InterfaceEffectError as e:
        sys.exit(f"interface_effect: {e}")
