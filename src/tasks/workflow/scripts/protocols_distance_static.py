"""Structural distances between the released models (change regulatory-graph-structural-distances).

Each model becomes its regulatory graph (regulatory_graph.py): matrices P and N,
rows = targets, columns = regulators. Three distances with default parameters (no own
solver, no restarts); PD and NGW are the library functions as they are:

  IpsenMikhailov      formula of netrd.distance.IpsenMikhailov (hwhm 0.08), undirected
                      unsigned graph P|N, with each spectral density normalized by the
                      node count of its own graph (netrd 0.3.0 uses the count of the
                      first graph for both; change ipsen-mikhailov-size-normalization)
  PortraitDivergence  netrd.distance.PortraitDivergence, directed unsigned graph P|N,
                      arcs regulator -> target
  NetworkGW           ot.batch.solve_gromov_batch, edge vector (P, N) for each ordered
                      node pair, loss sqeuclidean, symmetric=False; value as returned

All three are deterministic. Library warnings are not silenced.

Outputs (out_dir):
  regulatory_graphs.csv        model, regulator, target, sign (+/-), all released models
  models.csv                   row order of the matrices: index, model, family, nodes, arcs, dual
  distances_<measure>.npy      full symmetric matrix, zero diagonal
  within_between.csv           per set and measure: mean within, mean between, ratio
  control/                     the same for the reference models and their permuted copies,
                               control_summary.csv
  figures/                     heatmaps and within/between distributions, suite and control
  run_info.json                library versions, seed, sizes
Row blocks of the suite matrices are kept in partial_dir (not a Snakemake output), so
an interrupted run resumes without recomputing finished blocks.
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from importlib import metadata
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker (design D3)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import physibench_palette as pal
# Figures are drawn at about the width they are printed (text width, ~6 in), so 9 pt
# text stays about 7 pt or more on paper (change ipsen-mikhailov-size-normalization).
plt.rcParams["font.size"] = 9
import networkx as nx
import numpy as np
import netrd
from ot.batch import solve_gromov_batch
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian

from regulatory_graph import regulatory_graph, edge_rows

MEASURES = ("IpsenMikhailov", "PortraitDivergence", "NetworkGW")
BLOCK_ROWS = 50

# ---- graphs as each measure receives them
def im_graph(P, N):
    """Undirected, unsigned: i and j connected if either regulates the other."""
    A = (P | N)
    G = nx.Graph()
    G.add_nodes_from(range(len(A)))
    t, r = np.nonzero(A)
    G.add_edges_from(zip(r.tolist(), t.tolist()))
    return G


def pd_graph(P, N):
    """Directed, unsigned, arc regulator -> target."""
    A = (P | N)
    G = nx.DiGraph()
    G.add_nodes_from(range(len(A)))
    t, r = np.nonzero(A)
    G.add_edges_from(zip(r.tolist(), t.tolist()))
    return G


def gw_tensor(P, N):
    """Shape (1, n, n, 2): edge vector (P, N) for each ordered node pair."""
    return np.stack([P, N], axis=-1)[None].astype(float)


def prepare(measure, P, N):
    if measure == "IpsenMikhailov":
        return im_graph(P, N)
    if measure == "PortraitDivergence":
        return pd_graph(P, N)
    if measure == "NetworkGW":
        return gw_tensor(P, N)
    raise ValueError(measure)


IM_HWHM = 0.08   # netrd default
IM_NOTE = ("IpsenMikhailov: netrd formula, each spectral density normalized by the node count "
           "of its own graph (netrd 0.3.0 uses the first graph's count for both)")


def ipsen_mikhailov(G1, G2, hwhm=IM_HWHM):
    """Steps of netrd 0.3.0 _im_distance, with norm_k = (n_k - 1) pi/2 - sum arctan(-w_k/hwhm)
    for each graph k, so that both densities integrate to 1. Equal to netrd for graphs of
    equal size; symmetric in the argument order."""
    dens = []
    for G in (G1, G2):
        A = nx.to_numpy_array(G)
        w = np.sqrt(np.abs(eigh(laplacian(A, normed=False))[0][1:]))
        norm = (len(A) - 1) * np.pi / 2 - np.sum(np.arctan(-w / hwhm))
        dens.append((w, norm))
    (w1, n1), (w2, n2) = dens
    d1 = lambda x: np.sum(hwhm / ((x - w1) ** 2 + hwhm ** 2)) / n1
    d2 = lambda x: np.sum(hwhm / ((x - w2) ** 2 + hwhm ** 2)) / n2
    return np.sqrt(quad(lambda x: (d1(x) - d2(x)) ** 2, 0, np.inf, limit=100)[0])


def distance(measure, a, b):
    if measure == "IpsenMikhailov":
        return float(ipsen_mikhailov(a, b))
    if measure == "PortraitDivergence":
        return float(netrd.distance.PortraitDivergence().dist(a, b))
    if measure == "NetworkGW":
        return float(solve_gromov_batch(a, b, symmetric=False).value[0])
    raise ValueError(measure)


# ---- parallel pairs; the prepared objects are inherited by the forked workers
_PREPARED = {}


def _pair(args):
    measure, i, j = args
    return i, j, distance(measure, _PREPARED[measure][i], _PREPARED[measure][j])


def _rows(measure, start, end, n, pool):
    block = np.full((end - start, n), np.nan)
    tasks = [(measure, i, j) for i in range(start, end) for j in range(i + 1, n)]
    for i, j, d in pool.imap_unordered(_pair, tasks, chunksize=64):
        block[i - start, j] = d
    return block


def pairwise(measure, graphs, processes, partial_dir=None, label=""):
    """Full symmetric matrix; with partial_dir, row blocks are saved and reused."""
    _PREPARED[measure] = [prepare(measure, P, N) for P, N in graphs]
    n = len(graphs)
    D = np.zeros((n, n))
    if partial_dir:
        os.makedirs(partial_dir, exist_ok=True)
    t0 = time.time()
    with Pool(processes) as pool:
        for start in range(0, n, BLOCK_ROWS):
            end = min(n, start + BLOCK_ROWS)
            path = os.path.join(partial_dir, f"rows_{start:05d}_{end:05d}.npy") if partial_dir else None
            if path and os.path.exists(path):
                block = np.load(path)
            else:
                block = _rows(measure, start, end, n, pool)
                if path:
                    np.save(path + ".tmp.npy", block)
                    os.replace(path + ".tmp.npy", path)
            for k, i in enumerate(range(start, end)):
                D[i, i + 1:] = block[k, i + 1:]
            print(f"  {label}{measure}: rows {end}/{n} ({time.time() - t0:.0f} s)", flush=True)
    D = D + D.T
    if np.isnan(D).any():
        raise RuntimeError(f"{measure}: missing values in the matrix")
    _PREPARED.pop(measure)
    return D


# ---- models
def list_models(suite_dir, max_per_family, seed):
    """Released models (folders with model.bnd), family = name without _<variant>_<model_ID>."""
    names = sorted(d for d in os.listdir(suite_dir) if os.path.isfile(os.path.join(suite_dir, d, "model.bnd")))
    by_family = {}
    for d in names:
        by_family.setdefault(d.rsplit("_", 2)[0], []).append(d)
    rng = random.Random(seed)
    models = []
    for fam in sorted(by_family):
        ms = by_family[fam]
        if max_per_family != -1 and len(ms) > max_per_family:
            ms = sorted(rng.sample(ms, max_per_family))
        models += [(d, fam, os.path.join(suite_dir, d, "model")) for d in ms]
    return models


def _graph_job(job):
    model, family, stem = job
    P, N, names = regulatory_graph(stem + ".bnd", stem + ".cfg")
    return model, family, P, N, names


def compute_graphs(jobs, processes):
    with Pool(processes) as pool:
        return pool.map(_graph_job, jobs, chunksize=4)


def write_graph_files(out_dir, graphs):
    with open(os.path.join(out_dir, "regulatory_graphs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "regulator", "target", "sign"])
        for model, _, P, N, names in graphs:
            w.writerows(edge_rows(model, P, N, names))
    with open(os.path.join(out_dir, "models.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "model", "family", "nodes", "arcs", "dual_regulations"])
        for k, (model, family, P, N, names) in enumerate(graphs):
            w.writerow([k, model, family, len(names), int((P | N).sum()), int((P & N).sum())])


# ---- summaries and figures
def within_between(D, families):
    fam = np.asarray(families)
    iu = np.triu_indices(len(fam), 1)
    same = fam[iu[0]] == fam[iu[1]]
    d = D[iu]
    return d[same], d[~same]


def family_segments(families):
    seg, start = [], 0
    for k in range(1, len(families) + 1):
        if k == len(families) or families[k] != families[start]:
            seg.append((families[start], start, k))
            start = k
    return seg


def plot_heatmaps(mats, families, path, title):
    seg = family_segments(families)
    fig, axes = plt.subplots(1, len(mats), figsize=(2.6 * len(mats), 2.5))
    for ax, (measure, D) in zip(np.atleast_1d(axes), mats.items()):
        im = ax.imshow(D, cmap=pal.sequential_cmap(), interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=8)
        for _, s, _e in seg[1:]:
            ax.axvline(s - 0.5, color="white", lw=0.8)
            ax.axhline(s - 0.5, color="white", lw=0.8)
        ticks = [(s + e - 1) / 2 for _, s, e in seg]
        # Small families (e.g. TNF cell fate) put two labels on top of each other:
        # labels at least 11% of the axis apart, moved upwards from the last one.
        gap = 0.11 * len(families)
        for i in range(len(ticks) - 2, -1, -1):
            ticks[i] = min(ticks[i], ticks[i + 1] - gap)
        labels = [f.replace("_", " ") for f, _, _ in seg]
        ax.set_xticks(ticks, labels, rotation=90, fontsize=8)
        ax.set_yticks(ticks, labels, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(measure)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_within_between(mats, families, path, title):
    fig, axes = plt.subplots(1, len(mats), figsize=(2.5 * len(mats), 2.8))
    for ax, (measure, D) in zip(np.atleast_1d(axes), mats.items()):
        w, b = within_between(D, families)
        vp = ax.violinplot([w, b], showmedians=True)
        for body, c in zip(vp["bodies"], (pal.SUITE, pal.ACCENT)):
            body.set_facecolor(c)
            body.set_alpha(0.6)
        for part in ("cbars", "cmins", "cmaxes", "cmedians"):
            vp[part].set_color(pal.INK_SOFT)
        ax.boxplot([w, b], widths=0.12, showfliers=False, medianprops={"color": pal.INK})
        ax.set_xticks([1, 2], ["within\nfamily", "between\nfamilies"])
        ax.set_ylabel("distance")
        ax.set_title(f"{measure}\nratio of means = {w.mean() / b.mean():.3f}")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_matrices(dirpath, mats):
    for measure, D in mats.items():
        np.save(os.path.join(dirpath, f"distances_{measure}.npy"), D)


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("netrd", "networkx", "POT", "numpy", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# ---- control set
def control_graphs(ref_dir, copies, seed, processes):
    """Reference model of each family plus `copies` copies with node order permuted."""
    fams = sorted(d for d in os.listdir(ref_dir) if os.path.isfile(os.path.join(ref_dir, d, d + ".bnd")))
    refs = compute_graphs([(f"reference_{f}", f, os.path.join(ref_dir, f, f)) for f in fams], processes)
    rng = np.random.default_rng(seed)
    out = []
    for model, family, P, N, names in refs:
        out.append((model, family, P, N, names))
        for c in range(1, copies + 1):
            p = rng.permutation(len(names))
            out.append((f"{model}_perm{c}", family, P[np.ix_(p, p)], N[np.ix_(p, p)], [names[k] for k in p]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", required=True, help="released models, one folder per model with model.bnd/.cfg")
    ap.add_argument("--references", required=True, help="reference models, <family>/<family>.bnd/.cfg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", required=True, help="row blocks of the suite matrices (resume)")
    ap.add_argument("--processes", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True, help="permutations of the control set, subsampling")
    ap.add_argument("--copies", type=int, required=True, help="permuted copies per reference model")
    ap.add_argument("--max-per-family", type=int, default=-1, help="-1 = all models (seeded subsample otherwise)")
    ap.add_argument("--measures", nargs="+", default=list(MEASURES), choices=MEASURES)
    args = ap.parse_args()

    out, figs, ctrl = args.out, os.path.join(args.out, "figures"), os.path.join(args.out, "control")
    for d in (out, figs, ctrl):
        os.makedirs(d, exist_ok=True)
    t0 = time.time()

    models = list_models(args.suite, args.max_per_family, args.seed)
    print(f"{len(models)} models from {args.suite}", flush=True)
    graphs = compute_graphs(models, args.processes)
    write_graph_files(out, graphs)
    families = [g[1] for g in graphs]
    print(f"regulatory graphs: {time.time() - t0:.0f} s", flush=True)

    suite = {}
    for m in args.measures:
        suite[m] = pairwise(m, [(g[2], g[3]) for g in graphs], args.processes,
                            partial_dir=os.path.join(args.partial, m))
    save_matrices(out, suite)

    cg = control_graphs(args.references, args.copies, args.seed, args.processes)
    with open(os.path.join(ctrl, "models.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "model", "family"])
        w.writerows([k, g[0], g[1]] for k, g in enumerate(cg))
    cfam = [g[1] for g in cg]
    control = {m: pairwise(m, [(g[2], g[3]) for g in cg], args.processes, label="control ") for m in args.measures}
    save_matrices(ctrl, control)

    with open(os.path.join(out, "within_between.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "measure", "pairs_within", "pairs_between", "mean_within", "mean_between", "ratio_of_means"])
        for name, mats, fam in (("suite", suite, families), ("control", control, cfam)):
            for m, D in mats.items():
                a, b = within_between(D, fam)
                w.writerow([name, m, len(a), len(b), a.mean(), b.mean(), a.mean() / b.mean()])

    with open(os.path.join(ctrl, "control_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "measure", "max_reference_to_copy", "suite_mean_within_family",
                    "suite_median_within_family", "max_copy_over_mean_within"])
        sfam = np.asarray(families)
        for m in args.measures:
            for fam in sorted(set(cfam)):
                ref = cfam.index(fam)
                copies = [k for k, g in enumerate(cg) if g[1] == fam and k != ref]
                mx = float(control[m][ref, copies].max())
                idx = np.where(sfam == fam)[0]
                within = suite[m][np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
                mean = float(within.mean()) if len(within) else float("nan")
                med = float(np.median(within)) if len(within) else float("nan")
                w.writerow([fam, m, mx, mean, med, mx / mean if mean else float("nan")])

    plot_heatmaps(suite, families, os.path.join(figs, "suite_heatmaps.png"),
                  f"Pairwise structural distances, {len(families)} released models")
    plot_within_between(suite, families, os.path.join(figs, "suite_within_between.png"),
                        "Within-family vs between-family distances, released models")
    plot_heatmaps(control, cfam, os.path.join(figs, "control_heatmaps.png"),
                  f"Control set: reference models and {args.copies} node-permuted copies each")
    plot_within_between(control, cfam, os.path.join(figs, "control_within_between.png"),
                        "Control set: within-family vs between-family distances")

    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump({"libraries": lib_versions(), "seed": args.seed, "control_copies": args.copies,
                   "models": len(families), "max_per_family": args.max_per_family,
                   "measures": list(args.measures), "seconds": round(time.time() - t0)}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
