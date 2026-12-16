"""Descriptive characterization of the released benchmark suite (change resource-characterization).

Answers R1.2.a: network size, node degrees, changes of the logical rules, offline
simulation outputs, per family and per offline-screening group (recommended = passes at
least one metric, versus none). Descriptive statistics only, no tests, no randomness.

Inputs (read only):
  final_pool.csv            one row per released model: model_ID, family, model, interface,
                            initial_cells, recommended, ...
  benchmark suite           <family>_<model>_<model_ID>/model.bnd|.cfg + manifest
  interface models          <interface_dir>/<family>/models/<interface>.bnd|.cfg
  mutation_counts.jsonl     family, variant_id, n_mutations (mutation operations applied
                            along the lineage, all eight types, randomize_parameter included)
  per_simulation.csv.gz     offline metrics, one row per offline simulation

Quantities:
  structure    regulatory graph of regulatory_graph.py (Richard 2019), A = P | N:
               nodes, arcs (non-zero entries of A, a dual regulator counts once), dual
               pairs (P & N), self-loops; per node in-degree (row sum of A, regulators) and
               out-degree (column sum of A, targets).
  rules        per node against the parent interface model: unchanged, rewritten (text
               differs, same function), changed (different function), added, removed.
               See compare_rules.
  outputs      live cells at the final frame / cells at frame 0, mean over the replicates of
               each of the 215 offline-screening contexts.

Outputs in --out: models.csv, node_degrees.csv.gz, offline_outputs.csv.gz, summary.csv,
figures/, run_info.json.
"""
import argparse
import csv
import gzip
import io
import json
import os
import platform
import re
import sys
import time
from importlib import metadata
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.size"] = 9   # figures drawn near their printed width (change ipsen-mikhailov-size-normalization)
import physibench_palette as pal
import numpy as np
import pandas as pd

import boolean_model_mutation as bmm
import regulatory_graph as rg

FAMILY_ORDER = ["EGFTNF", "cell_cycle", "drosophila", "gastric_cancer", "macrophage",
                "prostate_cancer", "tnf_cell_fate"]
GROUPS = {True: "recommended", False: "no_metric"}
STAT_COLUMNS = ["n", "mean", "std", "min", "q25", "median", "q75", "max"]


class CharacterizationError(RuntimeError):
    pass


# ---------------------------------------------------------------- inputs and joins
def load_inputs(a):
    pool = pd.read_csv(a.final_pool)
    need = {"model_ID", "family", "model", "interface", "initial_cells", "recommended"}
    missing_cols = need - set(pool.columns)
    if missing_cols:
        raise CharacterizationError(f"{a.final_pool}: missing columns {sorted(missing_cols)}")
    pool = pool[sorted(need)].copy()
    pool["recommended"] = pool["recommended"].astype(str).str.lower().map({"true": True, "false": False})
    if pool["recommended"].isna().any():
        raise CharacterizationError("final_pool.csv: recommended is not True/False for some models")
    dup = pool["model_ID"][pool["model_ID"].duplicated()].tolist()
    if dup:
        raise CharacterizationError(f"final_pool.csv: duplicated model_ID {dup}")
    pool = pool.sort_values("model_ID").reset_index(drop=True)

    with open(a.manifest) as f:
        manifest = json.load(f)
    man = {int(e["model_ID"]): e for e in manifest}
    errors = []
    only_pool = sorted(set(pool["model_ID"]) - set(man))
    only_man = sorted(set(man) - set(pool["model_ID"]))
    if only_pool or only_man:
        errors.append(f"model IDs not in the manifest {only_pool}, not in final_pool {only_man}")

    counts = {}
    with open(a.mutation_counts) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                key = (r["family"], r["variant_id"])
                if key in counts:
                    errors.append(f"mutation_counts.jsonl: duplicated {key}")
                counts[key] = int(r["n_mutations"])

    variant_bnd, parent_bnd, n_mut = [], [], []
    no_files, no_parent, no_count, bad_manifest = [], [], [], []
    for r in pool.itertuples():
        e = man.get(r.model_ID)
        folder = f"{r.family}_{r.model}_{r.model_ID}"
        if e is not None and (e["reference_model"] != r.family or e["variant_ID"] != r.model
                              or os.path.dirname(e["bnd_file"]) != folder):
            bad_manifest.append(r.model_ID)
        vb = os.path.join(a.suite, folder, "model.bnd")
        pb = os.path.join(a.interface_dir, r.family, "models", f"{r.interface}.bnd")
        if not (os.path.isfile(vb) and os.path.isfile(vb[:-4] + ".cfg")):
            no_files.append(r.model_ID)
        if not (os.path.isfile(pb) and os.path.isfile(pb[:-4] + ".cfg")):
            no_parent.append(r.model_ID)
        c = counts.get((r.family, r.model))
        if c is None:
            no_count.append(r.model_ID)
        variant_bnd.append(vb)
        parent_bnd.append(pb)
        n_mut.append(c)
    for label, ids in (("suite files missing", no_files), ("parent interface model missing", no_parent),
                       ("no mutation count", no_count), ("manifest entry differs", bad_manifest)):
        if ids:
            errors.append(f"{label} for model IDs {ids}")
    extra = sorted(set(counts) - set(zip(pool["family"], pool["model"])))
    if extra:
        errors.append(f"mutation_counts.jsonl has models not in final_pool: {extra[:20]}")
    if errors:
        raise CharacterizationError("; ".join(errors))
    pool["variant_bnd"] = variant_bnd
    pool["parent_bnd"] = parent_bnd
    pool["n_mutations"] = n_mut
    return pool


# ---------------------------------------------------------------- structure
def structure(job):
    model_id, bnd = job
    P, N, names = rg.regulatory_graph(bnd, bnd[:-4] + ".cfg")
    A = (P | N).astype(np.int64)
    ind = A.sum(axis=1)
    outd = A.sum(axis=0)
    row = {
        "model_ID": model_id,
        "nodes": len(names),
        "arcs": int(A.sum()),
        "dual_pairs": int((P & N).sum()),
        "self_loops": int(np.trace(A)),
        "in_degree_mean": float(ind.mean()), "in_degree_median": float(np.median(ind)),
        "in_degree_max": int(ind.max()),
        "out_degree_mean": float(outd.mean()), "out_degree_median": float(np.median(outd)),
        "out_degree_max": int(outd.max()),
    }
    nodes = [(model_id, n, int(i), int(o)) for n, i, o in zip(names, ind, outd)]
    return row, nodes


# ---------------------------------------------------------------- rule changes
RULE_COMPARISON_NOTE = (
    "Per node, against the parent interface model. A rule is active when its value is non-zero. "
    "Steps: no rule in both = unchanged, in one only = changed; same text without whitespace = "
    "unchanged; different essential variables (regulators with an arc in the regulatory graph) = "
    "changed; same essential variables = all states of those variables compared, equal = rewritten, "
    "otherwise changed; more than KMAX essential variables = error. Exact, no textual fallback.")


def _load_model(bnd):
    m = bmm.BooleanModel()
    with open(bnd) as b, open(bnd[:-4] + ".cfg") as c:
        m.import_from_bnd(b, c)
    text, cur = {}, None
    with open(bnd) as f:
        for line in f:
            if line.startswith(("node", "Node")):
                cur = line.split()[1]
            s = re.sub(r"\s", "", line)
            if s.startswith("logic"):
                text[cur] = s.split("=", 1)[1]
    return m, text


def _essential(logic, where):
    cnt = {}
    rg._leaf_count(logic, cnt)
    regs = sorted(cnt)
    if len(regs) > rg.KMAX:
        arcs = rg._arcs_tree(logic, regs, cnt, where)
    else:
        arcs = rg._arcs_exhaustive(logic, regs)
    return frozenset(r for r, (pos, neg) in arcs.items() if pos or neg), set(regs)


def _active(logic, essential, variables):
    ess = sorted(essential)
    s = np.arange(2 ** len(ess), dtype=np.int64)
    bits = {r: ((s >> j) & 1).astype(float) for j, r in enumerate(ess)}
    for v in variables - essential:
        bits[v] = np.zeros(len(s))
    return np.broadcast_to(np.asarray(rg._veval(logic, bits)) != 0, s.shape)


def rule_status(a, ta, b, tb, where):
    """'unchanged', 'rewritten' or 'changed' for rule a (text ta) against rule b (text tb)."""
    if a is None or b is None:
        return "unchanged" if a is None and b is None else "changed"
    if ta == tb:
        return "unchanged"
    ea, va = _essential(a, where + " (variant)")
    eb, vb = _essential(b, where + " (parent)")
    if ea != eb:
        return "changed"
    if len(ea) > rg.KMAX:
        raise CharacterizationError(f"{where}: {len(ea)} essential variables, above {rg.KMAX}")
    return "rewritten" if np.array_equal(_active(a, ea, va), _active(b, eb, vb)) else "changed"


def compare_rules(variant_bnd, parent_bnd, model_id):
    vm, vt = _load_model(variant_bnd)
    pm, pt = _load_model(parent_bnd)
    out = {"rules_unchanged": 0, "rules_rewritten": 0, "rules_changed": 0,
           "nodes_added": sum(1 for n in vm.nodes if n not in pm.nodes),
           "nodes_removed": sum(1 for n in pm.nodes if n not in vm.nodes)}
    for n in vm.nodes:
        if n in pm.nodes:
            st = rule_status(vm.nodes[n].logic, vt.get(n), pm.nodes[n].logic, pt.get(n),
                             f"model {model_id} node {n}")
            out["rules_" + st] += 1
    return out


# ---------------------------------------------------------------- offline outputs
def offline_outputs(path, pool):
    df = pd.read_csv(path, usecols=["subject", "context", "replicate", "initial_cells", "live_cells"])
    known = set(pool["model_ID"])
    extra = sorted(set(df["subject"]) - known)
    missing = sorted(known - set(df["subject"]))
    if extra or missing:
        raise CharacterizationError(f"offline metrics: subjects not released {extra[:20]}, "
                                    f"released models without offline results {missing}")
    n0 = df.groupby("subject")["initial_cells"].agg(["min", "max"])
    ref = pool.set_index("model_ID")["initial_cells"]
    bad = sorted(int(s) for s in n0.index if not (n0.loc[s, "min"] == n0.loc[s, "max"] == ref[s]))
    if bad:
        raise CharacterizationError(f"initial_cells differ between offline metrics and final_pool for {bad}")
    df["ratio"] = df["live_cells"] / df["initial_cells"]
    ctx = (df.groupby(["subject", "context"], sort=True)
             .agg(replicates=("ratio", "size"), live_ratio=("ratio", "mean")).reset_index()
             .rename(columns={"subject": "model_ID"}))
    g = ctx.groupby("model_ID")["live_ratio"]
    per_model = pd.DataFrame({
        "contexts": g.size(),
        "live_ratio_mean": g.mean(),
        "live_ratio_std": g.std(ddof=0),
        "live_ratio_q25": g.quantile(0.25),
        "live_ratio_median": g.median(),
        "live_ratio_q75": g.quantile(0.75),
        "extinct_fraction": ctx.assign(z=ctx["live_ratio"] == 0).groupby("model_ID")["z"].mean(),
    }).reset_index()
    return ctx, per_model


# ---------------------------------------------------------------- summaries
def describe(x):
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [0.25, 0.5, 0.75])
    return [len(x), x.mean(), x.std(ddof=0), x.min(), q[0], q[1], q[2], x.max()]


def summaries(models, quantities):
    rows = []
    fams = [f for f in FAMILY_ORDER if f in set(models["family"])] + \
           sorted(set(models["family"]) - set(FAMILY_ORDER))
    levels = [("suite", None, None)]
    levels += [("family", f, None) for f in fams]
    levels += [("group", None, g) for g in GROUPS.values()]
    levels += [("family_group", f, g) for f in fams for g in GROUPS.values()]
    for q in quantities:
        for level, fam, grp in levels:
            sel = models
            if fam is not None:
                sel = sel[sel["family"] == fam]
            if grp is not None:
                sel = sel[sel["group"] == grp]
            if len(sel) == 0:
                continue
            rows.append([q, level, fam or "", grp or ""] + describe(sel[q]))
    return pd.DataFrame(rows, columns=["quantity", "level", "family", "group"] + STAT_COLUMNS)


# ---------------------------------------------------------------- output helpers
def write_csv(df, path):
    tmp = path + ".tmp"
    if path.endswith(".gz"):
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
            gz.write(df.to_csv(index=False, lineterminator="\n", float_format="%.6g").encode())
    else:
        df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.6g")
    os.replace(tmp, path)


def lib_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "matplotlib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# ---------------------------------------------------------------- figures
FAMILY_LABEL = {"EGFTNF": "EGF/TNF", "cell_cycle": "Cell cycle", "drosophila": "Drosophila",
                "gastric_cancer": "Gastric cancer", "macrophage": "Macrophage",
                "prostate_cancer": "Prostate cancer", "tnf_cell_fate": "TNF cell fate"}
GROUP_COLOR = {"recommended": pal.RECOMMENDED, "no_metric": pal.NOT_RECOMMENDED}
GROUP_LABEL = {"recommended": "Recommended", "no_metric": "No metric passed"}


def _fams(models):
    return [f for f in FAMILY_ORDER if f in set(models["family"])]


def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(path, dpi=200, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def _box_by_family(ax, models, col, ylabel, log=False):
    fams = _fams(models)
    data = [models.loc[models["family"] == f, col].to_numpy(float) for f in fams]
    bp = ax.boxplot(data, widths=0.6, showfliers=True, flierprops={"markersize": 2},
                    patch_artist=True, medianprops={"color": pal.INK})
    for b, f in zip(bp["boxes"], fams):
        b.set_facecolor(pal.family_color(f))
        b.set_alpha(0.75)
    ax.set_xticks(range(1, len(fams) + 1), [FAMILY_LABEL.get(f, f) for f in fams], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0)   # counts: no negative part of the symlog axis
    ax.grid(axis="y", alpha=0.3)


def figure_size(models, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
    _box_by_family(axes[0], models, "nodes", "Nodes per model")
    _box_by_family(axes[1], models, "arcs", "Arcs per model")
    fig.tight_layout()
    _save(fig, out_dir, "fig1_network_size")


def figure_degrees(nodes, models, out_dir):
    fams = _fams(models)
    fig, axes = plt.subplots(2, len(fams), figsize=(1.15 * len(fams), 3.4), sharey="row")
    fam_of = models.set_index("model_ID")["family"]
    nodes = nodes.assign(family=nodes["model_ID"].map(fam_of))
    for j, f in enumerate(fams):
        sub = nodes[nodes["family"] == f]
        for i, (col, lab) in enumerate((("in_degree", "In-degree"), ("out_degree", "Out-degree"))):
            ax = axes[i, j]
            v = sub[col].to_numpy(int)
            ax.hist(v, bins=np.arange(v.max() + 2) - 0.5, color=pal.family_color(f))
            ax.set_yscale("log")
            ax.set_xlabel(lab)
            if i == 0:
                ax.set_title(FAMILY_LABEL.get(f, f), fontsize=8)
            if j == 0:
                ax.set_ylabel("Nodes")
    fig.tight_layout()
    _save(fig, out_dir, "fig2_node_degrees")


def figure_rules(models, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
    _box_by_family(axes[0], models, "n_mutations", "Mutation operations per model", log=True)
    _box_by_family(axes[1], models, "rules_changed", "Rules with a different function", log=True)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_rule_changes")


def figure_outputs(ctx, models, out_dir):
    fams = _fams(models)
    fam_of = models.set_index("model_ID")["family"]
    c = ctx.assign(family=ctx["model_ID"].map(fam_of))
    fig, ax = plt.subplots(figsize=(6, 3))
    data = [c.loc[c["family"] == f, "live_ratio"].to_numpy(float) for f in fams]
    vp = ax.violinplot(data, showmedians=True)
    for body, f in zip(vp["bodies"], fams):
        body.set_facecolor(pal.family_color(f))
        body.set_alpha(0.75)
    for part in ("cbars", "cmins", "cmaxes", "cmedians"):
        vp[part].set_color(pal.INK_SOFT)
    ax.set_xticks(range(1, len(fams) + 1), [FAMILY_LABEL.get(f, f) for f in fams], rotation=35, ha="right")
    ax.set_ylabel("Live cells at the end / initial cells\n(mean over replicates, per context)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_offline_outputs")


def figure_groups(models, out_dir):
    fams = _fams(models)
    cols = [("nodes", "Nodes"), ("arcs", "Arcs"), ("rules_changed", "Rules with a different function"),
            ("n_mutations", "Mutation operations"), ("live_ratio_mean", "Mean live / initial cells"),
            ("live_ratio_std", "SD of live / initial cells")]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.8))
    for ax, (col, lab) in zip(axes.ravel(), cols):
        pos = np.arange(len(fams))
        for k, g in enumerate(GROUPS.values()):
            data = [models.loc[(models["family"] == f) & (models["group"] == g), col].to_numpy(float)
                    for f in fams]
            keep = [i for i, d in enumerate(data) if len(d)]
            bp = ax.boxplot([data[i] for i in keep], positions=pos[keep] + (k - 0.5) * 0.36, widths=0.32,
                            patch_artist=True, showfliers=False, medianprops={"color": pal.INK})
            for b in bp["boxes"]:
                b.set_facecolor(GROUP_COLOR[g])
        ax.set_xticks(pos, [FAMILY_LABEL.get(f, f) for f in fams], rotation=35, ha="right", fontsize=8)
        ax.set_title(lab, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in GROUPS.values()]
    fig.legend(handles, [GROUP_LABEL[g] for g in GROUPS.values()], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir, "fig5_recommended_vs_none")


# ---------------------------------------------------------------- main
def _model_job(job):
    model_id, vb, pb = job
    row, nodes = structure((model_id, vb))
    row.update(compare_rules(vb, pb, model_id))
    return row, nodes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--final-pool", required=True)
    p.add_argument("--suite", required=True, help="benchmark suite directory")
    p.add_argument("--manifest", required=True)
    p.add_argument("--interface-dir", required=True)
    p.add_argument("--mutation-counts", required=True)
    p.add_argument("--offline-metrics", required=True, help="per_simulation.csv.gz")
    p.add_argument("--out", required=True)
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args(argv)

    t0 = time.time()
    fig_dir = os.path.join(a.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    pool = load_inputs(a)
    print(f"models: {len(pool)}", flush=True)

    jobs = list(zip(pool["model_ID"].astype(int), pool["variant_bnd"], pool["parent_bnd"]))
    rows, node_rows = [], []
    with Pool(a.processes) as workers:
        for k, (row, nodes) in enumerate(workers.imap(_model_job, jobs, chunksize=4), 1):
            rows.append(row)
            node_rows.extend(nodes)
            if k % 200 == 0 or k == len(jobs):
                print(f"  models done {k}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    t_models = time.time() - t0
    struct = pd.DataFrame(rows).sort_values("model_ID")
    nodes = pd.DataFrame(node_rows, columns=["model_ID", "node", "in_degree", "out_degree"])
    nodes = nodes.sort_values(["model_ID", "node"], kind="mergesort").reset_index(drop=True)

    ctx, out_model = offline_outputs(a.offline_metrics, pool)
    models = (pool[["model_ID", "family", "model", "interface", "recommended", "n_mutations", "initial_cells"]]
              .merge(struct, on="model_ID", how="left", validate="1:1")
              .merge(out_model, on="model_ID", how="left", validate="1:1"))
    models["group"] = models["recommended"].map(GROUPS)
    if models.isna().any(axis=None):
        bad = models.loc[models.isna().any(axis=1), "model_ID"].tolist()
        raise CharacterizationError(f"incomplete rows for model IDs {bad}")

    quantities = ["nodes", "arcs", "dual_pairs", "self_loops", "in_degree_mean", "in_degree_max",
                  "out_degree_mean", "out_degree_max", "n_mutations", "rules_unchanged",
                  "rules_rewritten", "rules_changed", "nodes_added", "nodes_removed",
                  "live_ratio_mean", "live_ratio_std", "live_ratio_median", "extinct_fraction"]
    summary = summaries(models, quantities)

    write_csv(models, os.path.join(a.out, "models.csv"))
    write_csv(nodes, os.path.join(a.out, "node_degrees.csv.gz"))
    write_csv(ctx, os.path.join(a.out, "offline_outputs.csv.gz"))
    write_csv(summary, os.path.join(a.out, "summary.csv"))

    figure_size(models, fig_dir)
    figure_degrees(nodes, models, fig_dir)
    figure_rules(models, fig_dir)
    figure_outputs(ctx, models, fig_dir)
    figure_groups(models, fig_dir)

    info = {
        "inputs": {k: os.path.abspath(getattr(a, k)) for k in
                   ("final_pool", "suite", "manifest", "interface_dir", "mutation_counts", "offline_metrics")},
        "models": int(len(models)),
        "groups": {g: int((models["group"] == g).sum()) for g in GROUPS.values()},
        "families": {f: int((models["family"] == f).sum()) for f in _fams(models)},
        "nodes_total": int(len(nodes)),
        "offline_contexts_per_model": sorted(set(int(x) for x in models["contexts"])),
        "rule_comparison": RULE_COMPARISON_NOTE,
        "processes": a.processes,
        "seconds_models": round(t_models, 1),
        "seconds_total": round(time.time() - t0, 1),
        "versions": lib_versions(),
    }
    tmp = os.path.join(a.out, "run_info.json.tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, os.path.join(a.out, "run_info.json"))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except CharacterizationError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
