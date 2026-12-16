#!/usr/bin/env python
"""Ground-truth summary of the numbers used in the paper and in the rebuttal.

Every value is computed at run time from files already produced by the workflow
(nothing is simulated or recomputed from raw simulations, and nothing is typed in).
Outputs, in --out:
  paper_numbers.md    one table per group, in paper order
  paper_numbers.json  {id: {"quantity", "value", "paper_value", "source"}}

Run from R/src/tasks (paths below are relative to --root, default ../..):
  python workflow/scripts/paper_numbers.py --out ../../output/paper_numbers
"""
import argparse
import collections
import datetime
import glob
import gzip
import json
import math
import os
import re
import sys
import traceback

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

GROUPS = [
    ("G1", "1. Suite construction"),
    ("G2", "2. Offline screening (Table 4 and text)"),
    ("G3", "3. Dataset (Tables 5 and 7)"),
    ("G4", "4. Resource characterization (Table 12 and text)"),
    ("G5", "5. Structural diversity (Table 13, control, toy networks)"),
    ("G6", "6. Behavioral levels (Tables 14-16)"),
    ("G7", "7. Variance decomposition (Table 17)"),
    ("G8", "8. Reproducibility tests"),
    ("G9", "9. Supplementary (S2 counts, S6 seeds)"),
]
FAMILIES = ["EGFTNF", "cell_cycle", "drosophila", "gastric_cancer", "macrophage",
            "prostate_cancer", "tnf_cell_fate"]
MEASURES = ["IpsenMikhailov", "PortraitDivergence", "NetworkGW"]
METRICS = ["population", "position", "fragmentation", "shape"]

ROWS = []          # (group, id, quantity, value, paper_value, rounding, source)
NOT_COMPUTABLE = []  # (group, item, reason)
IDS = set()


# ----------------------------------------------------------------------------- helpers
def py(x):
    """numpy/pandas scalar -> plain python (NaN -> None)."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def sig(x, n=3):
    if x is None or x == 0:
        return x
    return float(f"{x:.{n}g}")


def rounded(v, kind):
    """Return (paper_value, rule text)."""
    if v is None or isinstance(v, (str, bool)):
        return v, "as is"
    if kind == "auto":
        kind = "int" if isinstance(v, int) else "sig3"
    if kind == "int":
        return int(round(v)), "integer"
    if kind == "sig3":
        return sig(v, 3), "3 significant digits"
    if kind == "sig2":
        return sig(v, 2), "2 significant digits"
    if kind == "pct0":
        return int(round(v)), "percent, 0 decimals"
    if kind == "pct1":
        return round(v, 1), "percent, 1 decimal"
    if kind == "dec2":
        return round(v, 2), "2 decimals"
    if kind == "raw":
        return v, "as is"
    raise ValueError(kind)


def add(group, id_, quantity, value, source, kind="auto"):
    value = py(value)
    if id_ in IDS:
        raise KeyError(f"duplicate id {id_}")
    IDS.add(id_)
    paper, rule = rounded(value, kind)
    ROWS.append((group, id_, quantity, value, paper, rule, source))


def nc(group, item, reason):
    NOT_COMPUTABLE.append((group, item, reason))


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")


def read_csv(root, rel, **kw):
    return pd.read_csv(os.path.join(root, rel), **kw)


def read_json(root, rel):
    with open(os.path.join(root, rel)) as f:
        return json.load(f)


def read_text(root, rel):
    with open(os.path.join(root, rel), errors="replace") as f:
        return f.read()


def pct(a, b):
    return 100.0 * a / b if b else None


# ----------------------------------------------------------------------------- G1
def group1(root, cfg):
    g = "G1"
    fp = read_csv(root, "output/filtering/final_pool.csv", usecols=["model_ID", "family", "interface"])
    src = "output/filtering/final_pool.csv : family, interface"
    add(g, "G1.models_total", "Models in the suite", len(fp), src + " ; rows")
    for fam in FAMILIES:
        add(g, f"G1.models.{fam}", f"Models in family {fam}", int((fp.family == fam).sum()), src + f" ; family == {fam}")
        add(g, f"G1.interfaces.{fam}", f"Interfaces (parents) of family {fam}",
            int(fp[fp.family == fam].interface.nunique()), src + f" ; nunique(interface), family == {fam}")
    add(g, "G1.interfaces_total", "Interfaces in the suite", int(fp.interface.nunique()), src + " ; nunique(interface)")
    per_if = fp.groupby("interface").size()
    add(g, "G1.models_per_interface_min", "Models per interface, minimum", int(per_if.min()), src + " ; size per interface")
    add(g, "G1.models_per_interface_max", "Models per interface, maximum", int(per_if.max()), src + " ; size per interface")

    # manifest cross-check
    man = read_json(root, "data/boolean_models/benchmark_suite/variant_models_manifest.json")
    add(g, "G1.manifest_models_total", "Models in the suite manifest", len(man),
        "data/boolean_models/benchmark_suite/variant_models_manifest.json ; length")
    cnt = collections.Counter(m["reference_model"] for m in man)
    for fam in FAMILIES:
        add(g, f"G1.manifest_models.{fam}", f"Manifest entries of family {fam}", cnt.get(fam, 0),
            "variant_models_manifest.json : reference_model == " + fam)

    # interface assignment
    ia = [json.loads(l) for l in open(os.path.join(root, "output/interface/interface_assignment.jsonl")) if l.strip()]
    src_ia = "output/interface/interface_assignment.jsonl"
    add(g, "G1.ia_interfaces", "Interfaces in interface_assignment.jsonl", len(ia), src_ia + " ; lines")
    by_fam = collections.defaultdict(list)
    for r in ia:
        by_fam[r["family"]].append(r)
    for fam in FAMILIES:
        rs = by_fam.get(fam, [])
        nv = sorted({r["n_valid_family"] for r in rs})
        add(g, f"G1.admissible.{fam}", f"Admissible (valid) interfaces of family {fam}",
            max(nv) if nv else None,
            src_ia + f" : n_valid_family, family == {fam} (distinct values: {nv})")
        pb = collections.Counter(r["parent_by"] for r in rs)
        add(g, f"G1.maxmin.{fam}", f"Interfaces of {fam} chosen by batch max-min", pb.get("phase1_batch_maxmin", 0),
            src_ia + f" : parent_by == phase1_batch_maxmin, family == {fam}")
        add(g, f"G1.takeall.{fam}", f"Interfaces of {fam} taken whole", pb.get("take_all", 0),
            src_ia + f" : parent_by == take_all, family == {fam}")
    add(g, "G1.admissible_total", "Admissible interfaces, all families",
        sum(max({r['n_valid_family'] for r in by_fam[f]}) for f in FAMILIES if by_fam.get(f)),
        src_ia + " : sum over families of n_valid_family")
    pbt = collections.Counter(r["parent_by"] for r in ia)
    add(g, "G1.maxmin_total", "Interfaces chosen by max-min", pbt.get("phase1_batch_maxmin", 0), src_ia + " : parent_by")
    add(g, "G1.takeall_total", "Interfaces taken whole", pbt.get("take_all", 0), src_ia + " : parent_by")
    reused = [(r["interface"], role) for r in ia for role, v in r["roles"].items() if v.get("reused")]
    add(g, "G1.reused_roles_total", "Reused roles (role whose source node is shared with another role), total",
        len(reused), src_ia + " : roles[*].reused == true")
    add(g, "G1.reused_interfaces", "Interfaces with at least one reused role",
        len({i for i, _ in reused}), src_ia + " : roles[*].reused == true")
    for role, c in sorted(collections.Counter(r for _, r in reused).items()):
        add(g, f"G1.reused_role.{role}", f"Interfaces where role {role} is reused", c, src_ia + f" : roles.{role}.reused")
    for fam in FAMILIES:
        add(g, f"G1.reused_roles.{fam}", f"Reused roles in family {fam}",
            sum(1 for i, _ in reused if i.startswith(fam + "__")), src_ia + f" : roles[*].reused, family == {fam}")

    # input_cut
    ic = read_csv(root, "output/interface_effect/input_cut.csv")
    s_ic = "output/interface_effect/input_cut.csv : "
    add(g, "G1.cut_interfaces", "Interfaces in input_cut.csv", len(ic), s_ic + "rows")
    for col in ["arcs_removed", "arcs_added", "removed_outside_input", "added_outside_input"]:
        x = ic[col]
        add(g, f"G1.cut.{col}.none", f"Interfaces with {col} == 0", int((x == 0).sum()), s_ic + f"{col} == 0")
        add(g, f"G1.cut.{col}.none_pct", f"Share of interfaces with {col} == 0 (percent)", pct((x == 0).sum(), len(x)),
            s_ic + f"{col} == 0", "pct0")
        add(g, f"G1.cut.{col}.min", f"{col}, minimum", x.min(), s_ic + col)
        add(g, f"G1.cut.{col}.max", f"{col}, maximum", x.max(), s_ic + col)
        add(g, f"G1.cut.{col}.median", f"{col}, median", x.median(), s_ic + col)
        add(g, f"G1.cut.{col}.mean", f"{col}, mean", x.mean(), s_ic + col)
    add(g, "G1.cut.arcs_source_median", "Arcs of the source model, median over interfaces", ic.arcs_source.median(), s_ic + "arcs_source")
    add(g, "G1.cut.arcs_interface_median", "Arcs of the interface model, median over interfaces", ic.arcs_interface.median(), s_ic + "arcs_interface")
    reused_cols = [c for c in ic.columns if c.endswith("_reused")]
    add(g, "G1.cut.reused_cells", "True cells in the *_reused columns", int(ic[reused_cols].astype(bool).sum().sum()),
        s_ic + ", ".join(reused_cols))

    # interface distances
    idist = read_csv(root, "output/interface_effect/interface_distances.csv")
    s_id = "output/interface_effect/interface_distances.csv : "
    for _, r in idist.iterrows():
        for col in idist.columns:
            if col in ("family", "source"):
                continue
            add(g, f"G1.idist.{r.family}.{col}", f"Interface distances {r.family}: {col}", r[col], s_id + f"{col}, family == {r.family}")
    kmin = idist.dropna(subset=["kept_min"])
    i = kmin.kept_min.idxmin()
    add(g, "G1.idist.smallest_retained", "Smallest retained interface distance, all families", kmin.loc[i, "kept_min"],
        s_id + "min of kept_min over families")
    add(g, "G1.idist.smallest_retained_family", "Family of the smallest retained distance", kmin.loc[i, "family"],
        s_id + "family at min kept_min")
    sub = idist.dropna(subset=["kept_median"])
    add(g, "G1.idist.kept_median_of_medians", "Median over families of kept_median", sub.kept_median.median(), s_id + "median of kept_median")
    add(g, "G1.idist.kept_median_min", "Smallest kept_median over families", sub.kept_median.min(), s_id + "min of kept_median")
    add(g, "G1.idist.kept_median_max", "Largest kept_median over families", sub.kept_median.max(), s_id + "max of kept_median")
    cb = read_json(root, "output/interface/cross_branch_report.json")
    s_cb = "output/interface/cross_branch_report.json : "
    add(g, "G1.cross.n_models", "Cross-family report: interfaces", cb["n_models"], s_cb + "n_models")
    add(g, "G1.cross.n_pairs", "Cross-family report: pairs", cb["n_pairs"], s_cb + "n_pairs")
    add(g, "G1.cross.min_D", "Cross-family report: smallest distance", cb["min_D"], s_cb + "min_D")
    for p, v in cb["D_percentiles"].items():
        add(g, f"G1.cross.D_p{p}", f"Cross-family report: percentile {p} of D", v, s_cb + f"D_percentiles.{p}")
    cp = cb.get("closest_pairs", [])
    add(g, "G1.cross.closest_pairs_listed", "Cross-family report: closest pairs listed", len(cp), s_cb + "closest_pairs length")
    add(g, "G1.cross.closest_pairs_same_branch", "Closest pairs listed that are in the same family",
        sum(1 for p in cp if p.get("same_branch")), s_cb + "closest_pairs[*].same_branch")

    # parents.json
    par = read_json(root, "output/interface/parents.json")
    s_pa = "output/interface/parents.json : "
    add(g, "G1.parents.N", "Interface phase N (parents.json)", par["params"]["N"], s_pa + "params.N")
    add(g, "G1.parents.B", "Interface phase B (parents.json)", par["params"]["B"], s_pa + "params.B")
    add(g, "G1.parents.M", "Interface phase M (parents.json)", par["params"]["M"], s_pa + "params.M")
    add(g, "G1.parents.stop_f", "Stop fraction f (parents.json)", par["stop_f"], s_pa + "stop_f")
    add(g, "G1.parents.n", "Parents listed", len(par["parents"]), s_pa + "parents length")
    for fam, d in par["families"].items():
        add(g, f"G1.parents.state.{fam}", f"Interface phase state of {fam}", d["state"], s_pa + f"families.{fam}.state")
        add(g, f"G1.parents.kept.{fam}", f"Interfaces kept for {fam}", d["kept"], s_pa + f"families.{fam}.kept")
        if d.get("n_effective_used") is not None:
            add(g, f"G1.parents.n_effective.{fam}", f"Effective interface candidates used for {fam}", d["n_effective_used"],
                s_pa + f"families.{fam}.n_effective_used")
        if d.get("r") is not None:
            add(g, f"G1.parents.r.{fam}", f"Radius r at the stop for {fam}", d["r"], s_pa + f"families.{fam}.r")
    # per-family stop of the interface phase
    for fam in FAMILIES:
        p = os.path.join(root, "output/interface", fam, "stopped.json")
        if os.path.exists(p):
            d = json.load(open(p))
            add(g, f"G1.iface_stop.{fam}.n_effective", f"Interface phase {fam}: effective candidates at the stop",
                d.get("n_effective"), f"output/interface/{fam}/stopped.json : n_effective")
            add(g, f"G1.iface_stop.{fam}.reason", f"Interface phase {fam}: stop reason", d.get("reason"),
                f"output/interface/{fam}/stopped.json : reason")
            if "n_drawn_used" in d:
                add(g, f"G1.iface_stop.{fam}.n_drawn_used", f"Interface phase {fam}: candidates drawn and used", d["n_drawn_used"],
                    f"output/interface/{fam}/stopped.json : n_drawn_used")

    # mutation phase: stop size per interface
    stops = []
    for r in ia:
        p = os.path.join(root, "output/mutation", r["interface"], "stopped.json")
        if os.path.exists(p):
            d = json.load(open(p))
            stops.append((r["family"], r["interface"], d.get("n_effective"), d.get("reason")))
    s_st = "output/mutation/<interface>/stopped.json : n_effective, reason"
    add(g, "G1.mut_stop.n_interfaces", "Interfaces with a mutation stop record", len(stops), s_st)
    for size, c in sorted(collections.Counter(s[2] for s in stops).items()):
        add(g, f"G1.mut_stop.size_{size}", f"Interfaces stopping at {size} effective mutants", c, s_st + f" ; n_effective == {size}")
    for reason, c in sorted(collections.Counter(s[3] for s in stops).items()):
        add(g, f"G1.mut_stop.reason_{reason}", f"Interfaces with stop reason '{reason}'", c, s_st + f" ; reason == {reason}")
    for fam in FAMILIES:
        for size, c in sorted(collections.Counter(s[2] for s in stops if s[0] == fam).items()):
            add(g, f"G1.mut_stop.{fam}.size_{size}", f"Interfaces of {fam} stopping at {size} effective mutants", c,
                s_st + f" ; family == {fam}, n_effective == {size}")
    camp = read_json(root, "output/mutation/campaign.json")
    s_ca = "output/mutation/campaign.json : "
    add(g, "G1.mut_campaign.stopped_f", "Interfaces that stopped by the f rule", camp["finished"]["stopped_f"], s_ca + "finished.stopped_f")
    add(g, "G1.mut_campaign.stopped_cap", "Interfaces that stopped at the cap", camp["finished"]["stopped_cap"], s_ca + "finished.stopped_cap")
    add(g, "G1.mut_campaign.started", "Campaign start", camp["started"], s_ca + "started")
    add(g, "G1.mut_campaign.finished", "Campaign end", camp["finished"]["time"], s_ca + "finished.time")
    add(g, "G1.mut_campaign.n_starts", "Number of (re)starts of the campaign", len(camp["starts"]), s_ca + "starts length")
    last = camp["starts"][-1]
    for k in ["N", "B", "M"]:
        add(g, f"G1.mut_campaign.phase_{k}", f"Mutation phase {k} (last start)", last["phase"][k], s_ca + f"starts[-1].phase.{k}")
    add(g, "G1.mut_campaign.stop_f", "Mutation phase stop f (last start)", last["stop_f"], s_ca + "starts[-1].stop_f")
    for k, v in last["rule"].items():
        add(g, f"G1.mut_campaign.rule_{k}", f"Hoad rule {k} (last start)", v, s_ca + f"starts[-1].rule.{k}")
    add(g, "G1.mut_campaign.zero_fraction", "Zero-filter fraction (last start)", last["zero_fraction"], s_ca + "starts[-1].zero_fraction")
    st_path = os.path.join(root, "output/mutation/STATUS.md")
    if os.path.exists(st_path):
        m = re.search(r"Simulazioni fatte: (\d+)", open(st_path).read())
        if m:
            add(g, "G1.mut_campaign.simulations", "Simulations done by the mutation phase", int(m.group(1)),
                "output/mutation/STATUS.md : 'Simulazioni fatte'")

    # config
    c = cfg
    s_c = "src/tasks/config/config.yaml : "
    for blk in ("INTERFACE", "MUTATION"):
        for k in ("N", "B", "M"):
            add(g, f"G1.cfg.{blk}.{k}", f"{blk} phase {k}", c[blk][k], s_c + f"{blk}.{k}")
    for k in ["SELECTION_STOP_F", "SELECTION_HOAD_E", "SELECTION_HOAD_Z", "SELECTION_FIRST_CHECK", "SELECTION_BLOCK",
              "SELECTION_LOOKAHEAD", "SELECTION_MAX_REPLICATES", "SELECTION_ZERO_FRACTION", "OFFLINE_EXTRACTION_MAX_LIVE_CELLS",
              "MAX_MUTATIONS", "MIN_MUTATIONS", "MAX_CREATED_NODES", "NUM_GENERICS_BY_FAMILY", "CANON_MAX_VARS",
              "SELECTION_RANDOM_BASELINE_DRAWS", "sampling_number_of_contexts", "REPLICATES", "extraction_number_of_contexts",
              "extraction_grid_size"]:
        if k in c:
            add(g, f"G1.cfg.{k}", f"Config {k}", c[k], s_c + k)
    if "MUTATION_P" in c:
        add(g, "G1.cfg.MUTATION_P", "Config MUTATION_P (operator probabilities)", json.dumps(c["MUTATION_P"]), s_c + "MUTATION_P")


# ----------------------------------------------------------------------------- G2
def group2(root, cfg):
    g = "G2"
    fp = read_csv(root, "output/filtering/final_pool.csv")
    s = "output/filtering/final_pool.csv : "
    pc = {m: m + "_pass" for m in METRICS}
    for col in list(pc.values()) + ["recommended", "passes_all_metrics", "position_evaluable", "shape_evaluable"]:
        fp[col] = fp[col].astype(str).str.lower().eq("true")
    n = len(fp)
    add(g, "G2.models_total", "Models screened", n, s + "rows")
    for m in METRICS:
        add(g, f"G2.pass.{m}.total", f"Models passing {m}", int(fp[pc[m]].sum()), s + pc[m])
        for fam in FAMILIES:
            add(g, f"G2.pass.{m}.{fam}", f"Models of {fam} passing {m}", int(fp[(fp.family == fam)][pc[m]].sum()),
                s + f"{pc[m]}, family == {fam}")
    orr = fp[list(pc.values())].any(axis=1)
    andd = fp[list(pc.values())].all(axis=1)
    add(g, "G2.recommended.total", "Recommended models (OR of the four metrics)", int(fp.recommended.sum()), s + "recommended")
    add(g, "G2.recommended.check_or", "Recommended recomputed as OR of the four pass columns", int(orr.sum()), s + "any(*_pass)")
    add(g, "G2.recommended.consistent", "recommended column equals the OR of the four", bool((orr == fp.recommended).all()), s + "recommended vs any(*_pass)")
    add(g, "G2.all_four.total", "Models passing all four metrics (AND)", int(fp.passes_all_metrics.sum()), s + "passes_all_metrics")
    add(g, "G2.all_four.check_and", "AND recomputed from the four pass columns", int(andd.sum()), s + "all(*_pass)")
    add(g, "G2.recommended.pct_total", "Share recommended, all families (percent)", pct(fp.recommended.sum(), n), s + "recommended", "pct0")
    for fam in FAMILIES:
        d = fp[fp.family == fam]
        add(g, f"G2.recommended.{fam}", f"Recommended models of {fam}", int(d.recommended.sum()), s + f"recommended, family == {fam}")
        add(g, f"G2.recommended_pct.{fam}", f"Share recommended in {fam} (percent)", pct(d.recommended.sum(), len(d)),
            s + f"recommended, family == {fam}", "pct0")
        add(g, f"G2.all_four.{fam}", f"Models of {fam} passing all four", int(d.passes_all_metrics.sum()),
            s + f"passes_all_metrics, family == {fam}")
    # only-through-this
    npass = fp[list(pc.values())].sum(axis=1)
    for m in METRICS:
        only = fp[pc[m]] & (npass == 1)
        add(g, f"G2.only_through.{m}", f"Recommended only through {m}", int(only.sum()), s + f"{pc[m]} and exactly one metric passed")
    # evaluable
    for m, col in (("position", "position_evaluable"), ("shape", "shape_evaluable")):
        add(g, f"G2.evaluable.{m}.total", f"Models with evaluable {m}", int(fp[col].sum()), s + col)
        add(g, f"G2.not_evaluable.{m}.total", f"Models with {m} not evaluable", int((~fp[col]).sum()), s + f"not {col}")
        for fam in FAMILIES:
            d = fp[fp.family == fam]
            add(g, f"G2.evaluable.{m}.{fam}", f"Models of {fam} with evaluable {m}", int(d[col].sum()), s + f"{col}, family == {fam}")
    ne_p, ne_s = ~fp.position_evaluable, ~fp.shape_evaluable
    add(g, "G2.not_evaluable.both", "Models with both position and shape not evaluable", int((ne_p & ne_s).sum()), s + "not position_evaluable and not shape_evaluable")
    add(g, "G2.not_evaluable.position_only", "Models with only position not evaluable", int((ne_p & ~ne_s).sum()), s + "set difference")
    add(g, "G2.not_evaluable.shape_only", "Models with only shape not evaluable", int((~ne_p & ne_s).sum()), s + "set difference")
    add(g, "G2.not_evaluable.union", "Models with position or shape not evaluable", int((ne_p | ne_s).sum()), s + "union")
    add(g, "G2.not_evaluable.shape_subset_of_position", "All shape-not-evaluable models are also position-not-evaluable",
        bool((ne_s & ~ne_p).sum() == 0), s + "subset test")
    # distribution of number of metrics
    for k in range(5):
        add(g, f"G2.nmetrics.{k}.total", f"Models passing exactly {k} metrics", int((npass == k).sum()), s + "sum of the four *_pass")
        add(g, f"G2.nmetrics.{k}.pct", f"Share of models passing exactly {k} metrics (percent)", pct((npass == k).sum(), n), s + "sum of the four *_pass", "pct1")
        for fam in FAMILIES:
            add(g, f"G2.nmetrics.{k}.{fam}", f"Models of {fam} passing exactly {k} metrics", int(((npass == k) & (fp.family == fam)).sum()),
                s + f"sum of the four *_pass, family == {fam}")
    # extinct (from resource characterization)
    mo = read_csv(root, "output/resource_characterization/models.csv", usecols=["model_ID", "family", "extinct_fraction", "contexts"])
    s2 = "output/resource_characterization/models.csv : extinct_fraction"
    add(g, "G2.extinct_half.total", "Models extinct in more than half of the contexts", int((mo.extinct_fraction > 0.5).sum()), s2 + " > 0.5")
    add(g, "G2.extinct_all.total", "Models extinct in all contexts", int((mo.extinct_fraction >= 1.0).sum()), s2 + " == 1")
    add(g, "G2.extinct_any.total", "Models extinct in at least one context", int((mo.extinct_fraction > 0).sum()), s2 + " > 0")
    for fam in FAMILIES:
        d = mo[mo.family == fam]
        add(g, f"G2.extinct_half.{fam}", f"Models of {fam} extinct in more than half of the contexts", int((d.extinct_fraction > 0.5).sum()), s2 + f" > 0.5, family == {fam}")
        add(g, f"G2.extinct_all.{fam}", f"Models of {fam} extinct in all contexts", int((d.extinct_fraction >= 1.0).sum()), s2 + f" == 1, family == {fam}")
    add(g, "G2.contexts_per_model", "Offline contexts per model", int(mo.contexts.max()), "output/resource_characterization/models.csv : contexts (max)")
    # thresholds
    s_t = "src/tasks/config/config.yaml : offline_filter."
    for k, v in cfg["offline_filter"].items():
        add(g, f"G2.threshold.{k}", f"Threshold {k}", v, s_t + k)
    # filter report
    rep = read_json(root, "output/filtering/offline_filter_report.json")
    s_r = "output/filtering/offline_filter_report.json : "
    add(g, "G2.report.n_models", "Models in the filter report", rep["n_models"], s_r + "n_models")
    add(g, "G2.report.recommended", "Recommended (report)", rep["recommended"], s_r + "recommended")
    add(g, "G2.report.passes_all_metrics", "Pass all four (report)", rep["passes_all_metrics"], s_r + "passes_all_metrics")
    for m, d in rep["metrics"].items():
        for k, v in d.items():
            add(g, f"G2.report.{m}.{k}", f"Report: {m} {k}", v, s_r + f"metrics.{m}.{k}")
    for fam, d in rep["by_family"].items():
        for k, v in d.items():
            add(g, f"G2.report.family.{fam}.{k}", f"Report: {fam} {k}", v, s_r + f"by_family.{fam}.{k}")
    for k, v in rep["measurement"].items():
        add(g, f"G2.report.measurement.{k}", f"Measurement parameter {k}", v, s_r + f"measurement.{k}")
    # 99th percentile counts
    st = read_csv(root, "output/filtering_figures/supp_thresholds_table.csv")
    for _, r in st.iterrows():
        add(g, f"G2.p99.{r.panel}.above_p99", f"{r.panel}: units beyond the 99th percentile", r.above_p99,
            f"output/filtering_figures/supp_thresholds_table.csv : above_p99, panel == {r.panel}")
        add(g, f"G2.p99.{r.panel}.p99", f"{r.panel}: 99th percentile value", r.p99,
            f"output/filtering_figures/supp_thresholds_table.csv : p99, panel == {r.panel}")


# ----------------------------------------------------------------------------- G3
def read_times(root, cfg):
    d = os.path.join(root, "data/simulation_work/times")
    files = sorted(glob.glob(os.path.join(d, "data_extraction_hpc_time_*.csv")))
    out = []
    for f in files:
        df = pd.read_csv(f, usecols=["job_name", "timers_StepUserSys_total_s", "wall_sim_s", "wall_post_s"])
        tot = df[df.job_name == "__TOTAL__"]  # summary row at the end of each file: not a simulation
        df = df[df.job_name != "__TOTAL__"].copy()
        stem = os.path.basename(f)[len("data_extraction_hpc_time_"):-4]
        fam = next((x for x in FAMILIES if stem.startswith(x + "_")), None)
        df["cpu_s"] = df.timers_StepUserSys_total_s
        df["wall_s"] = df.wall_sim_s + df.wall_post_s
        d2 = df[["cpu_s", "wall_s", "wall_sim_s"]].copy()
        d2.attrs["total_row_cpu_s"] = float(tot.timers_StepUserSys_total_s.iloc[0]) if len(tot) else None
        out.append((stem, fam, d2))
    return out


def group3(root, cfg):
    g = "G3"
    ms = read_json(root, "output/filtering/model_selection.json")
    s = "output/filtering/model_selection.json : "
    add(g, "G3.selected_total", "Models selected for the dataset", len(ms), s + "length")
    add(g, "G3.selected_unique", "Distinct models selected", len({m["model_ID"] for m in ms}), s + "nunique(model_ID)")
    cf = collections.Counter(m["reference_model"] for m in ms)
    for fam in FAMILIES:
        add(g, f"G3.selected.{fam}", f"Selected models of family {fam}", cf.get(fam, 0), s + f"reference_model == {fam}")
    cm = collections.Counter((m["selection_metric"], m["selection_criterion"]) for m in ms)
    for (met, crit), c in sorted(cm.items()):
        add(g, f"G3.selected.{met}.{crit}", f"Selected by {met} x {crit}", c, s + f"selection_metric == {met}, selection_criterion == {crit}")
    for met in METRICS:
        add(g, f"G3.selected.{met}.total", f"Selected for metric {met}", sum(c for (m, _), c in cm.items() if m == met), s + f"selection_metric == {met}")
    for crit in sorted({k[1] for k in cm}):
        add(g, f"G3.selected.criterion.{crit}", f"Selected by criterion {crit}", sum(c for (_, k), c in cm.items() if k == crit), s + f"selection_criterion == {crit}")
    fp = read_csv(root, "output/filtering/final_pool.csv", usecols=["model_ID", "recommended"])
    fp["recommended"] = fp.recommended.astype(str).str.lower().eq("true")
    ids = {m["model_ID"] for m in ms}
    add(g, "G3.selected_recommended", "Selected models that are recommended", int(fp[fp.model_ID.isin(ids)].recommended.sum()),
        "model_selection.json x final_pool.csv : recommended")
    rep = read_json(root, "output/filtering/model_selection_report.json")
    s_r = "output/filtering/model_selection_report.json : "
    for k, v in rep["parameters"].items():
        add(g, f"G3.param.{k}", f"Dataset selection parameter {k}", v, s_r + f"parameters.{k}")
    add(g, "G3.report.n_models", "Models in the selection report", rep["n_models"], s_r + "n_models")
    for L in rep["lists"]:
        t = f"{L['metric']}.{L['criterion']}"
        for k in ("selected", "candidates", "skipped_already_selected", "skipped_redundant", "rank_of_last_selected"):
            add(g, f"G3.list.{t}.{k}", f"{L['metric']} x {L['criterion']}: {k}", L[k], s_r + f"lists[metric={L['metric']}, criterion={L['criterion']}].{k}")
    outl = [L for L in rep["lists"] if L["criterion"] == "outlier_strength"]
    add(g, "G3.outlier_candidates_sum", "Outlier-strength candidates, sum over the four metrics", sum(L["candidates"] for L in outl),
        s_r + "lists[criterion == outlier_strength].candidates")
    for met, d in rep["pairs_within_metric"].items():
        for k, v in d.items():
            add(g, f"G3.pairs.{met}.{k}", f"Pairs within metric {met}: {k}", v, s_r + f"pairs_within_metric.{met}.{k}")
    # contexts
    ec = read_json(root, "data/simulation_dataset/extraction_contexts.json")
    s_e = "data/simulation_dataset/extraction_contexts.json : "
    add(g, "G3.contexts.n", "Contexts in the extraction file", len(ec["contexts"]), s_e + "contexts length")
    add(g, "G3.contexts.grid_size", "Grid size", ec["grid_size"], s_e + "grid_size")
    add(g, "G3.contexts.n_offline", "Screening (offline) contexts", ec["n_offline"], s_e + "n_offline")
    add(g, "G3.contexts.held_out", "Held-out contexts", len(ec["contexts"]) - ec["n_offline"], s_e + "len(contexts) - n_offline")
    add(g, "G3.contexts.grid_seed", "Seed of the context grid", ec["grid_seed"], s_e + "grid_seed")
    add(g, "G3.contexts.subsample_seed", "Seed of the screening subsample", ec["subsample_seed"], s_e + "subsample_seed")
    add(g, "G3.contexts.max_time", "Maximum simulated time (minutes)", ec["max_time"], s_e + "max_time")
    nc(g, "1,805 rows (as written in the paper)", "no file records a count of 1,805; extraction_contexts.json has 2,000 contexts (215 screening + 1,785 held-out). Not invented.")
    ic = read_json(root, "data/simulation_dataset/initial_conditions.json")
    s_i = "data/simulation_dataset/initial_conditions.json : "
    add(g, "G3.ic.n", "Initial conditions", ic["n_conditions"], s_i + "n_conditions")
    add(g, "G3.ic.seed", "Seed of the initial conditions", ic["initial_conditions_seed"], s_i + "initial_conditions_seed")
    for t, c in sorted(collections.Counter(x["type"] for x in ic["conditions"]).items()):
        add(g, f"G3.ic.type.{t}", f"Initial conditions of type {t}", c, s_i + f"conditions[type == {t}]")
    for k, v in ic["coverage"].items():
        add(g, f"G3.ic.coverage.{k}", f"Initial-condition coverage {k}", v, s_i + f"coverage.{k}")
    add(g, "G3.replicates", "Replicates per context", cfg["REPLICATES"], "src/tasks/config/config.yaml : REPLICATES")
    # simulations & times
    times = read_times(root, cfg)
    s_t = "data/simulation_work/times/data_extraction_hpc_time_*.csv : "
    add(g, "G3.times.n_models", "Model time files", len(times), s_t + "files")
    rows = [len(d) for _, _, d in times]
    add(g, "G3.sims.total", "Simulations in the time files, total", int(sum(rows)), s_t + "rows")
    add(g, "G3.sims.per_model_min", "Simulations per model, minimum", int(min(rows)), s_t + "rows per file")
    add(g, "G3.sims.per_model_max", "Simulations per model, maximum", int(max(rows)), s_t + "rows per file")
    add(g, "G3.sims.expected", "Expected simulations (models x contexts x initial conditions x replicates)",
        len(ms) * len(ec["contexts"]) * ic["n_conditions"] * cfg["REPLICATES"], "len(model_selection) x len(contexts) x n_conditions x REPLICATES")
    vr = read_json(root, "output/variance_decomposition/run_info.json")
    add(g, "G3.sims.variance_run_info", "Simulations listed in variance_decomposition run_info", sum(m["simulations"] for m in vr["models_included"]),
        "output/variance_decomposition/run_info.json : models_included[*].simulations")
    all_df = pd.concat([d for _, _, d in times], ignore_index=True)
    cpu_h, wall_h = all_df.cpu_s.sum() / 3600.0, all_df.wall_s.sum() / 3600.0
    add(g, "G3.time.cpu_h", "Total CPU time (hours)", cpu_h, s_t + "sum(timers_StepUserSys_total_s)/3600", "int")
    add(g, "G3.time.wall_h_sum", "Sum of per-simulation wall time (hours)", wall_h, s_t + "sum(wall_sim_s + wall_post_s)/3600", "int")
    add(g, "G3.time.wall_sim_h_sum", "Sum of per-simulation simulation-only wall time (hours)", all_df.wall_sim_s.sum() / 3600.0, s_t + "sum(wall_sim_s)/3600", "int")
    eff = os.path.join(root, "data/simulation_work/data_extraction_effective_time.txt")
    if os.path.exists(eff):
        m = re.search(r"Total wall time:\s*([0-9.]+)\s*seconds", open(eff).read())
        if m:
            add(g, "G3.time.campaign_wall_h", "Campaign effective wall time (hours)", float(m.group(1)) / 3600.0,
                "data/simulation_work/data_extraction_effective_time.txt : 'Total wall time'", "int")
    tr_cpu = [d.attrs.get("total_row_cpu_s") for _, _, d in times]
    if all(x is not None for x in tr_cpu):
        add(g, "G3.time.cpu_h_total_rows", "Total CPU time from the __TOTAL__ rows of the files (hours)", sum(tr_cpu) / 3600.0,
            s_t + "__TOTAL__ row, timers_StepUserSys_total_s", "int")
    add(g, "G3.time.cpu_median_s", "Median CPU time per simulation (s)", all_df.cpu_s.median(), s_t + "median(timers_StepUserSys_total_s)")
    add(g, "G3.time.cpu_p99_s", "99th percentile CPU time per simulation (s)", all_df.cpu_s.quantile(0.99), s_t + "p99(timers_StepUserSys_total_s)")
    add(g, "G3.time.wall_median_s", "Median wall time per simulation (s)", all_df.wall_s.median(), s_t + "median(wall_sim_s + wall_post_s)")
    add(g, "G3.time.wall_p99_s", "99th percentile wall time per simulation (s)", all_df.wall_s.quantile(0.99), s_t + "p99(wall_sim_s + wall_post_s)")
    for fam in FAMILIES:
        d = pd.concat([x for _, f, x in times if f == fam], ignore_index=True) if any(f == fam for _, f, _ in times) else None
        if d is None:
            continue
        add(g, f"G3.time.family_models.{fam}", f"Dataset models of {fam} with time files", sum(1 for _, f, _ in times if f == fam), s_t + f"family == {fam}")
        add(g, f"G3.time.cpu_median_s.{fam}", f"Median CPU time per simulation, {fam} (s)", d.cpu_s.median(), s_t + f"median(timers_StepUserSys_total_s), family == {fam}")
        add(g, f"G3.time.wall_median_s.{fam}", f"Median wall time per simulation, {fam} (s)", d.wall_s.median(), s_t + f"median(wall_sim_s + wall_post_s), family == {fam}")
        add(g, f"G3.time.cpu_h.{fam}", f"Total CPU time {fam} (hours)", d.cpu_s.sum() / 3600.0, s_t + f"sum CPU, family == {fam}", "int")
    unk = [st for st, f, _ in times if f is None]
    add(g, "G3.time.unassigned_files", "Time files whose family could not be recognised", len(unk), s_t + "filename prefix")
    mac = [x for _, f, x in times if f == "macrophage"]
    if mac:
        m = pd.concat(mac)
        add(g, "G3.time.macrophage_share_cpu_pct", "Macrophage share of the total CPU time (percent)", pct(m.cpu_s.sum(), all_df.cpu_s.sum()), s_t + "CPU, macrophage / all", "pct0")
        add(g, "G3.time.macrophage_share_wall_pct", "Macrophage share of the total wall time (percent)", pct(m.wall_s.sum(), all_df.wall_s.sum()), s_t + "wall, macrophage / all", "pct0")


# ----------------------------------------------------------------------------- G4
def group4(root, cfg):
    g = "G4"
    mo = read_csv(root, "output/resource_characterization/models.csv")
    mo["recommended"] = mo.recommended.astype(str).str.lower().eq("true")
    # Denominator = nodes of the parent interface (nodes - nodes_added), as Table 12 of the paper.
    mo["changed_pct"] = 100.0 * mo.rules_changed / (mo.nodes - mo.nodes_added)
    sm = read_csv(root, "output/resource_characterization/summary.csv")
    s = "output/resource_characterization/summary.csv : "
    for q in sorted(sm.quantity.unique()):
        d = sm[(sm.quantity == q) & (sm.level.isin(["suite", "family"]))]
        for _, r in d.iterrows():
            lab = "suite" if r.level == "suite" else r.family
            for st in ("mean", "median", "max"):
                add(g, f"G4.table.{q}.{lab}.{st}", f"{q} {st}, {lab}", r[st], s + f"{st}, quantity == {q}, level == {r.level}" + ("" if r.level == "suite" else f", family == {r.family}"))
        for _, r in sm[(sm.quantity == q) & (sm.level == "group")].iterrows():
            for st in ("mean", "median"):
                add(g, f"G4.group.{q}.{r.group}.{st}", f"{q} {st}, {r.group}", r[st], s + f"{st}, quantity == {q}, level == group, group == {r.group}")
    # models.csv-derived columns
    s_m = "output/resource_characterization/models.csv : "
    pop = [("suite", mo)] + [(fam, mo[mo.family == fam]) for fam in FAMILIES]
    for lab, d in pop:
        for col in ("in_degree_median", "in_degree_max", "out_degree_median", "out_degree_max", "n_mutations", "live_ratio_mean", "changed_pct"):
            add(g, f"G4.models.{col}.{lab}.median", f"Median over models of {col}, {lab}", d[col].median(), s_m + f"median({col})" + ("" if lab == "suite" else f", family == {lab}") + (" ; changed_pct = 100*rules_changed/(nodes - nodes_added)" if col == "changed_pct" else ""))
            add(g, f"G4.models.{col}.{lab}.max", f"Maximum over models of {col}, {lab}", d[col].max(), s_m + f"max({col})" + ("" if lab == "suite" else f", family == {lab}"))
    # pooled node degrees
    nd = read_csv(root, "output/resource_characterization/node_degrees.csv.gz")
    nd = nd.merge(mo[["model_ID", "family"]], on="model_ID", how="left")
    s_n = "output/resource_characterization/node_degrees.csv.gz : in_degree, out_degree pooled over nodes"
    add(g, "G4.nodes.rows", "Node rows in node_degrees.csv.gz", len(nd), s_n)
    for lab, d in [("suite", nd)] + [(f, nd[nd.family == f]) for f in FAMILIES]:
        for col in ("in_degree", "out_degree"):
            add(g, f"G4.nodedeg.{col}.{lab}.median", f"Pooled node {col}, median, {lab}", d[col].median(), s_n + f" ; {lab}")
            add(g, f"G4.nodedeg.{col}.{lab}.max", f"Pooled node {col}, maximum, {lab}", d[col].max(), s_n + f" ; {lab}")
    # text numbers
    n = len(mo)
    na0 = int((mo.nodes_added == 0).sum())
    add(g, "G4.text.no_added_node", "Models with no added node", na0, s_m + "nodes_added == 0")
    add(g, "G4.text.no_added_node_pct", "Models with no added node (percent)", pct(na0, n), s_m + "nodes_added == 0", "pct0")
    add(g, "G4.text.max_added", "Maximum nodes added", int(mo.nodes_added.max()), s_m + "max(nodes_added)")
    mac = mo[mo.family == "macrophage"]
    for lab, d in (("all", mo), ("macrophage", mac)):
        add(g, f"G4.text.mut_below100.{lab}", f"Models with fewer than 100 mutations ({lab})", int((d.n_mutations < 100).sum()), s_m + "n_mutations < 100")
        add(g, f"G4.text.mut_below100_pct.{lab}", f"Share with fewer than 100 mutations ({lab}, percent)", pct((d.n_mutations < 100).sum(), len(d)), s_m + "n_mutations < 100", "pct0")
        add(g, f"G4.text.mut_above1000.{lab}", f"Models with more than 1,000 mutations ({lab})", int((d.n_mutations > 1000).sum()), s_m + "n_mutations > 1000")
        add(g, f"G4.text.mut_above1000_pct.{lab}", f"Share with more than 1,000 mutations ({lab}, percent)", pct((d.n_mutations > 1000).sum(), len(d)), s_m + "n_mutations > 1000", "pct0")
    add(g, "G4.text.extinct_half", "Models extinct in more than half of the contexts", int((mo.extinct_fraction > 0.5).sum()), s_m + "extinct_fraction > 0.5")
    add(g, "G4.text.extinct_half_pct", "Models extinct in more than half of the contexts (percent)", pct((mo.extinct_fraction > 0.5).sum(), n), s_m + "extinct_fraction > 0.5", "pct0")
    add(g, "G4.text.median_final_over_initial_models", "Median over models of mean final/initial live cells", mo.live_ratio_mean.median(), s_m + "median(live_ratio_mean)")
    add(g, "G4.text.median_live_ratio_median", "Median over models of the median final/initial live cells", mo.live_ratio_median.median(), s_m + "median(live_ratio_median)")
    add(g, "G4.text.growth_share_models_pct", "Models whose median final/initial ratio exceeds 1 (percent)", pct((mo.live_ratio_median > 1).sum(), n), s_m + "live_ratio_median > 1", "pct0")
    add(g, "G4.text.growth_share_mean_models_pct", "Models whose mean final/initial ratio exceeds 1 (percent)", pct((mo.live_ratio_mean > 1).sum(), n), s_m + "live_ratio_mean > 1", "pct0")
    # offline outputs per (model, context)
    oo = read_csv(root, "output/resource_characterization/offline_outputs.csv.gz", usecols=["model_ID", "context", "live_ratio"])
    s_o = "output/resource_characterization/offline_outputs.csv.gz : live_ratio"
    add(g, "G4.text.offline_rows", "Model-context pairs in offline_outputs", len(oo), s_o + " ; rows")
    add(g, "G4.text.median_final_over_initial_pairs", "Median final/initial live cells over model-context pairs", oo.live_ratio.median(), s_o + " ; median")
    add(g, "G4.text.growth_share_pairs_pct", "Model-context pairs where live cells exceed the initial number (percent)", pct((oo.live_ratio > 1).sum(), len(oo)), s_o + " > 1", "pct0")
    add(g, "G4.text.extinct_pairs_pct", "Model-context pairs with no live cell (percent)", pct((oo.live_ratio == 0).sum(), len(oo)), s_o + " == 0", "pct1")
    # recommended vs not
    for lab, d in (("recommended", mo[mo.recommended]), ("not_recommended", mo[~mo.recommended])):
        add(g, f"G4.rec.{lab}.n", f"Models, {lab}", len(d), s_m + "recommended")
        for col in ("nodes", "arcs", "changed_pct", "n_mutations", "live_ratio_mean", "live_ratio_median"):
            add(g, f"G4.rec.{lab}.{col}.median", f"Median {col}, {lab}", d[col].median(), s_m + f"median({col}), recommended == {lab == 'recommended'}")
        add(g, f"G4.rec.{lab}.growth_share_pct", f"Share with median final/initial > 1, {lab} (percent)", pct((d.live_ratio_median > 1).sum(), len(d)),
            s_m + f"live_ratio_median > 1, recommended == {lab == 'recommended'}", "pct0")
        add(g, f"G4.rec.{lab}.extinct_half_pct", f"Share extinct in more than half the contexts, {lab} (percent)", pct((d.extinct_fraction > 0.5).sum(), len(d)),
            s_m + f"extinct_fraction > 0.5, recommended == {lab == 'recommended'}", "pct0")
    # offline per-simulation counts
    ps = read_csv(root, "output/offline_metrics/per_simulation.csv.gz", usecols=["subject", "live_cells", "initial_cells"])
    s_p = "output/offline_metrics/per_simulation.csv.gz : "
    add(g, "G4.offline.simulations", "Offline simulations", len(ps), s_p + "rows")
    add(g, "G4.offline.no_live", "Offline simulations with no live cell at the final frame", int((ps.live_cells == 0).sum()), s_p + "live_cells == 0")
    add(g, "G4.offline.no_live_pct", "Offline simulations with no live cell (percent)", pct((ps.live_cells == 0).sum(), len(ps)), s_p + "live_cells == 0", "pct1")
    add(g, "G4.offline.models", "Distinct models in the offline per-simulation file", int(ps.subject.nunique()), s_p + "nunique(subject)")


# ----------------------------------------------------------------------------- G5
def group5(root, cfg):
    g = "G5"
    wb = read_csv(root, "output/static_distances/within_between.csv")
    sb = read_csv(root, "output/static_distances_subsets/within_between_subsets.csv")
    parts = [("suite", wb[wb.set == "suite"], "output/static_distances/within_between.csv"),
             ("control", wb[wb.set == "control"], "output/static_distances/within_between.csv"),
             ("recommended", sb[sb.set == "recommended"], "output/static_distances_subsets/within_between_subsets.csv"),
             ("dataset", sb[sb.set == "dataset"], "output/static_distances_subsets/within_between_subsets.csv")]
    for name, d, f in parts:
        for _, r in d.iterrows():
            for col in ("pairs_within", "pairs_between", "mean_within", "mean_between", "ratio_of_means"):
                add(g, f"G5.wb.{name}.{r.measure}.{col}", f"{name} {r.measure}: {col}", r[col], f"{f} : {col}, set == {name}, measure == {r.measure}")
    sm = read_csv(root, "output/static_distances_subsets/subset_models.csv")
    for sub, d in sm.groupby("subset"):
        add(g, f"G5.subset.{sub}.n", f"Models in subset {sub}", len(d), "output/static_distances_subsets/subset_models.csv : rows per subset")
        for fam in FAMILIES:
            add(g, f"G5.subset.{sub}.{fam}", f"Models of {fam} in subset {sub}", int((d.family == fam).sum()),
                f"output/static_distances_subsets/subset_models.csv : subset == {sub}, family == {fam}")
    # control summary
    cs = read_csv(root, "output/static_distances/control/control_summary.csv")
    s = "output/static_distances/control/control_summary.csv : "
    for _, r in cs.iterrows():
        for col in ("max_reference_to_copy", "suite_mean_within_family", "suite_median_within_family", "max_copy_over_mean_within"):
            add(g, f"G5.control.{r.family}.{r.measure}.{col}", f"Control {r.family} {r.measure}: {col}", r[col], s + f"{col}, family == {r.family}, measure == {r.measure}", "sig3")
    for m in MEASURES:
        d = cs[cs.measure == m]
        add(g, f"G5.control.max_over_families.{m}.max_reference_to_copy", f"Control {m}: largest reference-to-copy distance over families", d.max_reference_to_copy.max(), s + f"max(max_reference_to_copy), measure == {m}")
        add(g, f"G5.control.max_over_families.{m}.max_copy_over_mean_within", f"Control {m}: largest copy distance over the suite mean within-family distance", d.max_copy_over_mean_within.max(), s + f"max(max_copy_over_mean_within), measure == {m}")
    # matrices
    cm = read_csv(root, "output/static_distances/control/models.csv")
    names = cm.model.tolist()
    fam = cm.family.tolist()
    ref = [i for i, n_ in enumerate(names) if n_ == "reference_" + fam[i]]
    for m in MEASURES:
        D = np.load(os.path.join(root, f"output/static_distances/control/distances_{m}.npy"))
        s_d = f"output/static_distances/control/distances_{m}.npy (+ control/models.csv for the labels) : "
        ftab = np.array(fam)
        ref_to_copy, copy_copy, other = [], [], []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if ftab[i] == ftab[j]:
                    (ref_to_copy if (i in ref or j in ref) else copy_copy).append(D[i, j])
                else:
                    other.append(D[i, j])
        add(g, f"G5.ctrl_matrix.{m}.n_models", f"Control models ({m} matrix)", D.shape[0], s_d + "shape")
        add(g, f"G5.ctrl_matrix.{m}.max_ref_to_copy", f"Control {m}: max reference-to-copy distance", max(ref_to_copy), s_d + "same family, one is the reference")
        add(g, f"G5.ctrl_matrix.{m}.max_copy_to_copy", f"Control {m}: max copy-to-copy distance within a family", max(copy_copy), s_d + "same family, both copies")
        add(g, f"G5.ctrl_matrix.{m}.min_other_family", f"Control {m}: min distance to a model of another family", min(other), s_d + "different families")
        add(g, f"G5.ctrl_matrix.{m}.median_other_family", f"Control {m}: median distance to a model of another family", float(np.median(other)), s_d + "different families")
        add(g, f"G5.ctrl_matrix.{m}.ratio_min_other_over_max_copy", f"Control {m}: min other-family distance over max copy distance",
            (min(other) / max(ref_to_copy + copy_copy)) if max(ref_to_copy + copy_copy) > 0 else None, s_d + "ratio (None if max copy distance is 0)")
    # toy
    tr = read_csv(root, "output/static_distances_test/toy_results.csv")
    s_t = "output/static_distances_test/toy_results.csv : "
    add(g, "G5.toy.rows", "Toy test rows", len(tr), s_t + "rows")
    add(g, "G5.toy.match_yes", "Toy rows with match == yes", int((tr.match == "yes").sum()), s_t + "match == yes")
    add(g, "G5.toy.match_other", "Toy rows with match other than yes (informative rows)", int((tr.match != "yes").sum()), s_t + "match != yes")
    for part, c in tr.groupby("part").size().items():
        add(g, f"G5.toy.rows.{part}", f"Toy rows of part {part}", int(c), s_t + f"part == {part}")
    for k, r in tr.reset_index().iterrows():
        try:
            v = float(r.obtained)
        except ValueError:
            v = str(r.obtained)
        add(g, f"G5.toy.{k:02d}.{slug(r.part)}.{slug(r.case)}.{slug(r.measure)}", f"Toy {r.part}: {r.case} / {r.measure} (expected {r.expected}, match {r.match})",
            v, s_t + f"obtained, row {k + 2}", "raw" if isinstance(v, str) else "sig3")


# ----------------------------------------------------------------------------- G6
def group6(root, cfg):
    g = "G6"
    d = "output/behavioral_levels/"
    sl = read_csv(root, d + "suite_levels.csv")
    for _, r in sl.iterrows():
        for col in sl.columns:
            if col in ("population", "metric"):
                continue
            add(g, f"G6.suite.{r.population}.{r.metric}.{col}", f"Suite levels, {r.population} / {r.metric}: {col}", r[col],
                d + f"suite_levels.csv : {col}, population == {r.population}, metric == {r.metric}")
    dl = read_csv(root, d + "dataset_levels.csv")
    for _, r in dl.iterrows():
        for col in dl.columns:
            if col in ("contexts", "metric", "note"):
                continue
            add(g, f"G6.dataset.{r.contexts}.{r.metric}.{col}", f"Dataset levels, {r.contexts} / {r.metric}: {col}", r[col],
                d + f"dataset_levels.csv : {col}, contexts == {r.contexts}, metric == {r.metric}")
    dp = read_csv(root, d + "dataset_levels_per_configuration.csv")
    for _, r in dp.iterrows():
        for col in ("variability_median", "variability_models", "outlier_strength_median", "outlier_strength_models", "mean_abs_correlation", "pairs_defined", "pairs"):
            add(g, f"G6.dataset_cfg.{r.source}.{r.contexts}.{r.metric}.{col}", f"{r.source}, {r.contexts} / {r.metric}: {col}", r[col],
                d + f"dataset_levels_per_configuration.csv : {col}, source == {r.source}, contexts == {r.contexts}, metric == {r.metric}")
    rc = read_csv(root, d + "rank_comparison.csv")
    for _, r in rc.iterrows():
        for col in ("spearman_min", "spearman_max", "spearman_screening_configuration", "models_min", "models_max"):
            add(g, f"G6.rank.{r.metric}.{r.statistic}.{col}", f"Rank comparison {r.metric} / {r.statistic}: {col}", r[col],
                d + f"rank_comparison.csv : {col}, metric == {r.metric}, statistic == {r.statistic}")
    rp = read_csv(root, d + "rank_comparison_per_configuration.csv")
    for _, r in rp.iterrows():
        add(g, f"G6.rank_cfg.{r.source}.{r.metric}.{r.statistic}", f"Spearman rho, {r.source} / {r.metric} / {r.statistic}", r.spearman_rho,
            d + f"rank_comparison_per_configuration.csv : spearman_rho, source == {r.source}, metric == {r.metric}, statistic == {r.statistic}")
    for (met, stt), x in rp[rp.source != "screening_configuration"].groupby(["metric", "statistic"]):
        add(g, f"G6.rank_range.{met}.{stt}.min", f"Spearman rho over the 5 configurations, minimum, {met} / {stt}", x.spearman_rho.min(),
            d + "rank_comparison_per_configuration.csv : min(spearman_rho), configurations 1-5")
        add(g, f"G6.rank_range.{met}.{stt}.max", f"Spearman rho over the 5 configurations, maximum, {met} / {stt}", x.spearman_rho.max(),
            d + "rank_comparison_per_configuration.csv : max(spearman_rho), configurations 1-5")
    allr = rp.spearman_rho
    add(g, "G6.rank_range.all.min", "Smallest Spearman rho of all comparisons", allr.min(), d + "rank_comparison_per_configuration.csv : min(spearman_rho)")
    add(g, "G6.rank_range.all.max", "Largest Spearman rho of all comparisons", allr.max(), d + "rank_comparison_per_configuration.csv : max(spearman_rho)")
    pm = read_csv(root, d + "per_model.csv", usecols=["model", "source", "contexts", "metric"])
    add(g, "G6.per_model.rows", "Rows of per_model.csv", len(pm), d + "per_model.csv : rows")
    add(g, "G6.per_model.models", "Distinct models in per_model.csv", int(pm.model.nunique()), d + "per_model.csv : nunique(model)")
    add(g, "G6.per_model.sources", "Distinct sources (configurations) in per_model.csv", int(pm.source.nunique()), d + "per_model.csv : nunique(source)")


# ----------------------------------------------------------------------------- G7
def group7(root, cfg):
    g = "G7"
    cp = read_csv(root, "output/variance_decomposition/components.csv")
    s = "output/variance_decomposition/components.csv : "
    ok = cp.dropna(subset=["term"])
    for _, r in ok.iterrows():
        for col, lab in (("share_percent", "share (percent)"), ("variance_component", "variance component")):
            if pd.notna(r[col]):
                add(g, f"G7.{col}.{r.output}.{slug(r.term)}", f"{r.output} / {r.term}: {lab}", r[col], s + f"{col}, output == {r.output}, term == {r.term}", "pct1" if col == "share_percent" else "sig3")
        if "negative" in r and pd.notna(r["negative"]):
            add(g, f"G7.negative.{r.output}.{slug(r.term)}", f"{r.output} / {r.term}: negative estimate flag", int(r["negative"]), s + f"negative, output == {r.output}, term == {r.term}")
    for out, d in ok.groupby("output"):
        add(g, f"G7.share_sum.{out}", f"Sum of the shares of {out} (percent)", d.share_percent.sum(), s + f"sum(share_percent), output == {out}", "sig3")
    for _, r in cp[cp.term.isna()].iterrows():
        add(g, f"G7.not_decomposed.{r.output}", f"{r.output}: not decomposed", r.note, s + f"note, output == {r.output}")
    ri = read_json(root, "output/variance_decomposition/run_info.json")
    s_r = "output/variance_decomposition/run_info.json : "
    for k, v in ri["factors"].items():
        add(g, f"G7.factor.{k}", f"Factor levels: {k}", v, s_r + f"factors.{k}")
    total = sum(m["simulations"] for m in ri["models_included"])
    add(g, "G7.sims_total", "Simulations in the decomposition", total, s_r + "sum(models_included[*].simulations)")
    add(g, "G7.models_included", "Models included in the decomposition", len(ri["models_included"]), s_r + "models_included length")
    add(g, "G7.models_excluded", "Models excluded from the decomposition", len(ri["models_excluded"]), s_r + "models_excluded length")
    add(g, "G7.no_live", "Simulations with no live cell at the final frame", ri["undefined_centroid"], s_r + "undefined_centroid")
    add(g, "G7.no_live_pct", "Simulations with no live cell at the final frame (percent)", pct(ri["undefined_centroid"], total), s_r + "undefined_centroid / sum of simulations", "pct0")


# ----------------------------------------------------------------------------- G8
def group8(root, cfg):
    g = "G8"
    rt = read_json(root, "output/reuse_test/reuse_test.json")
    s = "output/reuse_test/reuse_test.json : "
    add(g, "G8.reuse.status", "Reuse test status", rt["status"], s + "status")
    add(g, "G8.reuse.n_runs", "Reuse test: re-run simulations", rt["n_runs"], s + "n_runs")
    add(g, "G8.reuse.runs_listed", "Reuse test: runs listed", len(rt["runs"]), s + "runs length")
    for k in ("cell_data_equal", "input_parameters_equal", "run_info_equal"):
        add(g, f"G8.reuse.{k}", f"Reuse test: runs with {k}", sum(1 for r in rt["runs"] if r[k] is True), s + f"runs[*].{k} == true")
    add(g, "G8.reuse.all_equal", "Reuse test: all three comparisons true in every run",
        all(r["cell_data_equal"] and r["input_parameters_equal"] and r["run_info_equal"] for r in rt["runs"]), s + "runs[*]")
    add(g, "G8.reuse.sampling_seed", "Reuse test sampling seed", rt["sampling_seed"], s + "sampling_seed")
    add(g, "G8.reuse.families", "Reuse test: families covered", len({r["family"] for r in rt["runs"]}), s + "runs[*].family")
    add(g, "G8.reuse.replicates_used", "Reuse test: replicates used", json.dumps(rt["replicates_used"]), s + "replicates_used")

    base = os.path.join(root, "output/tests")

    def logs(sub):
        return sorted(glob.glob(os.path.join(base, sub, "*.log")))

    # resimulation
    for p in logs("selection_resimulation"):
        t = open(p, errors="replace").read()
        m = re.search(r"\[resim\] (\d+)/(\d+) identical \((\d+) with sectors\)[^\n]*?(PASS|FAIL)", t)
        rel = os.path.relpath(p, root)
        if m:
            add(g, "G8.resim.identical", "Resimulation: identical re-runs", int(m.group(1)), rel + " : '[resim] a/b identical'")
            add(g, "G8.resim.total", "Resimulation: re-runs compared", int(m.group(2)), rel + " : '[resim] a/b identical'")
            add(g, "G8.resim.with_sectors", "Resimulation: re-runs compared with sector counts", int(m.group(3)), rel + " : '(n with sectors)'")
            add(g, "G8.resim.result", "Resimulation result", m.group(4), rel + " : PASS/FAIL")
            add(g, "G8.resim.p_values", "Resimulation: process counts p tested", ",".join(sorted(set(re.findall(r"p=\s*(\d+)", t)), key=int)), rel + " : 'p=' values")
            break
    else:
        nc(g, "Resimulation identical", "no readable [resim] result line in output/tests/selection_resimulation/*.log")
    # equivalence
    for p in logs("selection_equivalence"):
        t = open(p, errors="replace").read()
        rel = os.path.relpath(p, root)
        m = re.search(r"\[equivalence\] (PASS|FAIL) \((\d+) problems?, (\d+) s\)", t)
        if m:
            add(g, "G8.equiv.result", "Equivalence test result", m.group(1), rel + " : '[equivalence] PASS|FAIL'")
            add(g, "G8.equiv.problems", "Equivalence test: problems", int(m.group(2)), rel + " : '(n problems)'")
            m2 = re.search(r"replay failures for candidates discarded in level 1: (\d+)", t)
            if m2:
                add(g, "G8.equiv.replay_failures", "Equivalence: replay failures for candidates discarded in level 1", int(m2.group(1)), rel + " : 'replay failures'")
            m3 = re.search(r"parents\.json: (\d+) parents, identical", t)
            if m3:
                add(g, "G8.equiv.parents_identical", "Equivalence: parents identical to level 1", int(m3.group(1)), rel + " : 'parents.json: n parents, identical'")
            for fm in re.finditer(r"^\s+(\w+): (stopped_f|take_all), kept (\d+), effective used (\d+) \(phase1 ([-\d]+)\), drawn used ([-\d]+) \(phase1 ([-\d]+)\)[^\n]*?prefix candidates compared (\d+)", t, re.M):
                f_ = fm.group(1)
                add(g, f"G8.equiv.{f_}.effective_used", f"Equivalence {f_}: effective candidates used", int(fm.group(4)), rel + " : family line")
                add(g, f"G8.equiv.{f_}.prefix_compared", f"Equivalence {f_}: prefix candidates compared", int(fm.group(8)), rel + " : family line")
                add(g, f"G8.equiv.{f_}.kept", f"Equivalence {f_}: interfaces kept", int(fm.group(3)), rel + " : family line")
            break
    else:
        nc(g, "Equivalence test result", "no readable [equivalence] result line in output/tests/selection_equivalence/*.log")
    # reproducibility
    done = False
    for p in logs("selection_reproducibility"):
        t = open(p, errors="replace").read()
        rel = os.path.relpath(p, root)
        if "[repro] PASS" in t:
            done = True
            m = re.search(r"\[repro\] PASS \((\d+) s\)", t)
            add(g, "G8.repro.result", "Seed-change reproducibility test result", "PASS", rel + " : '[repro] PASS'")
            if m:
                add(g, "G8.repro.seconds", "Seed-change test duration (s)", int(m.group(1)), rel + " : '[repro] PASS (n s)'")
            for k in re.finditer(r"\[repro\] (\w+) \+ 1: (\d+)/(\d+) files differ -> OK", t):
                add(g, f"G8.repro.{k.group(1)}.differ", f"{k.group(1)} + 1: files that differ", int(k.group(2)), rel + " : '[repro] seed + 1'")
                add(g, f"G8.repro.{k.group(1)}.files", f"{k.group(1)} + 1: files compared", int(k.group(3)), rel + " : '[repro] seed + 1'")
            for k in re.finditer(r"\[repro\] (\w+) \+ 1: refused before any simulation -> OK", t):
                add(g, f"G8.repro.{k.group(1)}.refused", f"{k.group(1)} + 1 refused before any simulation", True, rel + " : '[repro] seed + 1: refused'")
            m4 = re.search(r"(\d+) interface models rebuilt and identical byte for byte", t)
            if m4:
                add(g, "G8.repro.interface_models_identical", "Interface models rebuilt identical byte for byte (small run)", int(m4.group(1)), rel + " : 'rebuilt and identical'")
        elif "Traceback" in t:
            add(g, "G8.repro.first_run_failed", f"A seed-change log ended with a traceback ({os.path.basename(p)}), superseded by a passing run",
                True, rel + " : 'Traceback'")
    if not done:
        nc(g, "Seed-change reproducibility result", "no '[repro] PASS' in output/tests/selection_reproducibility/*.log")


# ----------------------------------------------------------------------------- G9
def group9(root, cfg):
    g = "G9"
    st = read_csv(root, "output/filtering_figures/supp_thresholds_table.csv")
    s = "output/filtering_figures/supp_thresholds_table.csv : "
    for _, r in st.iterrows():
        for col in ("evaluable", "pass", "shown", "above_p99", "p99"):
            add(g, f"G9.S2.{r.panel}.{col}", f"S2 {r.panel}: {col}", r[col], s + f"{col}, panel == {r.panel}")
        add(g, f"G9.S2.{r.panel}.rule", f"S2 {r.panel}: rule", r.rule, s + f"rule, panel == {r.panel}")
        add(g, f"G9.S2.{r.panel}.unit", f"S2 {r.panel}: unit", r.unit, s + f"unit, panel == {r.panel}")
    sc = "src/tasks/config/config.yaml : "
    for k in ["PROTOCOL_SEED", "INTERFACE_SEED", "MUTATION_SEED", "SAMPLING_SEED", "EXTRACTION_GRID_SEED", "INITIAL_CONDITIONS_SEED",
              "REPLICATE_SEED", "SELECTION_RANDOM_BASELINE_SEED", "STATIC_DISTANCE_SEED"]:
        add(g, f"G9.seed.{k}", f"Seed {k}", cfg[k], sc + k)
    add(g, "G9.seed.STATIC_DISTANCE_CONTROL_COPIES", "Copies per reference model in the structural control", cfg["STATIC_DISTANCE_CONTROL_COPIES"], sc + "STATIC_DISTANCE_CONTROL_COPIES")
    ec = read_json(root, "data/simulation_dataset/extraction_contexts.json")
    add(g, "G9.seed.grid_seed_file", "Context grid seed recorded in extraction_contexts.json", ec["grid_seed"], "data/simulation_dataset/extraction_contexts.json : grid_seed")
    ic = read_json(root, "data/simulation_dataset/initial_conditions.json")
    add(g, "G9.seed.ic_seed_file", "Initial-condition seed recorded in initial_conditions.json", ic["initial_conditions_seed"], "data/simulation_dataset/initial_conditions.json : initial_conditions_seed")
    rt = read_json(root, "output/reuse_test/reuse_test.json")
    add(g, "G9.seed.reuse_sampling", "Reuse test sampling seed", rt["sampling_seed"], "output/reuse_test/reuse_test.json : sampling_seed")


# ----------------------------------------------------------------------------- output
def esc(x):
    return str(x).replace("|", "\\|").replace("\n", " ")


def fmt(v):
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write_outputs(out, command):
    os.makedirs(out, exist_ok=True)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    lines = ["# paper_numbers: numbers used in the paper and in the rebuttal", "",
             f"- Generated: {now}",
             f"- Command: `{command}`",
             "- Values are read from existing outputs; nothing is recomputed by simulation.", ""]
    js = {}
    for gid, title in GROUPS:
        rows = [r for r in ROWS if r[0] == gid]
        lines += [f"## {title}", "", f"{len(rows)} quantities.", "",
                  "| id | quantity | value | as written in paper (rounded) | source (file : column/key, filter) |",
                  "|---|---|---|---|---|"]
        for _, id_, q, v, p, rule, src in rows:
            pv = "" if p is None else (f"{p} ({rule})" if rule != "as is" else str(p))
            lines.append(f"| {esc(id_)} | {esc(q)} | {esc(fmt(v))} | {esc(pv)} | {esc(src)} |")
            js[id_] = {"quantity": q, "value": v, "paper_value": p, "rounding": rule, "source": src}
        lines.append("")
    lines += ["## Not computable from released outputs", ""]
    if NOT_COMPUTABLE:
        lines += ["| group | item | reason |", "|---|---|---|"]
        for g_, item, reason in NOT_COMPUTABLE:
            lines.append(f"| {g_} | {esc(item)} | {esc(reason)} |")
    else:
        lines.append("None.")
    lines.append("")
    with open(os.path.join(out, "paper_numbers.md"), "w") as f:
        f.write("\n".join(lines))
    js["_not_computable"] = {"quantity": "items not computable", "value": [{"group": a, "item": b, "reason": c} for a, b, c in NOT_COMPUTABLE],
                             "paper_value": None, "source": "see paper_numbers.md"}
    with open(os.path.join(out, "paper_numbers.json"), "w") as f:
        json.dump(js, f, indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="../..", help="repository root, relative to the working directory")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    root = a.root
    cfg_path = a.config or os.path.join(root, "src/tasks/config/config.yaml")
    if yaml is None:
        sys.exit("pyyaml is required to read the config")
    cfg = yaml.safe_load(open(cfg_path))
    for gid, fn in (("G1", group1), ("G2", group2), ("G3", group3), ("G4", group4), ("G5", group5),
                    ("G6", group6), ("G7", group7), ("G8", group8), ("G9", group9)):
        try:
            fn(root, cfg)
        except Exception as e:  # keep going: report the group as not (fully) computable
            traceback.print_exc()
            nc(gid, f"Rest of group {gid} after the error", f"{type(e).__name__}: {e}")
    command = "python workflow/scripts/paper_numbers.py " + " ".join(sys.argv[1:])
    write_outputs(a.out, command)
    counts = collections.Counter(r[0] for r in ROWS)
    print({g: counts.get(g, 0) for g, _ in GROUPS}, "not computable:", len(NOT_COMPUTABLE))


if __name__ == "__main__":
    main()
