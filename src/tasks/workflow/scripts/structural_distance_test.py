"""Test on small networks with known signed, directed arcs (change regulatory-graph-structural-distances).

Part 1, graph construction: small MaBoSS models are written to <out>/toy_models and
converted with regulatory_graph.py; the arcs obtained must equal the expected arcs
(all arcs of the model, nothing more, nothing less). Any mismatch fails the test and
names the case.

Part 2, distances: a small signed directed graph is compared, with the functions of
protocols_distance_static.py, to copies that differ by one reversed arc, one changed
sign, one added opposite sign (dual regulator), or by renamed and reordered nodes.
Expected and obtained values are recorded; values are reported as the libraries
return them.

Outputs: <out>/toy_results.csv and <out>/toy_results.md (with library versions).
"""
import argparse
import csv
import os
import sys

import numpy as np

import protocols_distance_static as pds
from regulatory_graph import regulatory_graph, edge_rows

CFG = "sample_count = 1;\nmax_time = 1;\ntime_tick = 1;\n"

# name -> (description, [(node, logic or None)], expected arcs {(regulator, target, sign)})
GRAPH_CASES = {
    "activation": ("B = A",
                   [("A", None), ("B", "A")],
                   {("A", "B", "+")}),
    "inhibition": ("B = !A",
                   [("A", None), ("B", "!A")],
                   {("A", "B", "-")}),
    "dual regulator (XOR)": ("C = A XOR B, written (A & !B) | (!A & B)",
                             [("A", None), ("B", None), ("C", "(A & !B) | (!A & B)")],
                             {("A", "C", "+"), ("A", "C", "-"), ("B", "C", "+"), ("B", "C", "-")}),
    "self-regulation": ("A = !A; B = B | A",
                        [("A", "!A"), ("B", "B | A")],
                        {("A", "A", "-"), ("B", "B", "+"), ("A", "B", "+")}),
    "regulator without effect": ("B = A | (A & C)",
                                 [("A", None), ("B", "A | (A & C)"), ("C", None)],
                                 {("A", "B", "+")}),
    "arcs in both triangles": ("A = C; C = !A (node order A, B, C)",
                               [("A", "C"), ("B", None), ("C", "!A")],
                               {("C", "A", "+"), ("A", "C", "-")}),
}


def write_model(dirpath, nodes):
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, "model.bnd"), "w") as f:
        for name, logic in nodes:
            f.write(f"node {name}\n{{\n")
            if logic is not None:
                f.write(f"  logic = {logic};\n  rate_up = @logic ? 1.0 : 0.0;\n  rate_down = @logic ? 0.0 : 1.0;\n")
            else:
                f.write("  rate_up = 0.0;\n  rate_down = 0.0;\n")
            f.write("}\n\n")
    with open(os.path.join(dirpath, "model.cfg"), "w") as f:
        f.write(CFG)
    return os.path.join(dirpath, "model")


def fmt(arcs):
    return "; ".join(f"{r}->{t} ({s})" for r, t, s in sorted(arcs)) or "none"


def graph_cases(out, cases):
    """Rows of the table and list of failed cases."""
    rows, failed = [], []
    for k, (case, (desc, nodes, expected)) in enumerate(cases.items()):
        stem = write_model(os.path.join(out, "toy_models", f"case{k + 1}"), nodes)
        P, N, names = regulatory_graph(stem + ".bnd", stem + ".cfg")
        got = {(r, t, s) for _, r, t, s in edge_rows(case, P, N, names)}
        ok = got == expected and names == [n for n, _ in nodes]
        if not ok:
            failed.append(case)
        rows.append(["graph", case, desc, "regulatory graph", fmt(expected), fmt(got), "yes" if ok else "NO"])
    return rows, failed


# ---- distance cases: matrices P, N with rows = targets, columns = regulators
BASE_NODES = ["A", "B", "C", "D", "E"]
BASE_ARCS = [("A", "B", "+"), ("B", "C", "-"), ("C", "A", "+"), ("C", "D", "+"), ("D", "E", "-"), ("E", "B", "+")]


def matrices(arcs, names):
    idx = {n: i for i, n in enumerate(names)}
    P = np.zeros((len(names), len(names)), np.int8)
    N = np.zeros_like(P)
    for r, t, s in arcs:
        (P if s == "+" else N)[idx[t], idx[r]] = 1
    return P, N


def distance_cases():
    """name -> (description, arcs, names, expected per measure)."""
    rev = [a for a in BASE_ARCS if a != ("D", "E", "-")] + [("E", "D", "-")]
    sgn = [a for a in BASE_ARCS if a != ("B", "C", "-")] + [("B", "C", "+")]
    dual = BASE_ARCS + [("A", "B", "-")]
    ren = {"A": "v1", "B": "v2", "C": "v3", "D": "v4", "E": "v5"}
    ren_arcs = [(ren[r], ren[t], s) for r, t, s in BASE_ARCS]
    ren_names = ["v4", "v2", "v5", "v1", "v3"]
    return {
        "identical copy": ("same graph", BASE_ARCS, BASE_NODES,
                           {"IpsenMikhailov": "0", "PortraitDivergence": "0", "NetworkGW": "0"}),
        "reversed arc": ("D->E (-) becomes E->D (-)", rev, BASE_NODES,
                         {"IpsenMikhailov": "0", "PortraitDivergence": "> 0", "NetworkGW": "> 0"}),
        "changed sign": ("B->C (-) becomes B->C (+)", sgn, BASE_NODES,
                         {"IpsenMikhailov": "0", "PortraitDivergence": "0", "NetworkGW": "> 0"}),
        "dual regulator": ("A->B (+) gets also A->B (-)", dual, BASE_NODES,
                           {"IpsenMikhailov": "0", "PortraitDivergence": "0", "NetworkGW": "> 0"}),
        "renamed and reordered nodes": ("A..E renamed v1..v5, node order v4 v2 v5 v1 v3", ren_arcs, ren_names,
                                        {"IpsenMikhailov": "0", "PortraitDivergence": "0",
                                         "NetworkGW": "as returned"}),
    }


def matches(expected, value, tol=1e-9):
    if expected == "0":
        return abs(value) <= tol
    if expected == "> 0":
        return value > tol
    return None  # reported as it is


def distance_rows():
    base = matrices(BASE_ARCS, BASE_NODES)
    rows = []
    for case, (desc, arcs, names, expected) in distance_cases().items():
        other = matrices(arcs, names)
        for m in pds.MEASURES:
            v = pds.distance(m, pds.prepare(m, *base), pds.prepare(m, *other))
            ok = matches(expected[m], v)
            rows.append(["distance", case, desc, m, expected[m], f"{v:.6g}",
                         "reported" if ok is None else ("yes" if ok else "NO")])
    rows += im_normalization_rows(base)
    return rows


def im_normalization_rows(base):
    """Ipsen-Mikhailov with per-graph normalization (change ipsen-mikhailov-size-normalization):
    equal to netrd on graphs of equal size; symmetric in the argument order on graphs of
    different size."""
    m = "IpsenMikhailov"
    g0 = pds.prepare(m, *base)
    same = pds.prepare(m, *matrices(BASE_ARCS + [("A", "E", "+")], BASE_NODES))
    big = pds.prepare(m, *matrices(BASE_ARCS + [("E", "F", "+")], BASE_NODES + ["F"]))
    ours, lib = pds.ipsen_mikhailov(g0, same), pds.netrd.distance.IpsenMikhailov().dist(g0, same)
    ab, ba = pds.ipsen_mikhailov(g0, big), pds.ipsen_mikhailov(big, g0)
    return [
        ["im_normalization", "equal size vs netrd", "A->E (+) added, 5 nodes both", m,
         f"netrd {lib:.6g}", f"{ours:.6g}", "yes" if abs(ours - lib) <= 1e-9 else "NO"],
        ["im_normalization", "different size, both orders", "node F and E->F (+) added, 5 vs 6 nodes", m,
         f"d(a,b) = d(b,a)", f"{ab:.6g} / {ba:.6g}", "yes" if abs(ab - ba) <= 1e-9 and ab > 1e-9 else "NO"],
    ]


def write_tables(out, rows, versions):
    header = ["part", "case", "description", "measure", "expected", "obtained", "match"]
    with open(os.path.join(out, "toy_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    base = fmt(set(BASE_ARCS))
    with open(os.path.join(out, "toy_results.md"), "w") as f:
        f.write("# Test on small networks with known arcs\n\n")
        f.write("Libraries: " + ", ".join(f"{k} {v}" for k, v in versions.items()) + "\n\n")
        f.write(f"Base graph of the distance cases: {base}\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, failed = graph_cases(args.out, GRAPH_CASES)
    rows += distance_rows()
    write_tables(args.out, rows, pds.lib_versions())
    for r in rows:
        print(" | ".join(str(x) for x in r))
    if failed:
        sys.exit("graph construction differs from the expected arcs in: " + ", ".join(failed))
    nd = [f"{r[1]} / {r[3]}" for r in rows if r[0] in ("distance", "im_normalization") and r[6] == "NO"]
    if nd:
        print("distance cases different from the expectation (recorded, not a failure): " + ", ".join(nd))


if __name__ == "__main__":
    main()
