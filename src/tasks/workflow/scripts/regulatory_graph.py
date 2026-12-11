"""Regulatory graph of a Boolean model (change regulatory-graph-structural-distances).

Definition (Richard 2019, J. Theor. Biol. 463:67-76): node j has a positive arc to
node i if, in some state, switching j from 0 to 1 raises the value of the update
function of i, and a negative arc if it lowers it. A regulator that does both has
both arcs. The function of i is its MaBoSS `logic`, evaluated as `eval_logic` in
boolean_model_mutation.py (non-zero = active); the rule is never rewritten, so the
graph has exactly the nodes of the model.

Storage: two 0/1 matrices P and N, rows = targets, columns = regulators, in the
order of the model's nodes; self-regulation is on the diagonal.

Exact method, no approximation:
  - k <= KMAX regulators: all 2^k states, evaluated at once with numpy.
  - k > KMAX: walk of the formula tree with the set of reachable pairs
    (value with j=0, value with j=1), after fixing to constants the regulators other
    than j that occur more than once. More than MAX_REPEATED such regulators: error
    naming the model and node.
"""
import itertools
import math

import numpy as np

import boolean_model_mutation as bmm

KMAX = 22
MAX_REPEATED = 8
NAN = float("nan")


class RegulatoryGraphError(RuntimeError):
    pass


def _canon(v):
    return NAN if v != v else float(v)


def _leaf_count(t, out):
    if t is None:
        return
    if isinstance(t, bmm.Node):
        if t.replaced is not None:
            return _leaf_count(t.replaced, out)
        out[t.name] = out.get(t.name, 0) + 1
        return
    if isinstance(t, (bmm.Operator, bmm.TernaryOperator)):
        for c in t.get_children():
            _leaf_count(c, out)


def _const(t):
    return float(t.value) if isinstance(t, bmm.Parameter) else float(t.name)


# ---- all states at once (k <= KMAX)
def _veval(t, bits):
    if isinstance(t, bmm.Node):
        return _veval(t.replaced, bits) if t.replaced is not None else bits[t.name]
    if isinstance(t, (bmm.Parameter, bmm.Symbol)):
        return _const(t)
    if isinstance(t, bmm.TernaryOperator):
        c = _veval(t.node_1, bits) != 0
        return np.where(c, _veval(t.node_2, bits), _veval(t.node_3, bits))
    a = _veval(t.node_1, bits)
    if t.node_2 is None:
        assert t.operator == "!"
        return (a == 0).astype(float)
    b = _veval(t.node_2, bits)
    op = t.operator
    with np.errstate(all="ignore"):
        if op == "&":
            return ((a != 0) & (b != 0)).astype(float)
        if op == "|":
            return ((a != 0) | (b != 0)).astype(float)
        if op == "^":
            return ((a != 0) != (b != 0)).astype(float)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return np.divide(a, b)
    raise ValueError(op)


def _arcs_exhaustive(logic, regs):
    k = len(regs)
    s = np.arange(2 ** k, dtype=np.int64)
    bits = {r: ((s >> j) & 1).astype(float) for j, r in enumerate(regs)}
    f = np.broadcast_to(np.asarray(_veval(logic, bits)) != 0, s.shape)
    out = {}
    for j, r in enumerate(regs):
        i0 = s[(s >> j) & 1 == 0]
        i1 = i0 | (1 << j)
        out[r] = (bool(np.any(~f[i0] & f[i1])), bool(np.any(f[i0] & ~f[i1])))
    return out


# ---- tree walk (k > KMAX). Once the repeated regulators other than r are fixed, two
# children of an operator share no free variable except r, so the (r=0, r=1) value
# pairs of the parent are all the combinations of those of the children.
def _sop(op, a, b=None):
    if op == "!":
        return 0.0 if a != 0 or a != a else 1.0
    if op == "&":
        return float(bool(a) and bool(b))
    if op == "|":
        return float(bool(a) or bool(b))
    if op == "^":
        return float(bool(a) != bool(b))
    if op == "+":
        return _canon(a + b)
    if op == "-":
        return _canon(a - b)
    if op == "*":
        return _canon(a * b)
    if op == "/":
        return _canon(bmm._div(a, b))
    raise ValueError(op)


def _contains(t, r):
    return r in bmm._logic_nodes(t)


def _vals(t, fixed):
    if isinstance(t, bmm.Node):
        if t.replaced is not None:
            return _vals(t.replaced, fixed)
        return {fixed[t.name]} if t.name in fixed else {0.0, 1.0}
    if isinstance(t, (bmm.Parameter, bmm.Symbol)):
        return {_canon(_const(t))}
    if isinstance(t, bmm.TernaryOperator):
        C, A, B = _vals(t.node_1, fixed), _vals(t.node_2, fixed), _vals(t.node_3, fixed)
        return {x for c in C for x in (A if bool(c) else B)}
    A = _vals(t.node_1, fixed)
    if t.node_2 is None:
        return {_sop("!", a) for a in A}
    B = _vals(t.node_2, fixed)
    return {_sop(t.operator, a, b) for a in A for b in B}


def _pairs(t, r, fixed):
    if isinstance(t, bmm.Node):
        if t.replaced is not None:
            return _pairs(t.replaced, r, fixed)
        if t.name == r:
            return {(0.0, 1.0)}
    if not _contains(t, r):
        return {(v, v) for v in _vals(t, fixed)}
    if isinstance(t, bmm.TernaryOperator):
        C, X, Y = (_pairs(c, r, fixed) for c in (t.node_1, t.node_2, t.node_3))
        return {(x0 if bool(c0) else y0, x1 if bool(c1) else y1)
                for c0, c1 in C for x0, x1 in X for y0, y1 in Y}
    A = _pairs(t.node_1, r, fixed)
    if t.node_2 is None:
        return {(_sop("!", a0), _sop("!", a1)) for a0, a1 in A}
    B = _pairs(t.node_2, r, fixed)
    return {(_sop(t.operator, a0, b0), _sop(t.operator, a1, b1)) for a0, a1 in A for b0, b1 in B}


def _arcs_tree(logic, regs, counts, where):
    out = {}
    for r in regs:
        rep = sorted(v for v, c in counts.items() if c > 1 and v != r)
        if len(rep) > MAX_REPEATED:
            raise RegulatoryGraphError(
                f"{where}: {len(rep)} repeated regulators besides {r} (limit {MAX_REPEATED})")
        pos = neg = False
        for bits in itertools.product((0.0, 1.0), repeat=len(rep)):
            pp = _pairs(logic, r, dict(zip(rep, bits)))
            pos |= any(not bool(a) and bool(b) for a, b in pp)
            neg |= any(bool(a) and not bool(b) for a, b in pp)
            if pos and neg:
                break
        out[r] = (pos, neg)
    return out


def regulatory_graph(bnd_path, cfg_path, method="auto"):
    """(P, N, names) of the model in bnd_path/cfg_path. method: auto, exhaustive, tree."""
    m = bmm.BooleanModel()
    with open(bnd_path) as b, open(cfg_path) as c:
        m.import_from_bnd(b, c)
    names = list(m.nodes)
    idx = {n: i for i, n in enumerate(names)}
    P = np.zeros((len(names), len(names)), np.int8)
    N = np.zeros_like(P)
    for tgt, node in m.nodes.items():
        if node.logic is None:
            continue
        cnt = {}
        _leaf_count(node.logic, cnt)
        regs = sorted(cnt)
        if method == "tree" or (method == "auto" and len(regs) > KMAX):
            arcs = _arcs_tree(node.logic, regs, cnt, f"{bnd_path} node {tgt}")
        else:
            arcs = _arcs_exhaustive(node.logic, regs)
        for r, (pos, neg) in arcs.items():
            P[idx[tgt], idx[r]] = pos
            N[idx[tgt], idx[r]] = neg
    return P, N, names


def edge_rows(model_id, P, N, names):
    """Rows (model, regulator, target, sign) of the released edge list."""
    rows = []
    for sign, M in (("+", P), ("-", N)):
        for t, r in zip(*np.nonzero(M)):
            rows.append((model_id, names[r], names[t], sign))
    rows.sort(key=lambda x: (x[1], x[2], x[3]))
    return rows


def matrices_from_rows(rows, names):
    """Inverse of edge_rows for one model."""
    idx = {n: i for i, n in enumerate(names)}
    P = np.zeros((len(names), len(names)), np.int8)
    N = np.zeros_like(P)
    for _, reg, tgt, sign in rows:
        (P if sign == "+" else N)[idx[tgt], idx[reg]] = 1
    return P, N
