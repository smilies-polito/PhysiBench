"""
selection_maxmin.py
-----------------------
Distances, selection and report of the clustering (change level1-campaign-hoad-capped,
spec signature-clustering; method of the change 2026-11-09-two-level-signature-clustering,
restored after the change to 3 fixed replicates, archived as superseded). Runs on the
client with numpy.

  ||u - v||  = sqrt((1/1728) sum_{p,t} (u_{p,t} - v_{p,t})^2)            base distance
  E(A,B)     = (2/(n m)) sum_ij ||x_i - y_j||
               - (1/n^2) sum_{i,i'} ||x_i - x_i'|| - (1/m^2) sum_{j,j'} ||y_j - y_j'||
  D(A,B)     = sqrt(E(A,B))
E is the V-statistic, that is the energy distance between the EMPIRICAL distributions
of the replicates: it is >= 0 and its root is an exact metric, so the
triangle inequality (and Gonzalez's guarantee) holds on the data.
Decision of the user of 2026-11-07, in place of the U-statistic: with the U
the inequality failed by up to 0.075 on the pilot data.
k-center (Gonzalez): first center argmax_a sum_b D(a,b), then the farthest
from the centers; each candidate to the nearest center; representative = medoid.
Every tie goes to the candidate with the lowest draw_index: the rows are
sorted by draw_index, and numpy argmax/argmin take the first occurrence.

Level 1 campaign: the selection is redone after every chunk on all the complete
candidates. E(A,B) does not change when other candidates are added and the replicates
of a stopped candidate are final, so the terms (sums between replicates)
are kept in a cache (energy_cache.npz) and only the new ones are computed. The cache
is derived data: it can be deleted and is rebuilt from the counts.
"""

import json
import os

import numpy as np

import replicate_rule as rr


# --------------------------------------------------------------------------- data

def load_signatures(set_dir, ids):
    """{id: matrix (replicates x 1728)} from the count rows, only the replicates used by the rule."""
    out = {}
    for cid in ids:
        with open(os.path.join(set_dir, "state", cid + ".json")) as f:
            state = json.load(f)
        if state["status"] != "done":
            raise ValueError(f"{cid}: not complete ({state['status']})")
        n = state["replicates"]
        recs = {}
        with open(os.path.join(set_dir, "counts", cid + ".jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                recs.setdefault((r["r"], r["p"]), r["counts"])
        rows = [rr.signature([recs[(r, p)] for p in range(rr.N_PROTOCOLS)]) for r in range(1, n + 1)]
        out[cid] = np.asarray(rows, dtype=float)
    return out


# --------------------------------------------------------------------------- distances

def _base_block(X, Y, xx, yy):
    """RMS base distances between the rows of X and of Y (Gram form, clip at 0)."""
    d2 = (xx[:, None] + yy[None, :] - 2.0 * X @ Y.T) / X.shape[1]
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def _pair_mean(X, Y):
    """Mean of the base distances between the rows of X and of Y."""
    xx, yy = np.einsum("ij,ij->i", X, X), np.einsum("ij,ij->i", Y, Y)
    return float(_base_block(X, Y, xx, yy).sum() / (X.shape[0] * Y.shape[0]))


def _within(X):
    """(1/n^2) sum_{i,i'} ||x_i - x_i'|| (V-statistic, diagonal at 0)."""
    xx = np.einsum("ij,ij->i", X, X)
    block = _base_block(X, X, xx, xx)
    np.fill_diagonal(block, 0.0)
    return float(block.sum() / (X.shape[0] * X.shape[0]))


def _combine(C, w):
    E = 2.0 * C - w[:, None] - w[None, :]
    np.fill_diagonal(E, 0.0)
    return E, np.sqrt(np.maximum(E, 0.0))


def _fill(sigs, C, w, todo):
    """Terms of the candidates in todo, in CANONICAL form: the pair (a, b) with a < b (draw order)
    is always computed as _pair_mean(sigs[a], sigs[b]), whichever of the two is new.
    So the result does not depend on when a candidate entered the cache (order of the end
    of the chunks), not even in the last digit."""
    todo = set(todo)
    k = len(sigs)
    for a in sorted(todo):
        w[a] = _within(sigs[a])
    for a in range(k):
        for b in range(a + 1, k):
            if a in todo or b in todo:
                C[a, b] = C[b, a] = _pair_mean(sigs[a], sigs[b])


def energy_matrix(sigs):
    """(E, D) between the candidates of sigs (list of matrices), in the given order, without cache."""
    if any(s.shape[0] < 1 for s in sigs):
        raise ValueError("every candidate needs at least 1 replicate")
    k = len(sigs)
    C, w = np.zeros((k, k)), np.zeros(k)
    _fill(sigs, C, w, range(k))
    return _combine(C, w)


def energy_matrix_cached(set_dir, ids, sigs):
    """(E, D, new) like energy_matrix, reusing energy_cache.npz of set_dir for the candidates
    already seen with the same number of replicates; new = candidates computed now."""
    path = os.path.join(set_dir, "energy_cache.npz")
    sizes = [s.shape[0] for s in sigs]
    old = {}
    if os.path.isfile(path):
        z = np.load(path, allow_pickle=False)
        cids, csz = [str(x) for x in z["ids"]], z["sizes"]
        old = {c: (i, int(csz[i])) for i, c in enumerate(cids)}
        Cold, wold = z["cross"], z["within"]
    keep = [a for a, cid in enumerate(ids) if cid in old and old[cid][1] == sizes[a]]
    todo = [a for a in range(len(ids)) if a not in set(keep)]
    k = len(ids)
    C = np.zeros((k, k))
    w = np.zeros(k)
    if keep:
        src = np.array([old[ids[a]][0] for a in keep])
        C[np.ix_(keep, keep)] = Cold[np.ix_(src, src)]
        w[keep] = wold[src]
    if todo:
        _fill(sigs, C, w, todo)
    np.savez(path + ".tmp.npz", ids=np.array(ids), sizes=np.array(sizes), cross=C, within=w)
    os.replace(path + ".tmp.npz", path)
    E, D = _combine(C, w)
    return E, D, [ids[a] for a in todo]


def energy_direct(X, Y):
    """E (V-statistic) for a pair, with the direct double loop (for checks)."""
    def nd(u, v):
        return float(np.sqrt(np.mean((u - v) ** 2)))
    n, m = len(X), len(Y)
    c = sum(nd(x, y) for x in X for y in Y) / (n * m)
    wx = sum(nd(X[i], X[j]) for i in range(n) for j in range(n)) / (n * n)
    wy = sum(nd(Y[i], Y[j]) for i in range(m) for j in range(m)) / (m * m)
    return 2 * c - wx - wy


# --------------------------------------------------------------------------- selection

def k_center(D, k):
    """Centers in order of choice (row indices). Rows sorted by draw_index."""
    k = min(k, D.shape[0])
    centres = [int(np.argmax(D.sum(axis=1)))]
    while len(centres) < k:
        dmin = D[:, centres].min(axis=1)
        centres.append(int(np.argmax(dmin)))
    return centres


def covering_radius(D, centres):
    """Covering radius of the k-center: max_i min_c D(i, c)."""
    return float(D[:, centres].min(axis=1).max())


def batch_maxmin(D, N, B, M, threshold=0.05, n_known=None):
    """Batch selection with max-min (change budget-batch-maxmin-selection, spec
    signature-clustering "Selection is batch max-min over effective candidates").

    D: distances between the EFFECTIVE (complete) candidates in draw order; only
    the first n_known rows are used (default: all), that is the prefix already known.
    Initial pool = first B; choices = k_center(pool, N) (same first center and same
    ties as always); r = distance of the last choice from the previous ones; batch = the next B
    effective candidates (fewer if the cap M is closer); f = share of the batch
    farther than r from all the choices. Stop if f < threshold (strict); otherwise the batch
    enters the pool; also stop when pool + batch reaches M. At the stop the batch just
    checked enters the pool and the final choices are k_center(final pool, N).

    Pure and deterministic function: it is recomputed from scratch at every call.
    Returns {"checks": [...], "state": "running" | "waiting_data" | "stopped_f" |
    "stopped_cap", "n_used": effective candidates used, "final": {...} or None}.
    The indices of the choices are rows of D."""
    n = int(D.shape[0] if n_known is None else min(n_known, D.shape[0]))
    N, B, M = int(N), int(B), int(M)

    def picks_of(m):
        Dp = D[:m, :m]
        sel = k_center(Dp, N)
        r = float(Dp[sel[-1], sel[:-1]].min()) if len(sel) > 1 else None
        return sel, r, covering_radius(Dp, sel)

    checks, pool, state = [], B, None
    while True:
        if pool > n:
            state = "waiting_data"
            break
        size = min(B, M - pool)
        if size <= 0:                       # pool already at the cap (B >= M)
            state = "stopped_cap"
            break
        if pool + size > n:
            state = "waiting_data"
            break
        sel, r, cover = picks_of(pool)
        batch = np.arange(pool, pool + size)
        dmin = D[np.ix_(batch, sel)].min(axis=1)
        n_far = int((dmin > r).sum()) if r is not None else int(size)
        f = n_far / size
        stop_f = f < threshold
        stop_cap = (not stop_f) and pool + size >= M
        checks.append({"n_pool": pool, "n_batch": size, "picks": [int(s) for s in sel],
                       "r": r, "cover": cover, "n_far": n_far, "f": f,
                       "stop": "f" if stop_f else ("cap" if stop_cap else None)})
        pool += size
        if stop_f or stop_cap:
            state = "stopped_f" if stop_f else "stopped_cap"
            break
    final = None
    if state in ("stopped_f", "stopped_cap") and pool <= n:
        sel, r, cover = picks_of(pool)
        final = {"n_pool": pool, "picks": [int(s) for s in sel], "r": r, "cover": cover}
    return {"params": {"N": N, "B": B, "M": M, "threshold": threshold, "n_known": n},
            "checks": checks, "state": state, "n_used": pool if final else n, "final": final}


def random_min_distance(D, N, draws, seed):
    """Random reference (spec "Every check is reported"): for `draws` draws of N rows
    of D without replacement (numpy PCG64 with `seed`), the minimum distance among the N. Returns
    median, minimum and maximum, with seed and number of draws."""
    n = D.shape[0]
    N = min(int(N), n)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    vals = []
    iu = np.triu_indices(N, 1)
    for _ in range(int(draws)):
        s = rng.choice(n, size=N, replace=False)
        vals.append(float(D[np.ix_(s, s)][iu].min()) if N > 1 else float("nan"))
    v = np.array(vals)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "draws": int(draws), "seed": int(seed), "N": N}


def assign(D, centres):
    """Label = position of the nearest center; a tie goes to the center with the lowest row index."""
    order = sorted(centres)
    near = np.argmin(D[:, order], axis=1)
    pos = {c: centres.index(c) for c in order}
    return np.array([pos[order[j]] for j in near])


def medoids(D, labels, k):
    out = []
    for j in range(k):
        idx = np.where(labels == j)[0]
        out.append(int(idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]))
    return out


def silhouette(D, labels):
    """(mean, {cluster: mean}, s per candidate); s = 0 for the clusters of a single element."""
    n = len(labels)
    s = np.zeros(n)
    clusters = sorted(set(labels.tolist()))
    for i in range(n):
        own = np.where(labels == labels[i])[0]
        if len(own) == 1:
            continue
        a = D[i, own[own != i]].mean()
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i]) if len(clusters) > 1 else 0.0
        s[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    per = {int(c): float(s[labels == c].mean()) for c in clusters}
    return float(s.mean()), per, s


def select(set_dir, ids, k, threshold=0.7, cache=True):
    """Distances, k-center, medoids and report for a set (ids in draw order).
    Writes D.npy, E.npy, ids.json, selection.json, report.json in set_dir."""
    sigs = load_signatures(set_dir, ids)
    if cache:
        E, D, new = energy_matrix_cached(set_dir, ids, [sigs[i] for i in ids])
    else:
        (E, D), new = energy_matrix([sigs[i] for i in ids]), list(ids)
    centres = k_center(D, k)
    labels = assign(D, centres)
    meds = medoids(D, labels, len(centres))
    mean_s, per_s, s = silhouette(D, labels)
    states = {cid: json.load(open(os.path.join(set_dir, "state", cid + ".json"))) for cid in ids}
    reps = [states[c]["replicates"] for c in ids]
    clusters = {ids[centres[j]]: [ids[i] for i in np.where(labels == j)[0]] for j in range(len(centres))}
    selection = {"k": len(centres), "ids": ids,
                 "centres": [ids[c] for c in centres],
                 "clusters": clusters,
                 "medoids": [ids[m] for m in meds],
                 "medoid_of_cluster": {ids[centres[j]]: ids[meds[j]] for j in range(len(centres))},
                 "covering_radius": covering_radius(D, centres),
                 "max_distance_to_medoid": float(max(D[i, meds[labels[i]]] for i in range(len(ids))))}
    report = {"n_clustered": len(ids),
              "silhouette_mean": mean_s,
              "silhouette_per_cluster": {ids[centres[j]]: v for j, v in per_s.items()},
              "silhouette_threshold": threshold, "weak_structure": bool(mean_s <= threshold),
              "covering_radius": selection["covering_radius"],
              "replicates": {"distribution": {str(r): reps.count(r) for r in sorted(set(reps))},
                             "min": int(min(reps)), "median": float(np.median(reps)), "max": int(max(reps))},
              "cap_reached": [c for c in ids if states[c].get("cap_reached")],
              "N": {c: states[c]["N"] for c in ids},
              "distance": "sqrt of the energy distance (V-statistic) between replicate sets"}
    np.save(os.path.join(set_dir, "D.npy"), D)
    np.save(os.path.join(set_dir, "E.npy"), E)
    for name, payload in (("ids.json", ids), ("selection.json", selection), ("report.json", report)):
        tmp = os.path.join(set_dir, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, os.path.join(set_dir, name))
    return selection, report


# --------------------------------------------------------------------------- cross-branch report

def noise_s2(state):
    """S2_n of the candidate at its last replicate (from the state of the rule)."""
    rule = state["rule"]
    return rule["s2"].get(str(rule["n"]))


def branch_of(cid):
    """Branch of a model: the family for an interface (<fam>__I###), the interface for a mutant."""
    return cid.rsplit("__", 1)[0]


def cross_branch_report(members, closest=50):
    """Distances between all the kept models of a level, from different sets.

    members: list of (set_dir, id). No threshold (decision of the user of
    2026-11-07). The report gives the minimum distance, the distribution of the
    distances and the `closest` nearest pairs, with the branches and the S2 noise of the two models.
    """
    sigs, labels, s2 = [], [], []
    for set_dir, cid in members:
        sigs.append(load_signatures(set_dir, [cid])[cid])
        with open(os.path.join(set_dir, "state", cid + ".json")) as f:
            s2.append(noise_s2(json.load(f)))
        labels.append(cid)
    E, D = energy_matrix(sigs)
    iu = np.triu_indices(len(labels), 1)
    vals = D[iu]
    order = np.argsort(vals, kind="stable")[:closest]
    pairs = [{"a": labels[iu[0][o]], "b": labels[iu[1][o]], "D": float(vals[o]),
              "S2_a": s2[iu[0][o]], "S2_b": s2[iu[1][o]],
              "branch_a": branch_of(labels[iu[0][o]]), "branch_b": branch_of(labels[iu[1][o]]),
              "same_branch": branch_of(labels[iu[0][o]]) == branch_of(labels[iu[1][o]])} for o in order]
    q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    return {"n_models": len(labels), "n_pairs": int(len(vals)),
            "distance": "sqrt of the energy distance (V-statistic) between replicate sets",
            "min_D": float(vals.min()) if len(vals) else None,
            "D_percentiles": dict(zip([str(x) for x in q], np.percentile(vals, q).tolist())) if len(vals) else {},
            "closest_pairs": pairs}, D
