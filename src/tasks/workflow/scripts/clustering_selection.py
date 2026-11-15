"""
clustering_selection.py
-----------------------
Distanze, selezione e report del clustering (change level1-campaign-hoad-capped,
spec signature-clustering; metodo della change 2026-11-09-two-level-signature-clustering,
ripristinato dopo la change a 3 repliche fisse, archiviata come superata). Gira sul
client con numpy.

  ||u - v||  = sqrt((1/1728) sum_{p,t} (u_{p,t} - v_{p,t})^2)            distanza di base
  E(A,B)     = (2/(n m)) sum_ij ||x_i - y_j||
               - (1/n^2) sum_{i,i'} ||x_i - x_i'|| - (1/m^2) sum_{j,j'} ||y_j - y_j'||
  D(A,B)     = sqrt(E(A,B))
E e' la V-statistica, cioe' l'energy distance fra le distribuzioni EMPIRICHE
delle ripetizioni: e' >= 0 e la sua radice e' una metrica esatta, quindi la
disuguaglianza triangolare (e la garanzia di Gonzalez) vale sui dati.
Decisione dell'utente del 2026-11-07, al posto della U-statistica: con la U
la disuguaglianza saltava fino a 0,075 sui dati pilota.
k-center (Gonzalez): primo centro argmax_a sum_b D(a,b), poi il piu' lontano
dai centri; ogni candidato al centro piu' vicino; rappresentante = medoide.
Ogni pareggio va al candidato con draw_index piu' basso: le righe sono
ordinate per draw_index, e argmax/argmin di numpy prendono la prima occorrenza.

Campagna di livello 1: la selezione si rifa' dopo ogni chunk su tutti i candidati
completi. E(A,B) non cambia quando si aggiungono altri candidati e le ripetizioni
di un candidato fermo sono definitive, quindi i termini (somme fra ripetizioni)
stanno in una cache (energy_cache.npz) e si calcolano solo quelli nuovi. La cache
e' un dato derivato: si puo' cancellare e si ricostruisce dai conteggi.
"""

import json
import os

import numpy as np

import replicate_rule as rr


# --------------------------------------------------------------------------- dati

def load_signatures(set_dir, ids):
    """{id: matrice (ripetizioni x 1728)} dalle righe di conteggi, solo le ripetizioni usate dalla regola."""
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


# --------------------------------------------------------------------------- distanze

def _base_block(X, Y, xx, yy):
    """Distanze di base RMS fra le righe di X e di Y (forma di Gram, clip a 0)."""
    d2 = (xx[:, None] + yy[None, :] - 2.0 * X @ Y.T) / X.shape[1]
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def _pair_mean(X, Y):
    """Media delle distanze di base fra le righe di X e di Y."""
    xx, yy = np.einsum("ij,ij->i", X, X), np.einsum("ij,ij->i", Y, Y)
    return float(_base_block(X, Y, xx, yy).sum() / (X.shape[0] * Y.shape[0]))


def _within(X):
    """(1/n^2) sum_{i,i'} ||x_i - x_i'|| (V-statistica, diagonale a 0)."""
    xx = np.einsum("ij,ij->i", X, X)
    block = _base_block(X, X, xx, xx)
    np.fill_diagonal(block, 0.0)
    return float(block.sum() / (X.shape[0] * X.shape[0]))


def _combine(C, w):
    E = 2.0 * C - w[:, None] - w[None, :]
    np.fill_diagonal(E, 0.0)
    return E, np.sqrt(np.maximum(E, 0.0))


def _fill(sigs, C, w, todo):
    """Termini dei candidati in todo, in forma CANONICA: la coppia (a, b) con a < b (ordine di
    estrazione) si calcola sempre come _pair_mean(sigs[a], sigs[b]), qualunque dei due sia nuovo.
    Cosi' il risultato non dipende da quando un candidato e' entrato nella cache (ordine di fine
    dei chunk), nemmeno nell'ultima cifra."""
    todo = set(todo)
    k = len(sigs)
    for a in sorted(todo):
        w[a] = _within(sigs[a])
    for a in range(k):
        for b in range(a + 1, k):
            if a in todo or b in todo:
                C[a, b] = C[b, a] = _pair_mean(sigs[a], sigs[b])


def energy_matrix(sigs):
    """(E, D) fra i candidati di sigs (lista di matrici), nell'ordine dato, senza cache."""
    if any(s.shape[0] < 1 for s in sigs):
        raise ValueError("every candidate needs at least 1 replicate")
    k = len(sigs)
    C, w = np.zeros((k, k)), np.zeros(k)
    _fill(sigs, C, w, range(k))
    return _combine(C, w)


def energy_matrix_cached(set_dir, ids, sigs):
    """(E, D, nuovi) come energy_matrix, riusando energy_cache.npz di set_dir per i candidati
    gia' visti con lo stesso numero di ripetizioni; nuovi = candidati calcolati ora."""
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
    """E (V-statistica) per una coppia, con il doppio ciclo diretto (per le verifiche)."""
    def nd(u, v):
        return float(np.sqrt(np.mean((u - v) ** 2)))
    n, m = len(X), len(Y)
    c = sum(nd(x, y) for x in X for y in Y) / (n * m)
    wx = sum(nd(X[i], X[j]) for i in range(n) for j in range(n)) / (n * n)
    wy = sum(nd(Y[i], Y[j]) for i in range(m) for j in range(m)) / (m * m)
    return 2 * c - wx - wy


# --------------------------------------------------------------------------- selezione

def k_center(D, k):
    """Centri in ordine di scelta (indici di riga). Righe ordinate per draw_index."""
    k = min(k, D.shape[0])
    centres = [int(np.argmax(D.sum(axis=1)))]
    while len(centres) < k:
        dmin = D[:, centres].min(axis=1)
        centres.append(int(np.argmax(dmin)))
    return centres


def covering_radius(D, centres):
    """Raggio di copertura del k-center: max_i min_c D(i, c)."""
    return float(D[:, centres].min(axis=1).max())


def batch_maxmin(D, N, B, M, threshold=0.05, n_known=None):
    """Selezione a batch con max-min (change budget-batch-maxmin-selection, spec
    signature-clustering "Selection is batch max-min over effective candidates").

    D: distanze fra i candidati EFFETTIVI (completi) in ordine di estrazione; si usano
    solo le prime n_known righe (default: tutte), cioe' il prefisso gia' noto.
    Pool iniziale = primi B; scelte = k_center(pool, N) (stesso primo centro e stessi
    pareggi di sempre); r = distanza dell'ultima scelta dalle precedenti; batch = i B
    effettivi successivi (meno se il tetto M e' piu' vicino); f = quota del batch piu'
    lontana di r da tutte le scelte. Stop se f < threshold (stretto); altrimenti il batch
    entra nel pool; stop anche quando pool + batch arriva a M. Allo stop il batch appena
    controllato entra nel pool e le scelte finali sono k_center(pool finale, N).

    Funzione pura e deterministica: la si ricalcola da zero a ogni chiamata.
    Restituisce {"checks": [...], "state": "running" | "waiting_data" | "stopped_f" |
    "stopped_cap", "n_used": candidati effettivi usati, "final": {...} o None}.
    Gli indici delle scelte sono righe di D."""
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
        if size <= 0:                       # pool gia' al tetto (B >= M)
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


def random_min_distance(D, N, draws=100, seed=0):
    """Riferimento casuale (spec "Every check is reported"): per `draws` estrazioni di N righe
    di D senza ripetizione (numpy PCG64 con `seed`), la distanza minima fra le N. Restituisce
    mediana, minimo e massimo, con seed e numero di estrazioni."""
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
    """Etichetta = posizione del centro piu' vicino; pareggio al centro con indice di riga piu' basso."""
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
    """(media, {cluster: media}, s per candidato); s = 0 per i cluster di un solo elemento."""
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
    """Distanze, k-center, medoidi e report per un insieme (ids in ordine di estrazione).
    Scrive D.npy, E.npy, ids.json, selection.json, report.json in set_dir."""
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


# --------------------------------------------------------------------------- report fra rami

def noise_s2(state):
    """S2_n del candidato alla sua ultima ripetizione (dallo stato della regola)."""
    rule = state["rule"]
    return rule["s2"].get(str(rule["n"]))


def branch_of(cid):
    """Ramo di un modello: la famiglia per un'interfaccia (<fam>__I###), l'interfaccia per un mutante."""
    return cid.rsplit("__", 1)[0]


def cross_branch_report(members, closest=50):
    """Distanze fra tutti i modelli tenuti di un livello, da insiemi diversi.

    members: lista di (set_dir, id). Nessuna soglia (decisione dell'utente del
    2026-11-07). Il report da' la distanza minima, la distribuzione delle
    distanze e le `closest` coppie piu' vicine, con i rami e il rumore S2 dei due modelli.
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
