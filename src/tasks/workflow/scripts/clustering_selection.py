"""
clustering_selection.py
-----------------------
Distanze, selezione e report del clustering a due livelli (change
two-level-signature-clustering, spec signature-clustering). Gira sul client
con numpy.

  ||u - v||  = sqrt((1/1728) sum_{p,t} (u_{p,t} - v_{p,t})^2)            distanza di base
  E(A,B)     = (2/(n m)) sum_ij ||x_i - y_j||
               - (1/n^2) sum_{i,i'} ||x_i - x_i'|| - (1/m^2) sum_{j,j'} ||y_j - y_j'||
  D(A,B)     = sqrt(E(A,B))
E e' la V-statistica, cioe' l'energy distance fra le distribuzioni EMPIRICHE
delle ripetizioni: e' >= 0 e la sua radice e' una metrica esatta, quindi la
disuguaglianza triangolare (e la garanzia di Gonzalez) vale sui dati.
Decisione dell'utente del 2026-11-07, al posto della U-statistica: con la U
la disuguaglianza saltava fino a 0,075 sui dati pilota. Rispetto alla U ha in
piu' W_A/n + W_B/m (W = distanza media fra ripetizioni dello stesso modello).
k-center (Gonzalez): primo centro argmax_a sum_b D(a,b), poi il piu' lontano
dai centri; ogni candidato al centro piu' vicino; rappresentante = medoide.
Ogni pareggio va al candidato con draw_index piu' basso: le righe sono
ordinate per draw_index, e argmax/argmin di numpy prendono la prima occorrenza.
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
            n = json.load(f)["replicates"]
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


def energy_matrix(sigs):
    """(E, D) fra i candidati di sigs (lista di matrici), nell'ordine dato."""
    k = len(sigs)
    sizes = np.array([s.shape[0] for s in sigs])
    if np.any(sizes < 1):
        raise ValueError("every candidate needs at least 1 replicate")
    allrows = np.vstack(sigs)
    norms = np.einsum("ij,ij->i", allrows, allrows)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    cross = np.zeros((k, k))
    within = np.zeros(k)
    for a in range(k):
        Xa = sigs[a]
        block = _base_block(Xa, allrows, norms[starts[a]:starts[a] + sizes[a]], norms)
        own = block[:, starts[a]:starts[a] + sizes[a]]
        np.fill_diagonal(own, 0.0)
        sums = np.add.reduceat(block.sum(axis=0), starts)          # somma per candidato
        cross[a] = sums / (sizes[a] * sizes)
        within[a] = own.sum() / (sizes[a] * sizes[a])             # V-statistica: n^2
    cross = 0.5 * (cross + cross.T)
    E = 2.0 * cross - within[:, None] - within[None, :]
    np.fill_diagonal(E, 0.0)
    D = np.sqrt(np.maximum(E, 0.0))
    return E, D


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


def select(set_dir, ids, k, threshold=0.7):
    """Distanze, k-center, medoidi e report per un insieme; scrive D.npy, ids.json, selection.json, report.json."""
    sigs = load_signatures(set_dir, ids)
    E, D = energy_matrix([sigs[i] for i in ids])
    centres = k_center(D, k)
    labels = assign(D, centres)
    meds = medoids(D, labels, len(centres))
    mean_s, per_s, s = silhouette(D, labels)
    states = {cid: json.load(open(os.path.join(set_dir, "state", cid + ".json"))) for cid in ids}
    reps = [states[c]["replicates"] for c in ids]
    selection = {"k": len(centres), "ids": ids,
                 "centres": [ids[c] for c in centres],
                 "clusters": {ids[centres[j]]: [ids[i] for i in np.where(labels == j)[0]] for j in range(len(centres))},
                 "medoids": [ids[m] for m in meds],
                 "max_distance_to_medoid": float(max(D[i, meds[labels[i]]] for i in range(len(ids))))}
    report = {"silhouette_mean": mean_s, "silhouette_per_cluster": {ids[centres[j]]: v for j, v in per_s.items()},
              "silhouette_threshold": threshold, "weak_structure": bool(mean_s <= threshold),
              "replicates": {"min": int(min(reps)), "median": float(np.median(reps)), "max": int(max(reps)),
                             "over_100": [c for c, r in zip(ids, reps) if r > 100]},
              "N": {c: states[c]["N"] for c in ids}}
    np.save(os.path.join(set_dir, "D.npy"), D)
    np.save(os.path.join(set_dir, "E.npy"), E)
    for name, payload in (("ids.json", ids), ("selection.json", selection), ("report.json", report)):
        with open(os.path.join(set_dir, name), "w") as f:
            json.dump(payload, f, indent=1)
    return selection, report


# --------------------------------------------------------------------------- report fra rami

def noise_s2(state):
    """S2_n del candidato alla sua ultima ripetizione (dallo stato della regola)."""
    rule = state["rule"]
    return rule["s2"].get(str(rule["n"]))


def cross_branch_report(members, closest=50):
    """Distanze fra tutti i modelli tenuti di un livello, da insiemi diversi.

    members: lista di (set_dir, id). Nessuna soglia (decisione dell'utente del
    2026-11-07: il criterio per "non si distingue dal rumore" e' aperto). Il
    report da' la distanza minima, la distribuzione delle distanze e le
    `closest` coppie piu' vicine con il rumore S2 di ciascun modello.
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
              "S2_a": s2[iu[0][o]], "S2_b": s2[iu[1][o]]} for o in order]
    q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    return {"n_models": len(labels), "n_pairs": int(len(vals)),
            "min_D": float(vals.min()) if len(vals) else None,
            "D_percentiles": dict(zip([str(x) for x in q], np.percentile(vals, q).tolist())) if len(vals) else {},
            "closest_pairs": pairs}, D
