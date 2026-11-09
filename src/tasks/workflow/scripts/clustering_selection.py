"""
clustering_selection.py
-----------------------
Distanze, selezione e report del clustering a due livelli (change
three-replicates-kcenter-clustering, spec signature-clustering). Gira sul client
con numpy.

  z̄_A        = (1/R) sum_r z_{r}            firma del candidato: media delle R ripetizioni
  D(A,B)     = sqrt((1/1728) sum_{p,t} (z̄_A - z̄_B)^2)   distanza euclidea RMS
D e' una metrica (simmetrica, diagonale nulla, disuguaglianza triangolare), quindi
la garanzia di Gonzalez di k-center vale sui dati. Sostituisce l'energy distance
fra le distribuzioni delle ripetizioni (decisione dell'utente del 2026-11-09: 3
ripetizioni per scelta di costo, ci si fida della media).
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
    """{id: firma media (1728 valori)} dalle righe di conteggi delle R ripetizioni del candidato."""
    out = {}
    for cid in ids:
        with open(os.path.join(set_dir, "state", cid + ".json")) as f:
            state = json.load(f)
        R = state["R"]
        if state["status"] != "done" or state["replicates"] != R:
            raise ValueError(f"{cid}: not complete ({state['status']}, {state['replicates']}/{R} replicates)")
        recs = {}
        with open(os.path.join(set_dir, "counts", cid + ".jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                recs.setdefault((r["r"], r["p"]), r["counts"])
        rows = [rr.signature([recs[(r, p)] for p in range(rr.N_PROTOCOLS)]) for r in range(1, R + 1)]
        out[cid] = np.asarray(rows, dtype=float).mean(axis=0)
    return out


# --------------------------------------------------------------------------- distanze

def distance_matrix(vectors):
    """D fra le firme medie (righe), nell'ordine dato: RMS euclidea, forma di Gram con clip a 0."""
    X = np.asarray(vectors, dtype=float)
    norms = np.einsum("ij,ij->i", X, X)
    d2 = (norms[:, None] + norms[None, :] - 2.0 * X @ X.T) / X.shape[1]
    np.maximum(d2, 0.0, out=d2)
    D = np.sqrt(d2)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def distance_direct(a, b):
    """D per una coppia, calcolata direttamente (per le verifiche)."""
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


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
    D = distance_matrix([sigs[i] for i in ids])
    centres = k_center(D, k)
    labels = assign(D, centres)
    meds = medoids(D, labels, len(centres))
    mean_s, per_s, s = silhouette(D, labels)
    states = {cid: json.load(open(os.path.join(set_dir, "state", cid + ".json"))) for cid in ids}
    Rs = sorted({states[c]["R"] for c in ids})
    selection = {"k": len(centres), "ids": ids,
                 "centres": [ids[c] for c in centres],
                 "clusters": {ids[centres[j]]: [ids[i] for i in np.where(labels == j)[0]] for j in range(len(centres))},
                 "medoids": [ids[m] for m in meds],
                 "max_distance_to_medoid": float(max(D[i, meds[labels[i]]] for i in range(len(ids))))}
    report = {"silhouette_mean": mean_s, "silhouette_per_cluster": {ids[centres[j]]: v for j, v in per_s.items()},
              "silhouette_threshold": threshold, "weak_structure": bool(mean_s <= threshold),
              "replicates_per_candidate": Rs[0] if len(Rs) == 1 else Rs,
              "distance": "RMS Euclidean between mean signatures"}
    np.save(os.path.join(set_dir, "D.npy"), D)
    try:                                   # matrice dell'energy distance di una run precedente
        os.remove(os.path.join(set_dir, "E.npy"))
    except OSError:
        pass
    for name, payload in (("ids.json", ids), ("selection.json", selection), ("report.json", report)):
        with open(os.path.join(set_dir, name), "w") as f:
            json.dump(payload, f, indent=1)
    return selection, report


# --------------------------------------------------------------------------- report fra rami

def branch_of(cid):
    """Ramo di un modello: la famiglia per un'interfaccia (<fam>__I###), l'interfaccia per un mutante."""
    return cid.rsplit("__", 1)[0]


def cross_branch_report(members, closest=50):
    """Distanze fra tutti i modelli tenuti di un livello, da insiemi diversi.

    members: lista di (set_dir, id). Nessuna soglia (decisione dell'utente del
    2026-11-07). Il report da' la distanza minima, la distribuzione delle
    distanze e le `closest` coppie piu' vicine, con i rami dei due modelli.
    """
    sigs, labels = [], []
    for set_dir, cid in members:
        sigs.append(load_signatures(set_dir, [cid])[cid])
        labels.append(cid)
    D = distance_matrix(sigs)
    iu = np.triu_indices(len(labels), 1)
    vals = D[iu]
    order = np.argsort(vals, kind="stable")[:closest]
    pairs = [{"a": labels[iu[0][o]], "b": labels[iu[1][o]], "D": float(vals[o]),
              "branch_a": branch_of(labels[iu[0][o]]), "branch_b": branch_of(labels[iu[1][o]]),
              "same_branch": branch_of(labels[iu[0][o]]) == branch_of(labels[iu[1][o]])} for o in order]
    q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    return {"n_models": len(labels), "n_pairs": int(len(vals)),
            "distance": "RMS Euclidean between mean signatures",
            "min_D": float(vals.min()) if len(vals) else None,
            "D_percentiles": dict(zip([str(x) for x in q], np.percentile(vals, q).tolist())) if len(vals) else {},
            "closest_pairs": pairs}, D
