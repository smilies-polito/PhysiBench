"""
dataset_selection.py
--------------------
Scelta dei modelli del dataset di traiettorie fra i consigliati del filtro offline
(change dataset-model-selection, regola dell'utente del 2026-12-10).

Per ognuna delle quattro metriche del filtro: models_by_sigma modelli con la sigma piu'
alta e models_by_outliers con la forza degli outlier piu' alta (D3).
  - Un modello entra per una metrica solo se la passa e ha punteggio > 0.
  - Chi e' gia' scelto si salta, e tocca al successivo.
  - Si salta anche chi, su quella metrica, ha |r| > max_correlation con un modello gia'
    scelto per la stessa metrica. Con meno di min_common_contexts contesti in comune, o
    con un profilo costante, r non e' definita e il modello non e' ridondante.

Tutto parte dai profili di offline_metrics.summarize, un valore per contesto (D1).
Forza degli outlier (D2): z = 0.6745 |x - mediana| / MAD, somma di z - outlier_z sui
contesti con z > outlier_z; 0 se MAD = 0.

Nessuna operazione casuale: a pari punteggio viene prima il model_ID piu' basso.
"""

import json
import os

import numpy as np

from offline_metrics import METRICS

SELECTION_KEYS = ("models_by_sigma", "models_by_outliers", "max_correlation",
                  "min_common_contexts", "outlier_z")
INTEGER_KEYS = ("models_by_sigma", "models_by_outliers", "min_common_contexts")
CRITERIA = (("standard_deviation", "models_by_sigma"), ("outlier_strength", "models_by_outliers"))
SELECTION = "model_selection.json"
SELECTION_REPORT = "model_selection_report.json"


class SelectionError(RuntimeError):
    pass


def parse_selection_params(params):
    """Le chiavi sono tutte obbligatorie: mancante, None o vuota -> errore che la nomina."""
    out = {}
    for k in SELECTION_KEYS:
        v = params.get(k) if params is not None else None
        if v is None or (isinstance(v, str) and v.strip() in ("", "None", "null")):
            raise ValueError(f"dataset_selection.{k} non impostato: e' obbligatorio")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"dataset_selection.{k} = {v!r}: serve un numero")
        if not x >= 0 or (k in INTEGER_KEYS and x != int(x)):
            raise ValueError(f"dataset_selection.{k} = {v!r}: serve un "
                             f"{'intero' if k in INTEGER_KEYS else 'numero'} >= 0")
        out[k] = int(x) if k in INTEGER_KEYS else x
    return out


def outlier_strength(x, outlier_z):
    if len(x) == 0:
        return 0.0
    dev = np.abs(x - np.median(x))
    mad = np.median(dev)
    if mad == 0:
        return 0.0
    z = 0.6745 * dev / mad
    return float((z[z > outlier_z] - outlier_z).sum())


def abs_correlation(profile, i, j, min_common):
    """|r| di Pearson fra i modelli i e j sui contesti usati da entrambi; NaN se non definita."""
    values, used = profile
    both = used[i] & used[j]
    if both.sum() < max(2, min_common):
        return np.nan
    a, b = values[i, both], values[j, both]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    a, b = a - a.mean(), b - b.mean()
    return float(abs(a @ b) / np.sqrt((a @ a) * (b @ b)))


def scores(summary, p):
    """{criterio: {metrica: punteggio per modello}}; NaN dove la metrica non e' valutabile."""
    prof = summary["profiles"]
    sigma = {"population": prof["population"][0].std(1), "position": summary["position_sd_um"],
             "fragmentation": summary["fragmentation_sigma"], "shape": summary["shape_sigma"]}
    strength = {m: np.array([outlier_strength(v[u], p["outlier_z"]) for v, u in zip(*prof[m])]) for m in METRICS}
    return {"standard_deviation": sigma, "outlier_strength": strength}


def select(summary, params):
    """-> (scelti, report). scelti: lista di (modello, metrica, criterio, punteggio)
    nell'ordine in cui entrano: le quattro liste per sigma, poi le quattro per outlier."""
    p = parse_selection_params(params)
    sc = scores(summary, p)
    chosen, taken, by_metric, lists = [], set(), {m: [] for m in METRICS}, []
    for criterion, size_key in CRITERIA:
        for m in METRICS:
            s = sc[criterion][m]
            # Chi passa una metrica e' consigliato per definizione (recommended = OR).
            ok = summary["recommended"] & summary["pass"][m] & (np.nan_to_num(s, nan=0.0) > 0)
            ranking = sorted((int(i) for i in np.flatnonzero(ok)), key=lambda i: (-s[i], i))
            n, n_taken, n_redundant, last = 0, 0, 0, 0
            for rank, i in enumerate(ranking, start=1):
                if n == p[size_key]:
                    break
                if i in taken:
                    n_taken += 1
                    continue
                if any(abs_correlation(summary["profiles"][m], i, j, p["min_common_contexts"])
                       > p["max_correlation"] for j in by_metric[m]):
                    n_redundant += 1
                    continue
                chosen.append((i, m, criterion, float(s[i])))
                taken.add(i)
                by_metric[m].append(i)
                n, last = n + 1, rank
            if n < p[size_key]:
                raise SelectionError(f"selezione del dataset: {m}, {criterion}: {n} modelli su {p[size_key]} "
                                     f"({len(ranking)} candidati, {n_taken} gia' scelti, {n_redundant} ridondanti)")
            lists.append({"metric": m, "criterion": criterion, "selected": n, "candidates": len(ranking),
                          "skipped_already_selected": n_taken, "skipped_redundant": n_redundant,
                          "rank_of_last_selected": last})
    pairs = {}
    for m in METRICS:
        q = by_metric[m]
        r = np.array([abs_correlation(summary["profiles"][m], a, b, p["min_common_contexts"])
                      for x, a in enumerate(q) for b in q[x + 1:]])
        pairs[m] = {"pairs": len(r), "correlation_not_defined": int(np.isnan(r).sum())}
    return chosen, {"parameters": p, "n_models": len(chosen), "lists": lists, "pairs_within_metric": pairs}


def write_selection(summary, subjects, params, out_dir):
    """model_selection.json e model_selection_report.json in out_dir (D4). model_ID =
    posizione in subjects.csv, come in final_pool.csv e nel manifest della suite."""
    chosen, rep = select(summary, params)
    records = [{"reference_model": subjects[i]["family"], "variant_ID": subjects[i]["model"], "model_ID": i,
                "selection_metric": m, "selection_criterion": c, "selection_score": round(s, 6)}
               for i, m, c, s in chosen]
    for name, obj in ((SELECTION_REPORT, rep), (SELECTION, records)):
        tmp = os.path.join(out_dir, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=4)
            f.write("\n")
        os.replace(tmp, os.path.join(out_dir, name))
    return records, rep
