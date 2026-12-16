"""
dataset_selection.py
--------------------
Choice of the models of the trajectory dataset among those recommended by the offline filter
(change dataset-model-selection, user rule of 2026-12-10).

For each of the four filter metrics: models_by_sigma models with the highest sigma
and models_by_outliers with the highest outlier strength (D3).
  - A model enters for a metric only if it passes it and has a score > 0.
  - A model that is already chosen is skipped, and the next one is taken.
  - A model is also skipped if, on that metric, it has |r| > max_correlation with a model
    already chosen for the same metric. With fewer than min_common_contexts contexts in common, or
    with a constant profile, r is not defined and the model is not redundant.

Everything starts from the profiles of offline_metrics.summarize, one value per context (D1).
Outlier strength (D2): z = 0.6745 |x - median| / MAD, sum of z - outlier_z over the
contexts with z > outlier_z; 0 if MAD = 0.

No random operation: with equal scores the lower model_ID comes first.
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
    """All keys are mandatory: missing, None or empty -> an error that names it."""
    out = {}
    for k in SELECTION_KEYS:
        v = params.get(k) if params is not None else None
        if v is None or (isinstance(v, str) and v.strip() in ("", "None", "null")):
            raise ValueError(f"dataset_selection.{k} not set: it is mandatory")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"dataset_selection.{k} = {v!r}: a number is needed")
        if not x >= 0 or (k in INTEGER_KEYS and x != int(x)):
            raise ValueError(f"dataset_selection.{k} = {v!r}: an "
                             f"{'integer' if k in INTEGER_KEYS else 'number'} >= 0 is needed")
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
    """Pearson |r| between models i and j over the contexts used by both; NaN if not defined."""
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
    """{criterion: {metric: score per model}}; NaN where the metric cannot be evaluated."""
    prof = summary["profiles"]
    sigma = {"population": prof["population"][0].std(1), "position": summary["position_sd_um"],
             "fragmentation": summary["fragmentation_sigma"], "shape": summary["shape_sigma"]}
    strength = {m: np.array([outlier_strength(v[u], p["outlier_z"]) for v, u in zip(*prof[m])]) for m in METRICS}
    return {"standard_deviation": sigma, "outlier_strength": strength}


def select(summary, params):
    """-> (chosen, report). chosen: list of (model, metric, criterion, score)
    in the order in which they enter: the four lists by sigma, then the four by outlier."""
    p = parse_selection_params(params)
    sc = scores(summary, p)
    chosen, taken, by_metric, lists = [], set(), {m: [] for m in METRICS}, []
    for criterion, size_key in CRITERIA:
        for m in METRICS:
            s = sc[criterion][m]
            # A model that passes a metric is recommended by definition (recommended = OR).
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
                raise SelectionError(f"dataset selection: {m}, {criterion}: {n} models out of {p[size_key]} "
                                     f"({len(ranking)} candidates, {n_taken} already chosen, {n_redundant} redundant)")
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
    """model_selection.json and model_selection_report.json in out_dir (D4). model_ID =
    position in subjects.csv, as in final_pool.csv and in the suite manifest."""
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
