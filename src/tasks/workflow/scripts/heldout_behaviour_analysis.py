#!/usr/bin/env python3
"""
heldout_behaviour_analysis.py
-----------------------------
Eterogeneita' comportamentale del dataset di traiettorie, misurata sui contesti
che non hanno partecipato a nessuna decisione di filtraggio o selezione.

Perche' esiste
--------------
R3.6.a: i 60 modelli del dataset sono selezionati perche' mostrano alta
variabilita' o comportamento outlier, e la validazione riportava che quei
modelli sono variabili e outlier -- misurando la proprieta' sugli stessi
contesti usati per sceglierli. Il reviewer chiede contesti held-out.

I 215 contesti del filtraggio sono i primi della griglia da 2000; i contesti
dal 216 in poi non sono mai stati usati per filtrare o selezionare. Misurare
li' non dimostra che la suite sia diversa -- i modelli restano scelti perche'
estremi -- ma dimostra che mantengono quel comportamento su contesti che non
hanno concorso a sceglierli, che e' cosa diversa e non circolare.

Legge il dataset rilasciato, non gli intermedi del filtraggio: le cifre sono
ricalcolabili da chi scarica la risorsa. Durante la costruzione il dataset sta
negli store dei modelli (<modello>/data/store, change extraction-compact-storage,
D7); dopo l'export della release, nei file cell_data/. Si leggono entrambi, con
lo stesso criterio sui nomi.
"""

import argparse
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_store as ostore  # noqa: E402
from evaluation_functions import (  # noqa: E402
    CircularEvaluationFunction, SquaredEvaluationFunction,
    SpatialEvaluationFunctionType,
)

# Stesse nove funzioni di offline_sampling.EVALUATION_FUNCTIONS, nello stesso
# ordine. AliveCells e' calcolata a parte perche' qui i dati sono il JSON del
# dataset, non un MultiCellDS: le funzioni spaziali ricevono le coordinate.
FUNCTION_NAMES = [
    "AliveCells", "Circular", "Circular_WT_DISTRIBUTION", "Squared",
    "Squared_WT_DISTRIBUTION", "Circular_2", "Circular_2_WT_DISTRIBUTION",
    "Squared_2", "Squared_2_WT_DISTRIBUTION",
]
SPATIAL = [
    CircularEvaluationFunction(center=(0, 0), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    CircularEvaluationFunction(center=(0, 0), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    SquaredEvaluationFunction(center=(0, 0), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    SquaredEvaluationFunction(center=(0, 0), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    CircularEvaluationFunction(center=(-50, -50), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    CircularEvaluationFunction(center=(-50, -50), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    SquaredEvaluationFunction(center=(-50, -50), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    SquaredEvaluationFunction(center=(-50, -50), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
]


def evaluate_frame(x, y, phase):
    """Le nove funzioni su un frame del dataset.

    Le funzioni spaziali sono quelle di evaluation_functions.py, che leggono da
    un file MultiCellDS: qui il dato e' gia' in memoria, quindi si sostituisce
    solo il caricamento (monkeypatch di load_alive_cells) e la logica resta
    quella condivisa con il filtraggio, invece di essere riscritta.
    """
    import evaluation_functions as ef
    alive = np.array([[xi, yi] for xi, yi, p in zip(x, y, phase) if p == "alive"],
                     dtype=float).reshape(-1, 2)
    original = ef.load_alive_cells
    ef.load_alive_cells = lambda _path: alive
    try:
        return [float(len(alive))] + [float(fn.run(None)) for fn in SPATIAL]
    finally:
        ef.load_alive_cells = original


def last_frame(cell_data):
    """L'ultimo istante salvato, come fa il filtraggio (ultimo step disponibile)."""
    return cell_data[max(cell_data, key=float)]


def load_model_responses(model_dir, min_context, max_context):
    """{context_id: vettore delle nove funzioni}, mediato sulle repliche.

    La media sulle repliche isola la risposta al contesto dalla variabilita'
    stocastica: e' il motivo per cui il dataset le tiene separate.
    """
    per_context = defaultdict(list)
    for stem, load in model_simulations(model_dir):
        parts = stem.split("_")
        if len(parts) != 2:
            continue
        ctx = int(parts[0])
        if ctx < min_context or (max_context is not None and ctx > max_context):
            continue
        frame = last_frame(load())
        per_context[ctx].append(
            evaluate_frame(frame["x_position"], frame["y_position"], frame["current_phase"]))
    return {c: np.mean(v, axis=0) for c, v in per_context.items()}


def model_simulations(model_dir):
    """(nome della simulazione, funzione che ne carica il cell_data), dallo store del
    modello se c'e', altrimenti dai file cell_data/ esportati."""
    store_dir = ostore.dataset_store_dir(model_dir)
    if os.path.isdir(store_dir):
        for stem, record in ostore.OfflineStore(store_dir, key="sim_id").iter_records():
            yield stem, (lambda r=record: ostore.decode_cell_data(r))
        return
    cell_dir = os.path.join(model_dir, "data", "cell_data")
    for path in sorted(glob.glob(os.path.join(cell_dir, "cell_data_*.json.gz"))):
        stem = os.path.basename(path)[len("cell_data_"):-len(".json.gz")]
        def load(p=path):
            with gzip.open(p) as fh:
                return json.load(fh)
        yield stem, load


def has_simulations(model_dir):
    return (os.path.isdir(ostore.dataset_store_dir(model_dir))
            or os.path.isdir(os.path.join(model_dir, "data", "cell_data")))


def outlier_strength(values, threshold=3.5):
    """Stesso z-score modificato usato per selezionare i modelli."""
    vals = np.asarray(values, dtype=float)
    median = np.median(vals)
    mad = np.median(np.abs(vals - median))
    if mad == 0:
        return 0.0
    abs_mz = np.abs(0.6745 * (vals - median) / mad)
    return float(np.sum(abs_mz[abs_mz > threshold] - threshold))


def analyse(responses_by_model, function_index, label):
    """Correlazione media fra modelli e outlier-strength, su UNA funzione.

    function_index e' esplicito di proposito: la metrica riportata per un
    output dev'essere calcolata su quell'output. Nel notebook di filtraggio
    correlazione e outlier finivano sull'ultima funzione rimasta nello scope
    del loop, mentre il grafico si etichettava come AliveCells.
    """
    models = sorted(responses_by_model)
    shared = sorted(set.intersection(*(set(responses_by_model[m]) for m in models)))
    if len(shared) < 2:
        print(f"  {label}: meno di due contesti in comune, niente da riportare")
        return None

    matrix = np.array([[responses_by_model[m][c][function_index] for c in shared] for m in models])

    # Un modello la cui risposta non varia su questi contesti ha deviazione
    # standard nulla: la sua correlazione con chiunque e' indefinita, non zero.
    # Si escludono quelle coppie invece di lasciar propagare nan, e si dice
    # quanti modelli sono stati esclusi -- se sono molti, la cifra riportata
    # descrive un sottoinsieme e non l'insieme dichiarato.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(matrix)
    off = ~np.eye(len(models), dtype=bool)
    finite = np.isfinite(corr) & off
    constant = int(np.sum(np.std(matrix, axis=1) == 0))
    if constant:
        print(f"      {constant}/{len(models)} modelli con risposta costante su questi "
              f"contesti: esclusi dalla correlazione")
    avg_abs = float(np.mean(np.abs(corr[finite]))) if finite.any() else float("nan")
    max_abs = float(np.max(np.abs(corr[finite]))) if finite.any() else float("nan")

    strengths = np.array([outlier_strength(row) for row in matrix])

    print(f"  {label}")
    print(f"      funzione            : {FUNCTION_NAMES[function_index]}")
    print(f"      modelli / contesti  : {len(models)} / {len(shared)} "
          f"(da {shared[0]} a {shared[-1]})")
    print(f"      correlazione media  : {avg_abs:.5f}   massima: {max_abs:.5f}")
    print(f"      outlier-strength    : media {strengths.mean():.2f}, "
          f"max {strengths.max():.2f}, quartili "
          f"{np.percentile(strengths, [25, 50, 75]).round(2).tolist()}")
    return {
        "scope": label,
        "models_with_constant_response": constant,
        "evaluation_function": FUNCTION_NAMES[function_index],
        "n_models": len(models),
        "n_contexts": len(shared),
        "context_range": [shared[0], shared[-1]],
        "mean_abs_correlation": avg_abs,
        "max_abs_correlation": max_abs,
        "outlier_strength_mean": float(strengths.mean()),
        "outlier_strength_max": float(strengths.max()),
        "outlier_strength_quartiles": np.percentile(strengths, [25, 50, 75]).tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, help="Radice del dataset di traiettorie")
    ap.add_argument("--filtering-contexts", type=int, default=215,
                    help="Numero di contesti usati dal filtraggio: i successivi sono held-out")
    ap.add_argument("--function", default="AliveCells", choices=FUNCTION_NAMES,
                    help="Funzione di valutazione su cui riportare le metriche")
    ap.add_argument("--output", help="File JSON dove scrivere le cifre riportate")
    args = ap.parse_args()

    fidx = FUNCTION_NAMES.index(args.function)
    models = sorted(d for d in os.listdir(args.dataset_root)
                    if has_simulations(os.path.join(args.dataset_root, d)))
    if not models:
        raise SystemExit(f"Nessun modello con dati sotto {args.dataset_root}")
    print(f"{len(models)} modelli nel dataset\n")

    full = {m: load_model_responses(os.path.join(args.dataset_root, m), 1, None) for m in models}
    held = {m: {c: v for c, v in r.items() if c > args.filtering_contexts} for m, r in full.items()}

    results = []
    print("Contesti held-out -- mai usati per filtrare o selezionare:")
    r = analyse(held, fidx, f"held-out (contesti > {args.filtering_contexts})")
    if r:
        results.append(r)
    print("\nGriglia completa -- include i contesti usati per il filtraggio:")
    r = analyse(full, fidx, "griglia completa")
    if r:
        results.append(r)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nCifre scritte in {args.output}")


if __name__ == "__main__":
    main()
