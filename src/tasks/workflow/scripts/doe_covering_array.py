"""
doe_covering_array.py
----------------------
Costruzione della griglia di 6 parametri (treatment_period, treatment_duration,
xmin, xmax, ymin, ymax) via covering array combinatorio (AETG/Cohen, Dalal,
Parelius, Patton 1996), invece di campionamento puramente casuale.

Modulo condiviso, estratto da data_extraction_hpc.py (che lo usava per i 2000
contesti dell'estrazione) cosi' anche offline_sampling.py puo' costruire lo
STESSO identico spazio parametri/griglia per i 215 contesti del sampling
(vedi subsample_pairwise_from_pool piu' sotto) -- un'unica fonte di verita'
per range/livelli, cosi' i due non possono divergere per errore.
"""

import itertools
import random
from typing import List, Tuple

import numpy as np


def get_values_and_intermediates(start: float, stop: float, num: int):
    lin = np.linspace(start, stop, num)
    mids = [(lin[i] + lin[i + 1]) / 2 for i in range(len(lin) - 1)]
    return lin.tolist(), mids


# 6 parametri, 10 valori equispaziati ciascuno, sugli STESSI intervalli e con la
# STESSA convenzione dei 48 protocolli online (Protocols.get_random; change
# unify-context-ranges, spec context-parameter-space):
#   treatment_period   frazione di max_time in (0, 0.5]: 0.05, 0.10, ..., 0.50
#   treatment_duration frazione del periodo in (0, 1]:    0.1, 0.2, ..., 1.0
#   xmin/xmax/ymin/ymax 0-10, estremi inclusi (0 = nessuna sostanza su quel bordo).
# Lo 0 e' escluso per periodo e durata: stimulation_minutes() lo porterebbe a 1 minuto.
# I minuti si ottengono da simulation_model_protocol.stimulation_minutes().
_DOE_PARAMETERS = None  # inizializzato al primo uso da _doe_parameters()


def _doe_parameters():
    global _DOE_PARAMETERS
    if _DOE_PARAMETERS is None:
        treatment_periods = [round(0.05 * k, 2) for k in range(1, 11)]   # frazioni di max_time
        treatment_durations = [round(0.1 * k, 1) for k in range(1, 11)]  # frazioni del periodo
        xmins, _ = get_values_and_intermediates(0, 10, 10)
        xmaxs, _ = get_values_and_intermediates(0, 10, 10)
        ymins, _ = get_values_and_intermediates(0, 10, 10)
        ymaxs, _ = get_values_and_intermediates(0, 10, 10)
        _DOE_PARAMETERS = [treatment_periods, treatment_durations, xmins, xmaxs, ymins, ymaxs]
    return _DOE_PARAMETERS


def _doe_row_is_valid(row) -> bool:
    # Nessun vincolo: la durata e' una frazione (<= 1) del periodo, quindi non lo
    # supera mai per costruzione (change unify-context-ranges, design D3).
    return True


def _doe_random_valid_row(rng):
    params = _doe_parameters()
    while True:
        row = tuple(rng.choice(params[c]) for c in range(len(params)))
        if _doe_row_is_valid(row):
            return row


def _doe_required_tuples(cols):
    params = _doe_parameters()
    value_lists = [params[c] for c in cols]
    req = set()
    for combo in itertools.product(*value_lists):
        req.add(combo)              # ogni combinazione e' valida (vedi _doe_row_is_valid)
    return req


def _doe_seeded_candidate_row(cols, target_tuple, rng):
    params = _doe_parameters()
    n_factors = len(params)
    fixed = dict(zip(cols, target_tuple))
    for _ in range(200):
        row = [fixed.get(c, None) for c in range(n_factors)]
        for c in range(n_factors):
            if row[c] is None:
                row[c] = rng.choice(params[c])
        row = tuple(row)
        if _doe_row_is_valid(row):
            return row
    return None


def build_covering_array(t: int, seed: int, candidates_per_round: int = 60):
    """
    Covering array greedy (AETG/Cohen, Dalal, Parelius, Patton 1996), stessa
    implementazione gia' validata (esaustivamente, prima di essere adottata
    qui) in covering_array_grid_size.py: garantisce che ogni combinazione
    valida di t colonne su 6 compaia almeno una volta fra le righe generate,
    invece di sperare che un campionamento random ce la faccia per caso.
    """
    params = _doe_parameters()
    n_factors = len(params)
    rng = random.Random(seed)
    column_subsets = list(itertools.combinations(range(n_factors), t))
    uncovered = {cols: _doe_required_tuples(cols) for cols in column_subsets}

    rows = []
    while sum(len(s) for s in uncovered.values()) > 0:
        best_row, best_gain = None, -1
        for _ in range(candidates_per_round):
            if rng.random() < 0.7:
                nonempty = [c for c in column_subsets if uncovered[c]]
                cols = rng.choice(nonempty)
                target = rng.choice(sorted(uncovered[cols]))
                cand = _doe_seeded_candidate_row(cols, target, rng)
                if cand is None:
                    continue
            else:
                cand = _doe_random_valid_row(rng)

            gain = sum(
                1 for cols in column_subsets
                if tuple(cand[c] for c in cols) in uncovered[cols]
            )
            if gain > best_gain:
                best_gain, best_row = gain, cand

        if best_row is None or best_gain <= 0:
            remaining = sum(len(s) for s in uncovered.values())
            raise RuntimeError(
                f"Covering array bloccato con {remaining} tuple ancora scoperte, "
                f"nessun candidato utile in {candidates_per_round} tentativi."
            )

        rows.append(best_row)
        for cols in column_subsets:
            uncovered[cols].discard(tuple(best_row[c] for c in cols))

    return rows


def verify_covering_array(rows, t: int):
    """Verifica ESAUSTIVA indipendente dalla costruzione -- non ci si fida del conteggio interno del greedy."""
    for cols in itertools.combinations(range(len(_doe_parameters())), t):
        req = _doe_required_tuples(cols)
        covered = set(tuple(row[c] for c in cols) for row in rows)
        if req - covered:
            return False
    return True


def build_combinations_topN(N: int, seed: int, t: int = 3) -> List[Tuple[float, float, float, float, float, float]]:
    """
    Griglia costruita per copertura combinatoria (DoE, Cohen/Dalal/Parelius/
    Patton 1996) invece che a campionamento casuale: garantisce che ogni
    combinazione di t=3 parametri (3-way coverage) compaia almeno una volta,
    invece di affidarsi al caso come faceva random.shuffle(combos)[:N]. Con
    la griglia attuale (6 fattori x 10 livelli) la 3-way coverage richiede
    1805 righe con seed 46 -- sotto N=2000, quindi ci sta nel budget
    esistente.

    seed e' UNICO e condiviso (non diversificato per modello, R3.5.a
    rebuttal): stesso seed -> stesse identiche righe, per ogni chiamante.
    """
    rows = build_covering_array(t=t, seed=seed)
    if not verify_covering_array(rows, t=t):
        raise RuntimeError("Covering array costruito non supera la verifica esaustiva -- bug, non procedere.")

    rng = random.Random(seed + 1)
    seen = set(rows)
    if len(rows) < N:
        # Padding: righe valide aggiuntive, senza duplicati, oltre alla
        # copertura minima gia' garantita.
        while len(rows) < N:
            cand = _doe_random_valid_row(rng)
            if cand not in seen:
                seen.add(cand)
                rows.append(cand)
    elif len(rows) > N:
        print(f"⚠️ build_combinations_topN: N={N} e' sotto le {len(rows)} righe richieste per "
              f"la {t}-way coverage -- la copertura combinatoria NON e' garantita con questo N.")
        rng.shuffle(rows)
        rows = rows[:N]

    return rows


def subsample_pairwise_from_pool(pool_rows, target_n: int, seed: int, t: int = 2):
    """
    Seleziona un sottoinsieme di pool_rows -- MAI righe nuove, solo scelte
    tra quelle gia' presenti in pool_rows -- che raggiunge la copertura
    t-way (default t=2, "tutte le coppie di parametri"), poi lo completa
    fino a target_n pescando altre righe, sempre da pool_rows, finche' non
    se ne raggiunge il numero richiesto.

    Usato per derivare i 215 contesti del sampling come sottocampione
    LETTERALE dei 2000 dell'estrazione (build_combinations_topN(2000,
    seed=EXTRACTION_GRID_SEED)), invece di costruire un covering array t=2
    indipendente: ogni contesto usato nel sampling e' quindi uno dei 2000
    usati nell'estrazione, non un valore generato da un run separato
    dell'algoritmo -- nessun numero nuovo viene introdotto.

    Selezione greedy di set-cover: ad ogni passo sceglie, tra le righe del
    pool NON ancora scelte, quella che copre il maggior numero di tuple
    t-way ancora scoperte. Il pool viene rimescolato (seed) prima di partire
    per non favorire sistematicamente le prime righe di pool_rows (che sono
    nell'ordine in cui il covering array t=3 le ha generate, non casuale).
    """
    params = _doe_parameters()
    n_factors = len(params)
    column_subsets = list(itertools.combinations(range(n_factors), t))
    uncovered = {cols: _doe_required_tuples(cols) for cols in column_subsets}

    rng = random.Random(seed)
    remaining = list(pool_rows)
    rng.shuffle(remaining)

    selected: List[Tuple] = []
    while sum(len(s) for s in uncovered.values()) > 0 and remaining:
        best_idx, best_gain = None, -1
        for idx, row in enumerate(remaining):
            gain = sum(
                1 for cols in column_subsets
                if tuple(row[c] for c in cols) in uncovered[cols]
            )
            if gain > best_gain:
                best_gain, best_idx = gain, idx
        if best_gain <= 0:
            break
        row = remaining.pop(best_idx)
        selected.append(row)
        for cols in column_subsets:
            uncovered[cols].discard(tuple(row[c] for c in cols))

    still_uncovered = sum(len(s) for s in uncovered.values())
    if still_uncovered > 0:
        raise RuntimeError(
            f"subsample_pairwise_from_pool: il pool fornito ({len(pool_rows)} righe) non copre tutte le "
            f"{t}-way tuple richieste (ne restano {still_uncovered} scoperte) -- serve un pool piu' grande."
        )

    if len(selected) > target_n:
        print(f"⚠️ subsample_pairwise_from_pool: target_n={target_n} e' sotto le {len(selected)} righe "
              f"servite per la {t}-way coverage dentro questo pool -- la copertura NON e' garantita con questo N.")
        rng.shuffle(selected)
        return selected[:target_n]

    # Padding fino a target_n, sempre pescando dal pool (remaining e' gia'
    # mischiato e non contiene righe gia' selezionate).
    while len(selected) < target_n and remaining:
        selected.append(remaining.pop(0))

    if len(selected) < target_n:
        raise RuntimeError(
            f"subsample_pairwise_from_pool: pool esaurito ({len(pool_rows)} righe) prima di raggiungere "
            f"target_n={target_n}."
        )

    return selected


# ==================== NUMERAZIONE UNICA DEI CONTESTI ====================
# Change offline-dataset-simulations (design D3). Una sola numerazione, usata da
# offline, conversione ed estrazione:
#   1..n_offline         le righe del sottoinsieme offline, nell'ordine del sottoinsieme;
#   n_offline+1..grid    le altre righe del pool, nell'ordine del pool.
# Prima l'estrazione numerava 1..2000 in ordine di pool e la conversione 1..215
# in ordine di sottoinsieme: 193 contesti doppi e 193 righe mai simulate.
CONTEXT_FIELDS = ("tp", "td", "xmin", "xmax", "ymin", "ymax")


def numbered_contexts(grid_seed: int, subsample_seed: int, n_offline: int = 215, grid_size: int = 2000):
    """I grid_size contesti numerati da 1, come lista di dict
    {number, pool_row, tp, td, xmin, xmax, ymin, ymax}; pool_row e' l'indice
    (da 0) della riga in build_combinations_topN(grid_size, grid_seed).

    Controlli, a ogni chiamata (si fermano con AssertionError):
      - ogni riga del pool compare esattamente una volta;
      - i contesti 1..n_offline coprono tutte le coppie (t=2);
      - i contesti 1..grid_size coprono tutte le triple (t=3).
    """
    pool = build_combinations_topN(grid_size, seed=grid_seed)
    index_of = {row: i for i, row in enumerate(pool)}
    assert len(index_of) == len(pool) == grid_size, (
        f"numbered_contexts: the pool has {len(pool)} rows, {len(index_of)} distinct, expected {grid_size}")
    subset = subsample_pairwise_from_pool(pool, target_n=n_offline, seed=subsample_seed, t=2)
    subset_idx = [index_of[row] for row in subset]
    in_subset = set(subset_idx)
    order = subset_idx + [i for i in range(len(pool)) if i not in in_subset]
    assert sorted(order) == list(range(grid_size)), (
        "numbered_contexts: the numbering does not hold every pool row exactly once")
    assert verify_covering_array([pool[i] for i in order[:n_offline]], t=2), (
        f"numbered_contexts: contexts 1-{n_offline} do not cover every pair of levels")
    assert verify_covering_array([pool[i] for i in order], t=3), (
        f"numbered_contexts: contexts 1-{grid_size} do not cover every triple of levels")
    return [dict(number=n, pool_row=i, **dict(zip(CONTEXT_FIELDS, pool[i])))
            for n, i in enumerate(order, start=1)]
