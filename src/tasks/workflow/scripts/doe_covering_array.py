"""
doe_covering_array.py
----------------------
Construction of the grid of 6 parameters (treatment_period, treatment_duration,
xmin, xmax, ymin, ymax) with a combinatorial covering array (AETG/Cohen, Dalal,
Parelius, Patton 1996), instead of purely random sampling.

Shared module, extracted from data_extraction_hpc.py (which used it for the 2000
extraction contexts), so that offline_sampling.py can also build the SAME
parameter space/grid for the 215 sampling contexts
(see subsample_pairwise_from_pool below) -- a single source of truth
for ranges/levels, so the two cannot diverge by mistake.
"""

import itertools
import random
from typing import List, Tuple

import numpy as np


def get_values_and_intermediates(start: float, stop: float, num: int):
    lin = np.linspace(start, stop, num)
    mids = [(lin[i] + lin[i + 1]) / 2 for i in range(len(lin) - 1)]
    return lin.tolist(), mids


# 6 parameters, 10 equally spaced values each, on the SAME ranges and with the
# SAME convention as the 48 online protocols (Protocols.get_random; change
# unify-context-ranges, spec context-parameter-space):
#   treatment_period   fraction of max_time in (0, 0.5]: 0.05, 0.10, ..., 0.50
#   treatment_duration fraction of the period in (0, 1]:  0.1, 0.2, ..., 1.0
#   xmin/xmax/ymin/ymax 0-10, ends included (0 = no substance on that border).
# 0 is excluded for period and duration: stimulation_minutes() would turn it into 1 minute.
# Minutes are obtained from simulation_model_protocol.stimulation_minutes().
_DOE_PARAMETERS = None  # initialised on first use by _doe_parameters()


def _doe_parameters():
    global _DOE_PARAMETERS
    if _DOE_PARAMETERS is None:
        treatment_periods = [round(0.05 * k, 2) for k in range(1, 11)]   # fractions of max_time
        treatment_durations = [round(0.1 * k, 1) for k in range(1, 11)]  # fractions of the period
        xmins, _ = get_values_and_intermediates(0, 10, 10)
        xmaxs, _ = get_values_and_intermediates(0, 10, 10)
        ymins, _ = get_values_and_intermediates(0, 10, 10)
        ymaxs, _ = get_values_and_intermediates(0, 10, 10)
        _DOE_PARAMETERS = [treatment_periods, treatment_durations, xmins, xmaxs, ymins, ymaxs]
    return _DOE_PARAMETERS


def _doe_row_is_valid(row) -> bool:
    # No constraint: the duration is a fraction (<= 1) of the period, so it never
    # exceeds it by construction (change unify-context-ranges, design D3).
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
        req.add(combo)              # every combination is valid (see _doe_row_is_valid)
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
    Greedy covering array (AETG/Cohen, Dalal, Parelius, Patton 1996), same
    implementation already validated (exhaustively, before being adopted
    here) in covering_array_grid_size.py: it guarantees that every valid
    combination of t columns out of 6 appears at least once among the generated rows,
    instead of hoping that random sampling achieves it by chance.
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
                f"Covering array stuck with {remaining} tuples still uncovered, "
                f"no useful candidate in {candidates_per_round} attempts."
            )

        rows.append(best_row)
        for cols in column_subsets:
            uncovered[cols].discard(tuple(best_row[c] for c in cols))

    return rows


def verify_covering_array(rows, t: int):
    """EXHAUSTIVE check, independent of the construction -- the internal count of the greedy is not trusted."""
    for cols in itertools.combinations(range(len(_doe_parameters())), t):
        req = _doe_required_tuples(cols)
        covered = set(tuple(row[c] for c in cols) for row in rows)
        if req - covered:
            return False
    return True


def build_combinations_topN(N: int, seed: int, t: int = 3) -> List[Tuple[float, float, float, float, float, float]]:
    """
    Grid built by combinatorial coverage (DoE, Cohen/Dalal/Parelius/
    Patton 1996) instead of random sampling: it guarantees that every
    combination of t=3 parameters (3-way coverage) appears at least once,
    instead of relying on chance as random.shuffle(combos)[:N] did. With
    the current grid (6 factors x 10 levels) the 3-way coverage needs
    1805 rows with seed 46 -- below N=2000, so it fits in the existing
    budget.

    seed is SINGLE and shared (not varied per model, R3.5.a
    rebuttal): same seed -> exactly the same rows, for every caller.
    """
    rows = build_covering_array(t=t, seed=seed)
    if not verify_covering_array(rows, t=t):
        raise RuntimeError("The built covering array fails the exhaustive check -- bug, do not proceed.")

    rng = random.Random(seed + 1)
    seen = set(rows)
    if len(rows) < N:
        # Padding: additional valid rows, without duplicates, beyond the
        # minimum coverage already guaranteed.
        while len(rows) < N:
            cand = _doe_random_valid_row(rng)
            if cand not in seen:
                seen.add(cand)
                rows.append(cand)
    elif len(rows) > N:
        print(f"⚠️ build_combinations_topN: N={N} is below the {len(rows)} rows required for "
              f"the {t}-way coverage -- combinatorial coverage is NOT guaranteed with this N.")
        rng.shuffle(rows)
        rows = rows[:N]

    return rows


def subsample_pairwise_from_pool(pool_rows, target_n: int, seed: int, t: int = 2):
    """
    Selects a subset of pool_rows -- NEVER new rows, only choices
    among those already present in pool_rows -- that reaches t-way
    coverage (default t=2, "all pairs of parameters"), then completes it
    up to target_n by drawing other rows, always from pool_rows, until
    the requested number is reached.

    Used to derive the 215 sampling contexts as a LITERAL subsample
    of the 2000 extraction contexts (build_combinations_topN(2000,
    seed=EXTRACTION_GRID_SEED)), instead of building an independent t=2
    covering array: every context used in the sampling is therefore one of the 2000
    used in the extraction, not a value generated by a separate run
    of the algorithm -- no new number is introduced.

    Greedy set-cover selection: at each step it chooses, among the pool rows
    NOT yet chosen, the one that covers the largest number of t-way tuples
    still uncovered. The pool is shuffled (seed) before starting,
    so as not to systematically favour the first rows of pool_rows (which are
    in the order in which the t=3 covering array generated them, not random).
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
            f"subsample_pairwise_from_pool: the given pool ({len(pool_rows)} rows) does not cover all the "
            f"required {t}-way tuples ({still_uncovered} remain uncovered) -- a larger pool is needed."
        )

    if len(selected) > target_n:
        print(f"⚠️ subsample_pairwise_from_pool: target_n={target_n} is below the {len(selected)} rows "
              f"needed for the {t}-way coverage inside this pool -- coverage is NOT guaranteed with this N.")
        rng.shuffle(selected)
        return selected[:target_n]

    # Padding up to target_n, always drawing from the pool (remaining is already
    # shuffled and does not contain already selected rows).
    while len(selected) < target_n and remaining:
        selected.append(remaining.pop(0))

    if len(selected) < target_n:
        raise RuntimeError(
            f"subsample_pairwise_from_pool: pool exhausted ({len(pool_rows)} rows) before reaching "
            f"target_n={target_n}."
        )

    return selected


# ==================== SINGLE NUMBERING OF THE CONTEXTS ====================
# Change offline-dataset-simulations (design D3). A single numbering, used by
# offline, conversion and extraction:
#   1..n_offline         the rows of the offline subset, in subset order;
#   n_offline+1..grid    the other rows of the pool, in pool order.
# Before, the extraction numbered 1..2000 in pool order and the conversion 1..215
# in subset order: 193 duplicated contexts and 193 rows never simulated.
CONTEXT_FIELDS = ("tp", "td", "xmin", "xmax", "ymin", "ymax")


def numbered_contexts(grid_seed: int, subsample_seed: int, n_offline: int = 215, grid_size: int = 2000):
    """The grid_size contexts numbered from 1, as a list of dicts
    {number, pool_row, tp, td, xmin, xmax, ymin, ymax}; pool_row is the index
    (from 0) of the row in build_combinations_topN(grid_size, grid_seed).

    Checks, at every call (they stop with AssertionError):
      - every pool row appears exactly once;
      - contexts 1..n_offline cover all pairs (t=2);
      - contexts 1..grid_size cover all triples (t=3).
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
