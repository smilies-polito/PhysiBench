#!/usr/bin/env python3
"""
Check that the filtering simulations differ where they must differ and
coincide where they must coincide.

What must hold, by construction of the pipeline:

  - same subject, different contexts    -> SAME initial population
        (InitialPosition depends on the model, not on the protocol)
  - same subject and context, different replicates -> SAME initial population
        (replicates change the simulator seed, not the initial conditions)
  - different subjects                  -> DIFFERENT initial population
        (each model has its own InitialPosition, derived from its identity)
  - different contexts                  -> different trajectories
        (otherwise the protocol has no effect and the filtering does not discriminate)
  - different replicates                -> different trajectories
        (otherwise there is no stochastic variability to estimate)

A failure here invalidates the filtering, the selection of the 60 and the reuse of the 215
in the dataset: they all assume these properties.
"""

import argparse
import os
import sys
from collections import Counter

import offline_store as ostore


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result-dir", required=True,
                   help="output/sampling/results: the simulations are read from the store next to it, "
                        "output/sampling/store (change offline-compact-chunk-storage)")
    p.add_argument("--subjects", type=int, nargs="+", required=True,
                   help="indices of the subjects to check")
    p.add_argument("--contexts", type=int, nargs="+",
                   default=[0, 7, 23, 51, 88, 107, 133, 160, 190, 214],
                   help="contexts to sample (spread out, not consecutive: contexts "
                        "close in the grid can have similar parameters and give "
                        "identical trajectories by chance)")
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--expected-frames", type=int, default=37)
    return p.parse_args()


_CACHE = {}


def preload(result_dir, subjects, contexts, replicates):
    """Read from the store, in one pass, the simulations needed for the check."""
    store = ostore.OfflineStore(os.path.join(os.path.dirname(os.path.abspath(result_dir)), "store"))
    jobs = {f"subject_{i}_context_{c}_rep_{r}" for i in subjects for c in contexts for r in range(replicates)}
    for job, record in store.iter_records(jobs):
        d = ostore.decode_cell_data(record)
        keys = sorted(d, key=float)
        _CACHE[job] = {"name": job, "keys": keys, "frames": [d[k] for k in keys]}


def load(result_dir, i, c, r):
    return _CACHE.get(f"subject_{i}_context_{c}_rep_{r}")


def initial_positions(sim):
    fr = sim["frames"][0]
    return frozenset(zip(fr["x_position"], fr["y_position"]))


def trajectory(sim):
    return tuple(sum(1 for p in fr["current_phase"] if p == "alive") for fr in sim["frames"])


def main():
    a = parse_args()
    problems, checked, degeneri = [], Counter(), []
    preload(a.result_dir, a.subjects, a.contexts, a.replicates)

    for i in a.subjects:
        sims = {}
        for c in a.contexts:
            for r in range(a.replicates):
                s = load(a.result_dir, i, c, r)
                if s is None:
                    problems.append(f"subject {i}: missing context {c} replicate {r}")
                else:
                    sims[(c, r)] = s

        if not sims:
            problems.append(f"subject {i}: no simulation found")
            continue

        # expected frames
        for (c, r), s in sims.items():
            checked["simulations"] += 1
            if len(s["keys"]) != a.expected_frames:
                problems.append(f"{s['name']}: {len(s['keys'])} frames instead of {a.expected_frames}")

        ref = initial_positions(sims[min(sims)])
        print(f"\n=== subject {i}: {len(sims)} simulations, "
              f"{len(ref)} initial cells, {len(sims[min(sims)]['keys'])} frames")

        # identical initial population everywhere, within the same subject
        diverse = [s["name"] for s in sims.values() if initial_positions(s) != ref]
        checked["initial comparisons"] += len(sims)
        if diverse:
            problems.append(f"subject {i}: initial population differs in {len(diverse)} "
                            f"simulations (e.g. {diverse[:3]})")
        else:
            print(f"    initial population identical across all contexts and all replicates")

        # different trajectories across contexts (same replicate).
        #
        # A model that dies everywhere necessarily has the same trajectory in
        # all contexts, and this is not a defect: it is exactly what the
        # offline filtering must discard (std = 0 < threshold). It must therefore
        # be distinguished from an ALIVE model whose trajectories do not respond
        # to the protocol, which would be a real problem.
        per_ctx = {c: trajectory(sims[(c, 0)]) for c in a.contexts if (c, 0) in sims}
        distinte = len(set(per_ctx.values()))
        vivo = any(t[-1] > 0 for t in per_ctx.values())
        checked["context comparisons"] += len(per_ctx)
        if not vivo:
            degeneri.append(i)
            print(f"    DEGENERATE: zero live cells at final t in all sampled "
                  f"contexts -- the filtering will discard it")
        elif distinte == 1 and len(per_ctx) > 1:
            problems.append(f"subject {i}: alive but IDENTICAL trajectory on the {len(per_ctx)} "
                            f"sampled contexts -- the protocol has no effect")
        else:
            print(f"    distinct trajectories across contexts: {distinte}/{len(per_ctx)}")

        # different trajectories across replicates (same context)
        c0 = a.contexts[0]
        per_rep = {r: trajectory(sims[(c0, r)]) for r in range(a.replicates) if (c0, r) in sims}
        checked["replicate comparisons"] += len(per_rep)
        if len(per_rep) > 1:
            n = len(set(per_rep.values()))
            if n == 1 and any(t[-1] > 0 for t in per_rep.values()):
                problems.append(f"subject {i} context {c0}: identical trajectory on all "
                                f"replicates -- no stochastic variability")
            elif n == 1:
                print(f"    identical replicates, but the model is degenerate (all dead)")
            else:
                print(f"    distinct trajectories across replicates: {n}/{len(per_rep)}")
            print(f"    alive at final t per replicate: "
                  f"{[per_rep[r][-1] for r in sorted(per_rep)]}")

    # different initial population across subjects
    if len(a.subjects) > 1:
        firsts = {}
        for i in a.subjects:
            s = load(a.result_dir, i, a.contexts[0], 0)
            if s is not None:
                firsts[i] = initial_positions(s)
        checked["subject comparisons"] += len(firsts)
        coppie_uguali = [(i, j) for i in firsts for j in firsts if i < j and firsts[i] == firsts[j]]
        print()
        if coppie_uguali:
            problems.append(f"subjects with IDENTICAL initial population: {coppie_uguali}")
        else:
            print(f"initial population different across all {len(firsts)} subjects "
                  f"({[len(v) for v in firsts.values()]} cells)")

    print(f"\nchecks performed: {dict(checked)}")
    if degeneri:
        print(f"degenerate models (dead everywhere): {len(degeneri)}/{len(a.subjects)} -> {degeneri}")
    if problems:
        print(f"\nPROBLEMS: {len(problems)}")
        for p in problems[:20]:
            print(f"  - {p}")
        return 1
    print("\nALL CONSISTENT: initial populations identical within the subject and different across subjects, "
          "distinct trajectories across contexts and across replicates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
