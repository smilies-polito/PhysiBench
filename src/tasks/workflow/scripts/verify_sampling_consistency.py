#!/usr/bin/env python3
"""
Verifica che le simulazioni del filtraggio differiscano dove devono differire e
coincidano dove devono coincidere.

Cosa deve valere, per costruzione della pipeline:

  - stesso soggetto, contesti diversi   -> STESSA popolazione iniziale
        (InitialPosition dipende dal modello, non dal protocollo)
  - stesso soggetto e contesto, repliche diverse -> STESSA popolazione iniziale
        (le repliche cambiano il seed del simulatore, non le condizioni iniziali)
  - soggetti diversi                    -> popolazione iniziale DIVERSA
        (ogni modello ha la propria InitialPosition, derivata dalla sua identita')
  - contesti diversi                    -> traiettorie diverse
        (altrimenti il protocollo non ha effetto e il filtraggio non discrimina)
  - repliche diverse                    -> traiettorie diverse
        (altrimenti non c'e' variabilita' stocastica da stimare)

Un fallimento qui invalida il filtraggio, la selezione dei 60 e il riuso dei 215
nel dataset: sono tutte cose che assumono queste proprieta'.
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
                   help="output/sampling/results: le simulazioni si leggono dallo store accanto, "
                        "output/sampling/store (change offline-compact-chunk-storage)")
    p.add_argument("--subjects", type=int, nargs="+", required=True,
                   help="indici dei soggetti da controllare")
    p.add_argument("--contexts", type=int, nargs="+",
                   default=[0, 7, 23, 51, 88, 107, 133, 160, 190, 214],
                   help="contesti da campionare (sparsi, non consecutivi: contesti "
                        "vicini nella griglia possono avere parametri simili e dare "
                        "traiettorie identiche per caso)")
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--expected-frames", type=int, default=37)
    return p.parse_args()


_CACHE = {}


def preload(result_dir, subjects, contexts, replicates):
    """Legge dallo store, in una passata, le simulazioni che servono al controllo."""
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
                    problems.append(f"soggetto {i}: manca contesto {c} replica {r}")
                else:
                    sims[(c, r)] = s

        if not sims:
            problems.append(f"soggetto {i}: nessuna simulazione trovata")
            continue

        # frame attesi
        for (c, r), s in sims.items():
            checked["simulazioni"] += 1
            if len(s["keys"]) != a.expected_frames:
                problems.append(f"{s['name']}: {len(s['keys'])} frame invece di {a.expected_frames}")

        ref = initial_positions(sims[min(sims)])
        print(f"\n=== soggetto {i}: {len(sims)} simulazioni, "
              f"{len(ref)} cellule iniziali, {len(sims[min(sims)]['keys'])} frame")

        # iniziale identica ovunque, dentro lo stesso soggetto
        diverse = [s["name"] for s in sims.values() if initial_positions(s) != ref]
        checked["confronti iniziali"] += len(sims)
        if diverse:
            problems.append(f"soggetto {i}: popolazione iniziale diversa in {len(diverse)} "
                            f"simulazioni (es. {diverse[:3]})")
        else:
            print(f"    iniziale identica su tutti i contesti e tutte le repliche")

        # traiettorie diverse fra contesti (stessa replica).
        #
        # Un modello che muore ovunque ha per forza la stessa traiettoria in
        # tutti i contesti, e non e' un difetto: e' esattamente cio' che il
        # filtraggio offline deve scartare (std = 0 < soglia). Va quindi
        # distinto da un modello VIVO le cui traiettorie non rispondono al
        # protocollo, che invece sarebbe un problema vero.
        per_ctx = {c: trajectory(sims[(c, 0)]) for c in a.contexts if (c, 0) in sims}
        distinte = len(set(per_ctx.values()))
        vivo = any(t[-1] > 0 for t in per_ctx.values())
        checked["confronti contesti"] += len(per_ctx)
        if not vivo:
            degeneri.append(i)
            print(f"    DEGENERE: zero cellule vive a t finale in tutti i contesti "
                  f"campionati -- il filtraggio lo scartera'")
        elif distinte == 1 and len(per_ctx) > 1:
            problems.append(f"soggetto {i}: vivo ma traiettoria IDENTICA sui {len(per_ctx)} "
                            f"contesti campionati -- il protocollo non ha effetto")
        else:
            print(f"    traiettorie distinte fra contesti: {distinte}/{len(per_ctx)}")

        # traiettorie diverse fra repliche (stesso contesto)
        c0 = a.contexts[0]
        per_rep = {r: trajectory(sims[(c0, r)]) for r in range(a.replicates) if (c0, r) in sims}
        checked["confronti repliche"] += len(per_rep)
        if len(per_rep) > 1:
            n = len(set(per_rep.values()))
            if n == 1 and any(t[-1] > 0 for t in per_rep.values()):
                problems.append(f"soggetto {i} contesto {c0}: traiettoria identica su tutte "
                                f"le repliche -- nessuna variabilita' stocastica")
            elif n == 1:
                print(f"    repliche identiche, ma il modello e' degenere (tutto morto)")
            else:
                print(f"    traiettorie distinte fra repliche: {n}/{len(per_rep)}")
            print(f"    vive a t finale per replica: "
                  f"{[per_rep[r][-1] for r in sorted(per_rep)]}")

    # iniziale diversa fra soggetti
    if len(a.subjects) > 1:
        firsts = {}
        for i in a.subjects:
            s = load(a.result_dir, i, a.contexts[0], 0)
            if s is not None:
                firsts[i] = initial_positions(s)
        checked["confronti soggetti"] += len(firsts)
        coppie_uguali = [(i, j) for i in firsts for j in firsts if i < j and firsts[i] == firsts[j]]
        print()
        if coppie_uguali:
            problems.append(f"soggetti con popolazione iniziale IDENTICA: {coppie_uguali}")
        else:
            print(f"popolazione iniziale diversa fra tutti i {len(firsts)} soggetti "
                  f"({[len(v) for v in firsts.values()]} cellule)")

    print(f"\ncontrolli eseguiti: {dict(checked)}")
    if degeneri:
        print(f"modelli degeneri (morti ovunque): {len(degeneri)}/{len(a.subjects)} -> {degeneri}")
    if problems:
        print(f"\nPROBLEMI: {len(problems)}")
        for p in problems[:20]:
            print(f"  - {p}")
        return 1
    print("\nTUTTO COERENTE: iniziali identiche dentro il soggetto e diverse fra soggetti, "
          "traiettorie distinte fra contesti e fra repliche.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
