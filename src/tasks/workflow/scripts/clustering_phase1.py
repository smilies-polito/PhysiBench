"""
clustering_phase1.py
--------------------
Fase 1 della selezione a batch (change budget-batch-maxmin-selection, spec
signature-clustering "Phase 1 is replayed on the existing level-1 data"). Nessuna
nuova simulazione: per ogni famiglia di CLUSTERING_FAMILIES si prendono i candidati
EFFETTIVI (completi) gia' simulati dalla campagna di livello 1, in ordine di
estrazione, e si applica la regola a batch (clustering_selection.batch_maxmin) con
CLUSTERING_PHASE1 = {N, B, M} e CLUSTERING_STOP_F. Il risultato e' quello che la
regola avrebbe dato se fosse stata usata durante la campagna.

Le famiglie con al piu' NUM_GENERICS_BY_FAMILY interfacce valide (macrophage,
tnf_cell_fate) non si selezionano: si tengono tutte le interfacce complete.

Scrive:
  level1/<famiglia>/phase1.json   controlli, scelte, riferimento casuale, provenienza
  parents.json                    i genitori della fase 2 (tutte le famiglie)
Non tocca nulla sotto level1/<famiglia>/sim/. Rifiuta di sovrascrivere senza --force.

  cd src/tasks && python workflow/scripts/clustering_phase1.py --config config/config.yaml
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import re

import numpy as np

import clustering_candidates as cc
import clustering_pipeline as cp
import clustering_selection as cs


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _draw_index(cid):
    return int(re.search(r"__I(\d+)$", cid).group(1))


def _states(sim):
    out = {}
    for p in glob.glob(os.path.join(sim, "state", "*.json")):
        with open(p) as f:
            s = json.load(f)
        out[s["id"]] = s
    return out


def _write_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def family_phase1(cfg, family, l1_root, params, stop_f, base_seed, base_draws):
    """Selezione di fase 1 di una famiglia (dict pronto per phase1.json)."""
    sim = os.path.join(l1_root, family, "sim")
    states = _states(sim)
    n_valid = cc.InterfaceSpace(cc.load_reference(cfg.ref, family)).count_valid()
    take_all = n_valid <= cfg.k1
    effective = sorted((c for c, s in states.items() if s["status"] == "done"), key=_draw_index)
    rec = {"family": family, "n_valid": n_valid, "take_all": take_all, "params": params,
           "stop_f": stop_f, "n_effective_available": len(effective)}
    if take_all:
        rec.update({"state": "take_all", "kept": effective})
        return rec
    with open(os.path.join(sim, "ids.json")) as f:
        ids = json.load(f)
    if ids != effective:
        raise RuntimeError(f"{family}: ids.json does not match the complete candidates in state/ "
                           f"({len(ids)} vs {len(effective)}): rerun the level-1 selection first")
    D = np.load(os.path.join(sim, "D.npy"))
    res = cs.batch_maxmin(D, params["N"], params["B"], params["M"], stop_f)
    to_ids = lambda rows: [ids[i] for i in rows]
    checks = [dict(c, picks=to_ids(c["picks"])) for c in res["checks"]]
    rec.update({"state": res["state"], "checks": checks, "n_effective_used": res["n_used"],
                "D_sha256": _sha256(os.path.join(sim, "D.npy"))})
    if res["final"] is None:          # dati finiti prima dello stop: nessun genitore
        rec["kept"] = []
        return rec
    used = ids[:res["n_used"]]
    last = _draw_index(used[-1])
    drawn = [c for c in states if _draw_index(c) <= last]
    reps = [states[c]["replicates"] for c in used]
    fin = res["final"]
    rec.update({
        "kept": to_ids(fin["picks"]), "r": fin["r"], "cover": fin["cover"],
        "n_drawn_used": len(drawn),
        "drawn_status": {s: sum(states[c]["status"] == s for c in drawn) for s in ("done", "removed", "discarded")},
        "replicates": {str(r): reps.count(r) for r in sorted(set(reps))},
        "inspect_first": to_ids(fin["picks"]),
        "random_baseline": cs.random_min_distance(D[:res["n_used"], :res["n_used"]], params["N"],
                                                  base_draws, base_seed),
    })
    return rec


def run_phase1(cfg, out_root=None, force=False, log=print):
    """Fase 1 per tutte le famiglie di CLUSTERING_FAMILIES; scrive phase1.json e parents.json.
    Restituisce la lista dei genitori."""
    l1_root = os.path.join(cfg.out, "level1")
    out_root = out_root or cfg.out
    params = {k: int(v) for k, v in cfg["CLUSTERING_PHASE1"].items()}
    stop_f = float(cfg["CLUSTERING_STOP_F"])
    seed, draws = int(cfg["CLUSTERING_RANDOM_BASELINE_SEED"]), int(cfg["CLUSTERING_RANDOM_BASELINE_DRAWS"])
    parents_path = os.path.join(out_root, "parents.json")
    if os.path.exists(parents_path) and not force:
        raise SystemExit(f"{parents_path} exists: use --force to overwrite it")
    parents, fams = [], {}
    for family in cfg["CLUSTERING_FAMILIES"]:
        rec = family_phase1(cfg, family, l1_root, params, stop_f, seed, draws)
        d = os.path.join(out_root, "level1", family)
        os.makedirs(d, exist_ok=True)
        _write_json(os.path.join(d, "phase1.json"), rec)
        fams[family] = {"state": rec["state"], "kept": len(rec["kept"]), "n_effective_used": rec.get("n_effective_used"),
                        "r": rec.get("r"), "D_sha256": rec.get("D_sha256")}
        parents += [{"interface": c, "family": family, "position": i} for i, c in enumerate(rec["kept"])]
        log(f"[phase1] {family}: {rec['state']}, kept {len(rec['kept'])}"
            + (f", stop at {rec['n_effective_used']} effective, f per check "
               f"{[str(c['n_far']) + '/' + str(c['n_batch']) for c in rec['checks']]}, r {rec['r']:.3f}"
               if rec.get("r") is not None else ""))
    _write_json(parents_path, {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                               "params": params, "stop_f": stop_f, "families": fams, "parents": parents})
    log(f"[phase1] {len(parents)} parents -> {parents_path}")
    return parents


def main():
    ap = argparse.ArgumentParser(description="Fase 1 della selezione a batch, rigiocata sui dati del livello 1")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", help="cartella di output al posto di clustering_output_dir (per le prove)")
    ap.add_argument("--force", action="store_true", help="sovrascrive phase1.json e parents.json")
    args = ap.parse_args()
    run_phase1(cp.Cfg(args.config), args.out_root, args.force)


if __name__ == "__main__":
    main()
