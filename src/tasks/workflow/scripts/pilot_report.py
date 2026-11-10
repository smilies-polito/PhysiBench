"""
pilot_report.py
---------------
Report offline del pilota della campagna di livello 1 (change level1-campaign-hoad-capped,
spec hpc-execution/level1-campaign "Pilot mode"). Solo per uso interno, non va nel paper.

Il pilota da' a ogni candidato del campione 15 ripetizioni, senza regola e senza filtro.
I seed dipendono solo da (candidato, ripetizione) e la regola decide dopo la ripetizione n
guardando solo le ripetizioni 1..n: rigiocare filtro e regola sulle prime n delle 15 da'
quindi ESATTAMENTE quello che la campagna avrebbe fatto con quella precisione e.

  cd src/tasks && python workflow/scripts/pilot_report.py --config config/config.yaml

Scrive output/clustering/level1_pilot/pilot_report.json e pilot_report.md (in italiano).
"""

import argparse
import json
import os
import statistics
import sys

import clustering_pipeline as cp
import replicate_rule as rr
from clustering_chunk_worker import load_counts

E_GRID = (0.10, 0.15, 0.20)


def replay(sim_dir, ids, params, zero_threshold):
    """{id: {"status", "replicates", "N", "cap_reached", "zero_fraction"}} rigiocando filtro e regola."""
    out = {}
    for cid in ids:
        counts = load_counts(os.path.join(sim_dir, "counts", cid + ".jsonl"))
        cap = params["cap"]
        mats = [[counts[(r, p)]["counts"] for p in range(rr.N_PROTOCOLS)] for r in range(1, cap + 1)]
        frac = rr.zero_fraction(mats[:params["block"]])
        if frac >= zero_threshold:
            out[cid] = {"status": "removed", "replicates": params["block"], "N": None, "cap_reached": False,
                        "zero_fraction": frac}
            continue
        rows = [rr.signature(m) for m in mats]
        rule = rr.run_rule(rows, **params)
        out[cid] = {"status": "done", "replicates": rule.n, "N": rule.N, "cap_reached": bool(rule.cap_reached),
                    "zero_fraction": frac}
    return out


def pilot_ids(sim_dir):
    ids = []
    sdir = os.path.join(sim_dir, "state")
    for f in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
        with open(os.path.join(sdir, f)) as fh:
            st = json.load(fh)
        if st["status"] == "done" and st.get("pilot") and st["replicates"] == st["rule"]["cap"]:
            ids.append(st["id"])
    return ids


def summarise(res):
    done = [v for v in res.values() if v["status"] == "done"]
    stopped = [v for v in done if not v["cap_reached"]]
    totals = [v["replicates"] for v in done]
    return {"candidates": len(res), "removed_zero_signature": len(res) - len(done),
            "stopped_before_cap": len(stopped), "cap_reached": len(done) - len(stopped),
            "share_stopped_before_cap": len(stopped) / len(done) if done else None,
            "replicates_distribution": {str(r): totals.count(r) for r in sorted(set(totals))},
            "replicates_median": statistics.median(totals) if totals else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = cp.Cfg(args.config)
    root = os.path.join(cfg.out, "level1_pilot")
    base = cp.rule_params(cfg)
    zero = float(cfg["CLUSTERING_ZERO_FRACTION"])
    report = {"rule": base, "zero_fraction": zero, "families": {}}
    md = ["# Pilota della campagna di livello 1 (uso interno)", "",
          f"Regola: primo controllo a {base['first_check']}, blocchi da {base['block']}, conferma di "
          f"{base['lookahead']}, tetto {base['cap']}; filtro zeri {zero:.0%}.", ""]
    for fam in sorted(os.listdir(root)):
        sim = os.path.join(root, fam, "sim")
        if not os.path.isdir(sim):
            continue
        ids = pilot_ids(sim)
        report["families"][fam] = {}
        md += [f"## {fam} ({len(ids)} candidati con 15 ripetizioni)", "",
               "| e | tolti dal filtro | fermati prima di 15 | al tetto | quota fermati | mediana ripetizioni |",
               "|---|---|---|---|---|---|"]
        for e in E_GRID:
            s = summarise(replay(sim, ids, dict(base, e=e), zero))
            report["families"][fam][str(e)] = s
            share = "-" if s["share_stopped_before_cap"] is None else f"{s['share_stopped_before_cap']:.0%}"
            md.append(f"| {e:.0%} | {s['removed_zero_signature']} | {s['stopped_before_cap']} | {s['cap_reached']} | "
                      f"{share} | {s['replicates_median']} |")
        md.append("")
    with open(os.path.join(root, "pilot_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(root, "pilot_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
