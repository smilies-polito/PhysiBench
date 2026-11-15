#!/usr/bin/env python3
"""
reproducibility_test.py
-----------------------
Verifica di riproducibilita' del clustering (change level1-campaign-hoad-capped).

Esegue DUE volte, in cartelle temporanee separate, la catena
  livello 1: campagna (clustering_campaign.run_campaign) fermata dopo lo stesso
             numero di chunk per famiglia -> regola di Hoad a blocchi con tetto,
             filtro zeri, energy distance
  fase 1:    selezione a batch con max-min rigiocata sui dati (clustering_phase1) -> parents.json
  fase 2:    campagna sui mutanti dei genitori (clustering_level2_campaign), che si ferma da sola
             per f o al tetto, poi level2-check
  pool finale + report fra rami
con un simulatore FINTO (nessun binario C++: i conteggi dipendono dal contenuto
del modello, dal protocollo e dal seed della ripetizione; circa un modello su
quattro muore subito ovunque, per esercitare il filtro zeri) e un "HPC" locale
(clustering_hpc.LocalRemote), su una configurazione ridotta. Controlla che:
  - le due esecuzioni siano identiche: candidati, modelli, conteggi, stati, E, D,
    selezioni di fase 1 e 2, pool (non i file della campagna con orari o che
    dipendono dall'ordine in cui finiscono i chunk);
  - la struttura sia quella attesa: chunk con i parametri della regola, ogni
    candidato completo fra 4 e 15 ripetizioni, cap_reached solo a 15, candidati
    tolti dal filtro non nel clustering, seed distinti e in [0, 2^31 - 1];
  - cambiando REPLICATE_SEED i conteggi cambino (il test sa fallire).
Niente viene scritto fuori dalle cartelle temporanee.
"""

import argparse
import filecmp
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile

import yaml

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SCRIPT_DIR)

import clustering_campaign as ccamp
import clustering_hpc as ch
import clustering_level2_campaign as cl2
import clustering_phase1 as cph
import clustering_pipeline as cp
import replicate_rule as rr


def fake_simulator(spec, p, seed, job_dir):
    """Conteggi deterministici: dinamica dal contenuto del modello e dal protocollo, rumore dal seed.
    Circa un modello su quattro muore subito in tutti i protocolli (filtro zeri)."""
    chunk_dir = os.path.dirname(os.path.dirname(job_dir))
    with open(os.path.join(chunk_dir, "model_pool", spec["family"], spec["model"] + ".bnd"), "rb") as f:
        content = f.read()
    if int(hashlib.sha256(content).hexdigest()[:12], 16) % 4 == 0:
        return "ok", None, [100] + [0] * 36
    h = int(hashlib.sha256(content + str(p).encode()).hexdigest()[:12], 16)
    g = random.Random(h)
    growth, noise = g.uniform(-0.06, 0.06), g.uniform(0.01, 0.08)
    n = random.Random(seed * 1000 + p)
    c, out = 100.0, [100]
    for _ in range(36):
        c = max(0.0, c * (1 + growth + n.gauss(0, noise)))
        out.append(int(round(c)))
    return "ok", None, out


def write_config(real_config, root, overrides):
    with open(real_config) as f:
        c = yaml.safe_load(f)
    tasks = os.path.dirname(os.path.dirname(os.path.abspath(real_config)))
    for key in ("source_boolean_models_dir", "online_protocols_file"):
        c[key] = os.path.normpath(os.path.join(tasks, c[key]))
    c["clustering_output_dir"] = os.path.join(root, "output", "clustering")
    c["clustered_pool_dir"] = os.path.join(root, "data", "clustered_pool")
    c.update(overrides)
    os.makedirs(os.path.join(root, "tasks", "config"), exist_ok=True)
    path = os.path.join(root, "tasks", "config", "config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(c, f)
    return path


def run_pipeline(root, real_config, overrides, families, levels=2, level1_chunks=2):
    cfg = cp.Cfg(write_config(real_config, root, overrides))
    remote = ch.LocalRemote(os.path.join(root, "hpc"), fake_simulator, workers=6)
    cfg.c["local_pool_poll_interval"] = 0.05
    ccamp.run_campaign(cfg, families, remote, poll_interval=0.05, log=lambda *a: None,
                       stop_after_chunks=level1_chunks)
    if levels < 2:
        return cfg
    # fase 1 rigiocata sui dati della campagna, poi la campagna della fase 2 fino allo stop automatico
    parents = cph.run_phase1(cfg, log=lambda *a: None)
    cp.level1_report(cfg)
    cl2.run_level2_campaign(cfg, remote, poll_interval=0.05, log=lambda *a: None)
    interfaces = [p["interface"] for p in parents]
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg


# file della campagna con orari o che dipendono dall'ordine in cui finiscono i chunk
CAMPAIGN_LOGS = ("campaign.json", "STATUS.md", "report.jsonl", "report.json", "parents.json", "stopped.json",
                 "checks.jsonl", "kept_snapshot.json")


def _normalised(path, root):
    with open(path, "rb") as f:
        return f.read().replace(root.encode(), b"<ROOT>")


def compare_trees(a_root, b_root, sub):
    """Ritorna la lista dei file diversi (contenuto, con i percorsi radice normalizzati)."""
    a, b = os.path.join(a_root, sub), os.path.join(b_root, sub)
    diffs, n = [], 0
    for dirpath, _, files in os.walk(a):
        if "/chunks" in dirpath:            # payload e tar dei chunk: copie di lavoro
            continue
        for fname in files:
            pa = os.path.join(dirpath, fname)
            rel = os.path.relpath(pa, a)
            pb = os.path.join(b, rel)
            n += 1
            if fname == "timing.json":      # tempi di esecuzione: diversi per natura
                continue
            if fname in CAMPAIGN_LOGS and os.path.basename(dirpath) != "sim":
                continue
            if not os.path.isfile(pb):
                diffs.append(rel)
                continue
            ra, rb = _normalised(pa, a_root), _normalised(pb, b_root)
            if fname.endswith(".jsonl"):
                # una riga per simulazione, scritte nell'ordine in cui finiscono
                # (diverso fra esecuzioni con piu' worker): conta l'insieme delle righe
                ra, rb = sorted(ra.splitlines()), sorted(rb.splitlines())
            if ra != rb:
                diffs.append(rel)
    return n, diffs


def check_structure(root):
    """Problemi strutturali di una run (lista vuota se tutto torna)."""
    problems, n_chunks, n_done, n_removed = [], 0, 0, 0
    out = os.path.join(root, "output")
    clustered = set()
    for dirpath, _, files in os.walk(out):
        if os.path.basename(dirpath) == "sim" and "ids.json" in files:
            with open(os.path.join(dirpath, "ids.json")) as f:
                clustered |= {(dirpath, i) for i in json.load(f)}
    for dirpath, _, files in os.walk(out):
        if "chunk.json" in files and "/chunks" in dirpath:
            n_chunks += 1
            with open(os.path.join(dirpath, "chunk.json")) as f:
                c = json.load(f)
            if "rule" not in c or "replicates" in c:
                problems.append(f"{dirpath}/chunk.json: rule={'rule' in c}, replicates={c.get('replicates')}")
        if os.path.basename(dirpath) == "state" and "/chunks" not in dirpath:
            sim = os.path.dirname(dirpath)
            for fname in files:
                with open(os.path.join(dirpath, fname)) as f:
                    st = json.load(f)
                if st["status"] == "removed":
                    n_removed += 1
                    if (sim, st["id"]) in clustered:
                        problems.append(f"{st['id']}: removed but clustered")
                    continue
                if st["status"] != "done":
                    continue
                n_done += 1
                n = st["replicates"]
                with open(os.path.join(sim, "counts", st["id"] + ".jsonl")) as f:
                    recs = [json.loads(line) for line in f]
                keys = {(x["r"], x["p"]) for x in recs}
                seeds = {x["r"]: x["seed"] for x in recs}
                if not 4 <= n <= 15:
                    problems.append(f"{st['id']}: {n} replicates")
                if st.get("cap_reached") and n != 15:
                    problems.append(f"{st['id']}: cap_reached with {n} replicates")
                if keys != {(r, p) for r in range(1, n + 1) for p in range(rr.N_PROTOCOLS)}:
                    problems.append(f"{st['id']}: {len(keys)} simulations, expected {n * rr.N_PROTOCOLS}")
                if len(set(seeds.values())) != n or not all(0 <= v <= rr.SEED_MAX for v in seeds.values()):
                    problems.append(f"{st['id']}: seeds {seeds}")
    if n_chunks == 0 or n_done == 0 or n_removed == 0:
        problems.append(f"nothing checked ({n_chunks} chunks, {n_done} complete, {n_removed} removed candidates)")
    return problems, n_chunks, n_done, n_removed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(SCRIPT_DIR, "..", "..", "config", "config.yaml"))
    ap.add_argument("--families", nargs="+", default=["cell_cycle", "tnf_cell_fate"])
    ap.add_argument("--keep", action="store_true", help="non cancellare le cartelle temporanee")
    args = ap.parse_args()
    # configurazione ridotta: livello 1 = 2 chunk da 8 candidati per famiglia; fase 1 N 3, B 4, M 16;
    # fase 2 N 2, B 4, M 12 a chunk da 4 mutanti
    small = {"CLUSTERING_M_FACTOR": 2, "clustering_candidates_per_chunk": 8, "CLUSTERING_CAMPAIGN_MAX_CHUNKS": 3,
             "CLUSTERING_TOTAL_MAX_CHUNKS": 3, "clustering_level2_candidates_per_chunk": 4,
             "CLUSTERING_PHASE1": {"N": 3, "B": 4, "M": 16}, "CLUSTERING_PHASE2": {"N": 2, "B": 4, "M": 12}}
    small["CLUSTERING_FAMILIES"] = list(args.families)
    tmp = tempfile.mkdtemp(prefix="physibench_repro_")
    ok = True
    try:
        roots = [os.path.join(tmp, "run1"), os.path.join(tmp, "run2")]
        for r in roots:
            print(f"=== run in {r}")
            run_pipeline(r, args.config, small, args.families)
        problems, n_chunks, n_done, n_removed = check_structure(roots[0])
        print(f"structure: {n_chunks} chunks, {n_done} complete candidates, {n_removed} removed, "
              f"{len(problems)} problems")
        for pr in problems[:20]:
            print("   PROBLEM", pr)
        ok &= not problems
        for sub in ("output", "data"):
            n, diffs = compare_trees(roots[0], roots[1], sub)
            print(f"{sub}: {n} files compared, {len(diffs)} different")
            for d in diffs[:20]:
                print("   DIFF", d)
            ok &= not diffs
        # il test deve saper fallire: con un altro REPLICATE_SEED i conteggi cambiano
        r3 = os.path.join(tmp, "run3")
        run_pipeline(r3, args.config, dict(small, REPLICATE_SEED=small.get("REPLICATE_SEED", 47) + 1),
                     args.families[:1], levels=1)
        n, diffs = compare_trees(roots[0], r3, os.path.join("output", "clustering", "level1", args.families[0], "sim", "counts"))
        changed = len(diffs) == n and n > 0
        print(f"REPLICATE_SEED + 1: {len(diffs)}/{n} count files differ -> {'OK' if changed else 'FAIL'}")
        ok &= changed
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print("REPRODUCIBLE" if ok else "NOT REPRODUCIBLE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
