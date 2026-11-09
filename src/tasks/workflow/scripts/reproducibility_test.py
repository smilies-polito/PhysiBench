#!/usr/bin/env python3
"""
reproducibility_test.py
-----------------------
Verifica di riproducibilita' del clustering a due livelli (change
three-replicates-kcenter-clustering; sostituisce il test degli stadi rimossi
base_pool/pool).

Esegue DUE volte, in cartelle temporanee separate, l'intera catena
  candidati interfaccia -> R ripetizioni fisse -> firma media, D, k-center (livello 1)
  candidati mutanti     -> R ripetizioni fisse -> firma media, D, k-center (livello 2)
  pool finale + report fra rami
con un simulatore FINTO (nessun binario C++: i conteggi dipendono dal
contenuto del modello, dal protocollo e dal seed della ripetizione) e un "HPC"
locale (clustering_hpc.LocalRemote), su una versione ridotta della
configurazione (meno candidati, quota del livello 2 piccola). Controlla che:
  - le due esecuzioni siano identiche: candidati, modelli, conteggi, numero di
    ripetizioni, D, centri, medoidi, pool;
  - la struttura sia quella attesa: chunk con R e senza parametri della vecchia
    regola, R x 48 simulazioni per ogni candidato completo, seed in [0, 2^31 - 1]
    e distinti dentro ogni candidato;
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

import clustering_hpc as ch
import clustering_pipeline as cp
import replicate_rule as rr


def fake_simulator(spec, p, seed, job_dir):
    """Conteggi deterministici: dinamica dal contenuto del modello e dal protocollo, rumore dal seed."""
    chunk_dir = os.path.dirname(os.path.dirname(job_dir))
    with open(os.path.join(chunk_dir, "model_pool", spec["family"], spec["model"] + ".bnd"), "rb") as f:
        h = int(hashlib.sha256(f.read() + str(p).encode()).hexdigest()[:12], 16)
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


def run_pipeline(root, real_config, overrides, families, levels=2):
    cfg = cp.Cfg(write_config(real_config, root, overrides))
    remote = ch.LocalRemote(os.path.join(root, "hpc"), fake_simulator, workers=6)
    cfg.c["local_pool_poll_interval"] = 0.05
    quiet_print = print
    for fam in families:
        cp.interface_candidates(cfg, fam)
        cp.interface_simulation(cfg, fam, remote=remote)
        cp.interface_selection(cfg, fam)
    if levels < 2:
        return cfg
    cp.level1_report(cfg, families)
    interfaces = []
    for fam in families:
        with open(os.path.join(cp.l1_dir(cfg, fam), "kept.json")) as f:
            interfaces += json.load(f)["kept"]
    for itf in interfaces:
        cp.mutant_candidates(cfg, itf)
        cp.mutant_simulation(cfg, itf, remote=remote)
        cp.mutant_selection(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    del quiet_print
    return cfg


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


def check_structure(root, R):
    """Problemi strutturali di una run (lista vuota se tutto torna)."""
    problems, n_chunks, n_done = [], 0, 0
    out = os.path.join(root, "output")
    for dirpath, _, files in os.walk(out):
        if "chunk.json" in files and "/chunks" in dirpath:
            n_chunks += 1
            with open(os.path.join(dirpath, "chunk.json")) as f:
                c = json.load(f)
            if c.get("replicates") != R or "rule" in c:
                problems.append(f"{dirpath}/chunk.json: replicates={c.get('replicates')}, rule={'rule' in c}")
        if os.path.basename(dirpath) == "state" and "/chunks" not in dirpath:
            for fname in files:
                with open(os.path.join(dirpath, fname)) as f:
                    st = json.load(f)
                if st["status"] != "done":
                    continue
                n_done += 1
                with open(os.path.join(os.path.dirname(dirpath), "counts", st["id"] + ".jsonl")) as f:
                    recs = [json.loads(line) for line in f]
                keys = {(x["r"], x["p"]) for x in recs}
                seeds = {x["r"]: x["seed"] for x in recs}
                if keys != {(r, p) for r in range(1, R + 1) for p in range(rr.N_PROTOCOLS)}:
                    problems.append(f"{st['id']}: {len(keys)} simulations, expected {R * rr.N_PROTOCOLS}")
                if len(set(seeds.values())) != R or not all(0 <= v <= rr.SEED_MAX for v in seeds.values()):
                    problems.append(f"{st['id']}: seeds {seeds}")
    if n_chunks == 0 or n_done == 0:
        problems.append(f"nothing checked ({n_chunks} chunks, {n_done} complete candidates)")
    return problems, n_chunks, n_done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(SCRIPT_DIR, "..", "..", "config", "config.yaml"))
    ap.add_argument("--families", nargs="+", default=["cell_cycle", "tnf_cell_fate"])
    ap.add_argument("--keep", action="store_true", help="non cancellare le cartelle temporanee")
    args = ap.parse_args()
    # configurazione ridotta: 24 interfacce candidate per famiglia (k = 12), quota del livello 2 = 2 (M = 4)
    small = {"CLUSTERING_M_FACTOR": 2, "target_number_of_models": 134, "clustering_candidates_per_chunk": 6,
             "clustering_max_inflight_chunks": 3}
    tmp = tempfile.mkdtemp(prefix="physibench_repro_")
    ok = True
    try:
        roots = [os.path.join(tmp, "run1"), os.path.join(tmp, "run2")]
        for r in roots:
            print(f"=== run in {r}")
            run_pipeline(r, args.config, small, args.families)
        R = int(yaml.safe_load(open(args.config))["CLUSTERING_REPLICATES"])
        problems, n_chunks, n_done = check_structure(roots[0], R)
        print(f"structure: {n_chunks} chunks, {n_done} complete candidates, {len(problems)} problems")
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
