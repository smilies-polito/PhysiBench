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
import time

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


def _level2_chunks(cfg):
    """{nome del chunk: record} di tutte le interfacce della fase 2 (chunks.json su disco)."""
    out = {}
    for itf in os.listdir(os.path.join(cfg.out, "level2")):
        p = os.path.join(cfg.out, "level2", itf, "sim", "chunks", "chunks.json")
        if os.path.isfile(p):
            with open(p) as f:
                out.update(json.load(f))
    return out


def run_two_accounts(root, real_config, overrides, families, caps=(1, 2)):
    """Fase 2 su DUE account HPC finti (change two-hpc-accounts-level2), stessi seed della run a un
    account. Tre avvii della campagna, come tre riavvii veri:
      a) solo l'account di default (tetto caps[0]), interrotto presto; poi si toglie il campo
         account da chunks.json (record scritti prima del change, alcuni in volo);
      b) due account, tetti `caps`; il primo invio di ogni chunk sul secondo account si ferma a meta'
         (parziale); interrotto;
      c) due account con il secondo a max_chunks 0, fino alla fine.
    Ritorna (cfg, problemi)."""
    cfg = run_pipeline(root, real_config, overrides, families, levels=1)
    interfaces = [p["interface"] for p in cph.run_phase1(cfg, log=lambda *a: None)]
    cp.level1_report(cfg)
    default = cp.default_account_name(cfg)
    a = ch.LocalRemote(os.path.join(root, "hpc_a"), fake_simulator, workers=6)
    b = ch.LocalRemote(os.path.join(root, "hpc_b"), fake_simulator, workers=6)
    problems, submitted, peaks = [], [], {default: 0, "extra": 0}
    log = lambda *m: submitted.append(" ".join(str(x) for x in m))
    phase = {"now": "a"}

    def checking_sleep(t):
        """A ogni giro: chunk in volo per account contro il tetto (in c l'extra ha 0 ma finisce i suoi)."""
        for acc, cap in ((default, caps[0]), ("extra", caps[1])):
            n = ccamp.open_chunks_on_disk(cfg.out, acc, default)
            peaks[acc] = max(peaks[acc], n)
            if n > cap:
                problems.append(f"phase {phase['now']}: {n} chunks in flight on {acc}, cap {cap}")
        time.sleep(t)

    # a) un account, interrotto; poi record "vecchi" senza campo account
    cl2.run_level2_campaign(cfg, {default: {"remote": a, "cap": caps[0]}}, poll_interval=0.05, log=log,
                            sleep=checking_sleep, max_polls=1)
    legacy = {}
    for itf in os.listdir(os.path.join(cfg.out, "level2")):
        p = os.path.join(cfg.out, "level2", itf, "sim", "chunks", "chunks.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            ch_ = json.load(f)
        for n_, c in ch_.items():
            c.pop("account", None)
            legacy[n_] = c["job"] is not None
        with open(p, "w") as f:
            json.dump(ch_, f)
    if not any(legacy.values()):
        problems.append("phase a: no chunk left in flight, the legacy restart is not exercised")
    # b) due account; il primo invio di ogni chunk sull'extra si ferma presto (parziale)
    phase["now"] = "b"
    b.stop_after_first = {ch._chunk_name("L2_" + itf, i): 3 for itf in interfaces for i in range(20)}
    two = {default: {"remote": a, "cap": caps[0]}, "extra": {"remote": b, "cap": caps[1]}}
    cl2.run_level2_campaign(cfg, two, poll_interval=0.05, log=log, sleep=checking_sleep, max_polls=6)
    extra_after_b = {n_ for n_, c in _level2_chunks(cfg).items() if c.get("account") == "extra"}
    status = os.path.join(cfg.out, "level2", "STATUS.md")

    def status_line():
        with open(status) as f:
            return next((ln.strip() for ln in f if ln.startswith("Chunk in volo per account:")), None)
    line_b = status_line()
    if not line_b or f"{default} " not in line_b or f" su {caps[0]}" not in line_b or f"extra " not in line_b:
        problems.append(f"phase b: STATUS.md per-account line wrong: {line_b!r}")
    # c) extra a max_chunks 0: niente chunk nuovi li', quelli in volo si seguono fino alla fine
    phase["now"] = "c"
    two["extra"]["cap"] = 0
    cl2.run_level2_campaign(cfg, two, poll_interval=0.05, log=log, sleep=checking_sleep)
    final = _level2_chunks(cfg)
    line_c = status_line()
    want = f"Chunk in volo per account: {default} {ccamp.open_chunks_on_disk(cfg.out, default, default)} su {caps[0]}, " \
           f"extra {ccamp.open_chunks_on_disk(cfg.out, 'extra', default)} su 0"
    if line_c != want:
        problems.append(f"phase c: STATUS.md per-account line {line_c!r}, expected {want!r}")
    extra_final = {n_ for n_, c in final.items() if c.get("account") == "extra"}
    # verifiche
    acc_of = {}
    for line in submitted:
        if line.startswith("[level2] submitted "):
            n_ = line.split()[2]
            acc = line.rsplit("account ", 1)[1].rstrip(")")
            if acc_of.setdefault(n_, acc) != acc:
                problems.append(f"{n_}: submitted on {acc_of[n_]} and on {acc}")
    for n_, was_in_flight in legacy.items():
        if acc_of.get(n_, default) != default or final[n_].get("account") not in (None, default):
            problems.append(f"{n_}: legacy chunk not on the default account")
    if not extra_after_b:
        problems.append("phase b: no chunk on the extra account")
    if peaks[default] < caps[0] or peaks["extra"] < caps[1]:
        problems.append(f"caps never reached ({peaks}), the limits are not exercised")
    if extra_final != extra_after_b:
        problems.append(f"phase c: new chunks on the extra account at max_chunks 0: {sorted(extra_final - extra_after_b)}")
    resub = [n_ for n_ in extra_final if final[n_]["submissions"] >= 2]
    if not resub:
        problems.append("no partial chunk resubmitted on the extra account")
    if not all(c["complete"] for c in final.values()):
        problems.append("some chunk is not complete at the end")
    print(f"two accounts: {len(final)} level-2 chunks, {len(final) - len(extra_final)} on {default}, "
          f"{len(extra_final)} on extra ({len(resub)} resubmitted there), {sum(legacy.values())} legacy in flight, "
          f"peaks {peaks}; status: {line_c}")
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg, problems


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
        # due account HPC (change two-hpc-accounts-level2): stessi risultati della run a un account
        r4 = os.path.join(tmp, "run4")
        print(f"=== two accounts in {r4}")
        _, problems2 = run_two_accounts(r4, args.config, small, args.families)
        for pr in problems2[:20]:
            print("   PROBLEM", pr)
        ok &= not problems2
        for sub in ("output", "data"):
            n, diffs = compare_trees(roots[0], r4, sub)
            print(f"two accounts vs one, {sub}: {n} files compared, {len(diffs)} different")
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
