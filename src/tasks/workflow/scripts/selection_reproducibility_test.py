#!/usr/bin/env python3
"""
selection_reproducibility_test.py
---------------------------------
Test 1 della selezione (change interface-mutation-selection, spec model-selection-workflow,
"Selection reproducibility is tested at three levels"): riproducibilita' con un simulatore finto.

Esegue DUE volte, in cartelle separate sotto output/tests/selection_reproducibility/, la catena
  fase interface (selection_driver.run_phase) -> interface_assignment -> fase mutation -> pool
con un simulatore FINTO (nessun binario: i conteggi dipendono dal contenuto del modello, dal
contenuto del protocollo e dal seed della ripetizione; circa un modello su quattro muore subito,
per esercitare il filtro zeri) e un "HPC" locale (selection_hpc.LocalRemote), su una
configurazione ridotta. Controlla che:
  - le due esecuzioni siano identiche: candidati, modelli, conteggi, stati, D, controlli, scelte,
    parents.json, interface_assignment.jsonl, pool (senza i campi di orario e i file di campagna
    che dipendono dai tempi);
  - la struttura sia quella attesa: ogni candidato completo fra 4 e 15 ripetizioni, cap_reached
    solo a 15, i candidati tolti dal filtro zeri mai fra gli scelti, seed distinti in [0, 2^31 - 1],
    settori solo nella fase mutation;
  - cambiando a turno ogni chiave di seed l'uscita cambi (il test sa fallire); per PROTOCOL_SEED,
    che deve corrispondere al file dei protocolli rilasciato, la selezione deve fermarsi subito.
Le cartelle temporanee stanno sotto output/tests/ (mai in /tmp) e si cancellano solo se tutto
passa e senza --keep; il test cancella solo cartelle create da lui.

  cd src/tasks && python workflow/scripts/selection_reproducibility_test.py --config config/config.yaml
"""

import argparse
import functools
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SCRIPT_DIR)

import replicate_rule as rr
import selection_driver as sd
import selection_hpc as sh

REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
TESTS_DIR = os.path.join(REPO, "output", "tests", "selection_reproducibility")
SEED_KEYS = ("INTERFACE_SEED", "MUTATION_SEED", "REPLICATE_SEED", "PROTOCOL_SEED", "SELECTION_RANDOM_BASELINE_SEED")
# Chiavi con orari o con l'ordine in cui finiscono i job: non si confrontano.
TIME_KEYS = {"time", "opened_at", "submitted_at", "started", "started_epoch", "finished", "timing"}

SMALL = {
    "INTERFACE": {"N": 3, "B": 4, "M": 16, "families": ["cell_cycle", "tnf_cell_fate"], "chunk_size": 8,
                  "max_chunks": 3, "max_open_per_unit": 1, "extra_accounts": []},
    "MUTATION": {"N": 2, "B": 4, "M": 12, "units": "all", "chunk_size": 4, "chunk_size_by_family": {},
                 "time_limit_by_family": {}, "draw_block": 4, "family_priority": [], "max_open_per_unit": 1,
                 "max_chunks": 3, "extra_accounts": []},
    "SELECTION_TOTAL_MAX_CHUNKS": 3,
}


@functools.lru_cache(maxsize=None)
def _protocols(chunk_dir):
    from simulation_model_protocol import load_protocol_set
    with open(os.path.join(chunk_dir, "chunk.json")) as f:
        c = json.load(f)
    return load_protocol_set(os.path.join(chunk_dir, "protocols.json"), c["protocol_seed"], rr.N_PROTOCOLS)


def fake_simulator(spec, p, seed, job_dir):
    """Conteggi deterministici: dinamica dal contenuto del modello e del protocollo, rumore dal seed.
    Circa un modello su quattro muore subito in tutti i protocolli (filtro zeri)."""
    chunk_dir = os.path.dirname(os.path.dirname(job_dir))
    with open(os.path.join(chunk_dir, "model_pool", spec["family"], spec["model"] + ".bnd"), "rb") as f:
        content = f.read()
    if int(hashlib.sha256(content).hexdigest()[:12], 16) % 4 == 0:
        return "ok", None, [100] + [0] * 36
    proto = repr(_protocols(chunk_dir)[p]).encode()
    g = random.Random(int(hashlib.sha256(content + proto).hexdigest()[:12], 16))
    growth, noise = g.uniform(-0.06, 0.06), g.uniform(0.01, 0.08)
    n = random.Random(seed * 1000 + p)
    c, out = 100.0, [100]
    for _ in range(36):
        c = max(0.0, c * (1 + growth + n.gauss(0, noise)))
        out.append(int(round(c)))
    return "ok", None, out


def make_cfg(real_config, root, overrides):
    cfg = sd.Cfg(real_config)
    cfg.c["interface_output_dir"] = os.path.join(root, "output", "interface")
    cfg.c["mutation_output_dir"] = os.path.join(root, "output", "mutation")
    cfg.c["selected_pool_dir"] = os.path.join(root, "data", "selected_pool")
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.c.get(k), dict):
            cfg.c[k] = dict(cfg.c[k], **v)
        else:
            cfg.c[k] = v
    return cfg


def run_pipeline(real_config, root, overrides):
    cfg = make_cfg(real_config, root, overrides)
    quiet = lambda *a: None
    remote = sh.LocalRemote(os.path.join(root, "hpc"), fake_simulator, workers=6)
    sd.run_phase(cfg, "interface", remote, poll_interval=0, sleep=lambda s: time.sleep(0.05), log=quiet)
    sd.interface_assignment(cfg)
    sd.run_phase(cfg, "mutation", remote, poll_interval=0, sleep=lambda s: time.sleep(0.05), log=quiet)
    sd.selected_pool(cfg)
    return cfg


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in TIME_KEYS}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _content(path, root):
    """Contenuto confrontabile: JSON senza orari, righe .jsonl come insieme (scritte nell'ordine in
    cui finiscono le simulazioni), .npz per array, percorsi della radice normalizzati."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        return {k: z[k].tobytes() + str(z[k].dtype).encode() + str(z[k].shape).encode() for k in sorted(z.files)}
    with open(path, "rb") as f:
        raw = f.read().replace(root.encode(), b"<ROOT>")
    if path.endswith(".jsonl"):
        lines = [_strip(json.loads(ln)) for ln in raw.decode().splitlines() if ln.strip()]
        return sorted(json.dumps(x, sort_keys=True) for x in lines)
    if path.endswith(".json"):
        return _strip(json.loads(raw))
    return raw


def compare_trees(a_root, b_root):
    """(file confrontati, file diversi o mancanti) fra output/ e data/ di due esecuzioni."""
    skip_names = {"STATUS.md", "campaign.json"}
    n, diffs = 0, []
    for sub in ("output", "data"):
        a = os.path.join(a_root, sub)
        files_a, files_b = set(), set()
        for base, acc in ((a, files_a), (os.path.join(b_root, sub), files_b)):
            for dirpath, _, files in os.walk(base):
                if "/chunks" in dirpath:        # payload e archivi dei chunk: copie di lavoro
                    continue
                acc |= {os.path.relpath(os.path.join(dirpath, f), base) for f in files if f not in skip_names}
        for rel in sorted(files_a | files_b):
            n += 1
            if rel not in files_a or rel not in files_b:
                diffs.append(f"{sub}/{rel} (only in {'a' if rel in files_a else 'b'})")
                continue
            if _content(os.path.join(a, rel), a_root) != _content(os.path.join(b_root, sub, rel), b_root):
                diffs.append(f"{sub}/{rel}")
    return n, diffs


def check_structure(root):
    """Problemi strutturali di una esecuzione (lista vuota se tutto torna)."""
    problems, n_done, n_removed, n_kept = [], 0, 0, 0
    for phase in sd.PHASES:
        proot = os.path.join(root, "output", phase)
        for unit in sorted(os.listdir(proot)):
            udir = os.path.join(proot, unit)
            sim = os.path.join(udir, "sim")
            if not os.path.isdir(sim):
                continue
            kept = (sd._read_json(os.path.join(udir, "kept.json")) or {}).get("kept", [])
            n_kept += len(kept)
            chosen = set(kept)
            for line in open(os.path.join(udir, "checks.jsonl")) if os.path.isfile(os.path.join(udir, "checks.jsonl")) else []:
                chosen |= set(json.loads(line)["picks"])
            for fname in os.listdir(os.path.join(sim, "state")):
                st = sd._read_json(os.path.join(sim, "state", fname))
                if st["status"] == "removed":
                    n_removed += 1
                    if st["id"] in chosen:
                        problems.append(f"{st['id']}: removed but chosen")
                    continue
                if st["status"] != "done":
                    continue
                n_done += 1
                n = st["replicates"]
                with open(os.path.join(sim, "counts", st["id"] + ".jsonl")) as f:
                    recs = [json.loads(line) for line in f if line.strip()]
                keys = {(x["r"], x["p"]) for x in recs}
                seeds = {x["r"]: x["seed"] for x in recs}
                if not 4 <= n <= 15:
                    problems.append(f"{st['id']}: {n} replicates")
                if st.get("cap_reached") and n != 15:
                    problems.append(f"{st['id']}: cap_reached with {n} replicates")
                if not {(r, p) for r in range(1, n + 1) for p in range(rr.N_PROTOCOLS)} <= keys:
                    problems.append(f"{st['id']}: {len(keys)} simulations, expected at least {n * rr.N_PROTOCOLS}")
                if len(set(seeds.values())) != len(seeds) or not all(0 <= v <= rr.SEED_MAX for v in seeds.values()):
                    problems.append(f"{st['id']}: seeds {seeds}")
            for payload_dir, _, files in os.walk(os.path.join(sim, "chunks")):
                if "chunk.json" in files:
                    c = sd._read_json(os.path.join(payload_dir, "chunk.json"))
                    if c.get("sectors") is not (phase == "mutation"):
                        problems.append(f"{payload_dir}/chunk.json: sectors={c.get('sectors')} in phase {phase}")
    if n_done == 0 or n_removed == 0 or n_kept == 0:
        problems.append(f"nothing checked ({n_done} complete, {n_removed} removed, {n_kept} kept)")
    return problems, n_done, n_removed, n_kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--keep", action="store_true", help="non cancellare le cartelle di prova")
    ap.add_argument("--seed-keys", nargs="*", default=list(SEED_KEYS), help="chiavi di seed da perturbare")
    args = ap.parse_args()
    real_config = os.path.abspath(args.config)
    os.makedirs(TESTS_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=TESTS_DIR)
    os.environ["TMPDIR"] = os.path.join(work, "tmp")
    os.environ["MPLCONFIGDIR"] = os.path.join(work, "tmp")
    os.makedirs(os.environ["TMPDIR"])
    tempfile.tempdir = None
    mine = lambda: {e for e in os.listdir("/tmp") if os.lstat(os.path.join("/tmp", e)).st_uid == os.getuid()}
    tmp_before = mine()
    print(f"[repro] work folder {work}")
    ok = True
    t0 = time.time()
    roots = [os.path.join(work, f"run{i}") for i in (1, 2)]
    for r in roots:
        run_pipeline(real_config, r, SMALL)
        print(f"[repro] {os.path.basename(r)} done ({time.time() - t0:.0f} s)")
    n, diffs = compare_trees(*roots)
    print(f"[repro] run1 vs run2: {n} files compared, {len(diffs)} different")
    for d in diffs[:20]:
        print(f"    {d}")
    ok &= n > 0 and not diffs
    problems, n_done, n_removed, n_kept = check_structure(roots[0])
    print(f"[repro] structure: {n_done} complete, {n_removed} removed, {n_kept} kept, {len(problems)} problems")
    for p in problems[:20]:
        print(f"    {p}")
    ok &= not problems
    base = make_cfg(real_config, roots[0], SMALL)
    for key in args.seed_keys:
        r = os.path.join(work, f"seed_{key}")
        if key == "PROTOCOL_SEED":
            # Il set dei 48 protocolli e' un file rilasciato che registra il suo seed: con un altro
            # PROTOCOL_SEED la selezione deve fermarsi subito con un errore che lo nomina.
            try:
                run_pipeline(real_config, r, dict(SMALL, **{key: int(base[key]) + 1}))
                refused = False
            except ValueError as e:
                refused = "protocol_seed" in str(e)
            print(f"[repro] {key} + 1: {'refused before any simulation -> OK' if refused else 'FAIL (not refused)'}")
            ok &= refused
            continue
        run_pipeline(real_config, r, dict(SMALL, **{key: int(base[key]) + 1}))
        n, diffs = compare_trees(roots[0], r)
        changed = len(diffs) > 0
        print(f"[repro] {key} + 1: {len(diffs)}/{n} files differ -> {'OK' if changed else 'FAIL (output does not depend on it)'}")
        ok &= changed
    new_tmp = sorted(mine() - tmp_before)
    if new_tmp:
        print(f"[repro] new entries in /tmp during the test: {new_tmp}")
        ok = False
    print(f"[repro] {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    if ok and not args.keep:
        shutil.rmtree(work)                 # cartella creata da questo test
    else:
        print(f"[repro] work folder kept: {work}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
