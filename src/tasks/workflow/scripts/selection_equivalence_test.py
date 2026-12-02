#!/usr/bin/env python3
"""
selection_equivalence_test.py
-----------------------------
Test 2 della selezione (change interface-mutation-selection, design D5): la fase interface eseguita
dal driver online da' la stessa selezione registrata nei file della campagna di livello 1.

Il driver (selection_driver.run_phase, fase interface) gira in una cartella di prova sotto
output/tests/selection_equivalence/, con un "HPC" locale e un simulatore di REPLAY: per ogni
richiesta (candidato, protocollo, seed) restituisce i conteggi registrati nel livello 1, letti
soltanto. Chunk di 30, uno in volo per famiglia, come nel livello 1: il driver non puo' chiedere
oltre quello che il livello 1 ha simulato.

Una richiesta non registrata:
  - per un candidato scartato nel livello 1 (status "discarded") e' un fallimento della simulazione,
    come sull'HPC (dove le simulazioni non finite di un candidato scartato non si registrano);
  - per ogni altro candidato e' un errore del test.

Controlla che:
  - nessuna richiesta non registrata per candidati non scartati;
  - ogni candidato del prefisso usato abbia lo stesso stato del livello 1 (done / removed /
    discarded) e, se completo, le stesse ripetizioni e lo stesso cap_reached;
  - per ogni famiglia controlli, scelte, effettivi ed estratti usati siano quelli di phase1.json;
  - parents.json sia quello registrato (senza orari e senza D_sha256, che nel vecchio file era lo
    sha256 della D di tutti gli effettivi) e D.npy sia identico al blocco iniziale della vecchia D;
  - con --compare-root, i file di selezione della prova siano identici (senza orari e percorsi) a
    quelli scritti dal driver in quella radice (output/interface dopo la migrazione).

  cd src/tasks && python workflow/scripts/selection_equivalence_test.py --config config/config.yaml \\
      --recorded ../../output/interface --reference ~/repo/PhysiBench/legacy/data/clustering \\
      --compare-root ../../output/interface
"""

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SCRIPT_DIR)

import selection_driver as sd
import selection_hpc as sh

REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
TESTS_DIR = os.path.join(REPO, "output", "tests", "selection_equivalence")
TIME_KEYS = {"time"}
PATH_KEYS = {"sim_dir", "models_dir"}


class Replay:
    """Simulatore che rilegge i conteggi registrati (sola lettura)."""

    def __init__(self, recorded_root):
        self.root = recorded_root
        self.cache, self.lock = {}, threading.Lock()
        self.unrecorded, self.discarded_failures = [], 0

    def _load(self, family, cid):
        with self.lock:
            if cid not in self.cache:
                sim = os.path.join(self.root, family, "sim")
                recs = {}
                path = os.path.join(sim, "counts", cid + ".jsonl")
                if os.path.isfile(path):
                    with open(path) as f:
                        for line in f:
                            if line.strip():
                                r = json.loads(line)
                                recs.setdefault((r["seed"], r["p"]), r["counts"])
                state = sd._read_json(os.path.join(sim, "state", cid + ".json")) or {}
                self.cache[cid] = (recs, state.get("status"))
            return self.cache[cid]

    def __call__(self, spec, p, seed, job_dir):
        recs, status = self._load(spec["family"], spec["id"])
        counts = recs.get((seed, p))
        if counts is not None:
            return "ok", None, list(counts)
        with self.lock:
            if status == "discarded":
                self.discarded_failures += 1
            else:
                self.unrecorded.append((spec["id"], p, seed, status))
        return "failed", "replay: simulation not recorded in level 1", None


def _strip(x, drop):
    if isinstance(x, dict):
        return {k: _strip(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [_strip(v, drop) for v in x]
    return x


def _lines(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def compare_with_reference(cfg, root, recorded, reference, families):
    """Problemi rispetto a phase1.json e parents.json registrati; righe di riepilogo per famiglia."""
    problems, summary = [], []
    for fam in families:
        udir = os.path.join(root, fam)
        p1 = sd._read_json(os.path.join(reference, "level1", fam, "phase1.json"))
        kept = sd._read_json(os.path.join(udir, "kept.json"))
        stopped = sd._read_json(os.path.join(udir, "stopped.json"))
        if p1 is None or kept is None or stopped is None:
            problems.append(f"{fam}: missing phase1.json, kept.json or stopped.json")
            continue
        if kept["kept"] != p1["kept"]:
            problems.append(f"{fam}: kept differs from phase1.json")
        want_state = {"take_all": "take_all", "f": "stopped_f", "cap": "stopped_cap"}[stopped["reason"]]
        if want_state != p1["state"]:
            problems.append(f"{fam}: state {want_state}, phase1.json {p1['state']}")
        if p1["state"] != "take_all":
            checks = _lines(os.path.join(udir, "checks.jsonl"))
            if _strip(checks, TIME_KEYS) != p1["checks"]:
                problems.append(f"{fam}: checks differ from phase1.json")
            for k_new, k_old in (("n_effective", "n_effective_used"), ("n_drawn_used", "n_drawn_used"),
                                 ("r", "r"), ("cover", "cover"), ("random_baseline", "random_baseline")):
                if kept.get(k_new) != p1.get(k_old):
                    problems.append(f"{fam}: {k_new} {kept.get(k_new)} vs phase1.json {k_old} {p1.get(k_old)}")
            n = kept["n_effective"]
            old_ids = sd._read_json(os.path.join(reference, "level1", fam, "sim", "ids.json"))
            D_new = np.load(os.path.join(udir, "D.npy"))
            D_old = np.load(os.path.join(reference, "level1", fam, "sim", "D.npy"))[:n, :n]
            states = {os.path.basename(f)[:-5]: sd._read_json(f) for f in glob.glob(os.path.join(udir, "sim", "state", "*.json"))}
            eff = sorted((c for c, s in states.items() if s["status"] == "done"), key=lambda c: int(c.rsplit("__I", 1)[1]))[:n]
            if eff != old_ids[:n]:
                problems.append(f"{fam}: effective prefix differs from the first {n} of ids.json")
            if D_new.shape != D_old.shape or not np.array_equal(D_new, D_old):
                diff = float(np.max(np.abs(D_new - D_old))) if D_new.shape == D_old.shape else None
                problems.append(f"{fam}: D.npy differs from the old D block (max abs diff {diff})")
        # stato di ogni candidato del prefisso usato contro il livello 1
        sim_new, sim_old = os.path.join(udir, "sim"), os.path.join(recorded, fam, "sim")
        last = None if p1["state"] == "take_all" else max(
            int(c.rsplit("__I", 1)[1]) for c in sd._read_json(os.path.join(reference, "level1", fam, "sim", "ids.json"))[:p1["n_effective_used"]])
        n_cmp = 0
        for f in sorted(glob.glob(os.path.join(sim_new, "state", "*.json"))):
            cid = os.path.basename(f)[:-5]
            if last is not None and int(cid.rsplit("__I", 1)[1]) > last:
                continue
            a, b = sd._read_json(f), sd._read_json(os.path.join(sim_old, "state", cid + ".json"))
            n_cmp += 1
            if b is None or a["status"] != b["status"]:
                problems.append(f"{cid}: status {a['status']} vs level 1 {b and b['status']}")
            elif a["status"] == "done" and (a["replicates"], a.get("cap_reached")) != (b["replicates"], b.get("cap_reached")):
                problems.append(f"{cid}: replicates {a['replicates']}/{a.get('cap_reached')} vs level 1 "
                                f"{b['replicates']}/{b.get('cap_reached')}")
        rep = sd._read_json(os.path.join(udir, "report.json")) or {}
        summary.append(f"{fam}: {want_state}, kept {len(kept['kept'])}, effective used "
                       f"{kept.get('n_effective', '-')} (phase1 {p1.get('n_effective_used', '-')}), drawn used "
                       f"{kept.get('n_drawn_used', '-')} (phase1 {p1.get('n_drawn_used', '-')}), drawn in total "
                       f"{rep.get('drawn')}, prefix candidates compared {n_cmp}")
    new = sd._read_json(os.path.join(root, "parents.json"))
    old = sd._read_json(os.path.join(reference, "parents.json"))
    drop = TIME_KEYS | {"D_sha256"}
    if new is None or old is None or _strip(new, drop) != _strip(old, drop):
        problems.append("parents.json differs from the recorded one (without time and D_sha256)")
    else:
        summary.append(f"parents.json: {len(new['parents'])} parents, identical without time and D_sha256")
    return problems, summary


def compare_roots(a_root, b_root, families):
    """File di selezione di due radici, senza orari e percorsi assoluti."""
    problems = []
    names = ("checks.jsonl", "kept.json", "stopped.json", "report.json")
    for fam in families:
        for name in names:
            pa, pb = os.path.join(a_root, fam, name), os.path.join(b_root, fam, name)
            if os.path.exists(pa) != os.path.exists(pb):
                problems.append(f"{fam}/{name}: present in only one root")
                continue
            if not os.path.exists(pa):
                continue
            load = _lines if name.endswith(".jsonl") else sd._read_json
            drop = TIME_KEYS | PATH_KEYS | {"chunk"}
            if _strip(load(pa), drop) != _strip(load(pb), drop):
                problems.append(f"{fam}/{name} differs")
        da, db = os.path.join(a_root, fam, "D.npy"), os.path.join(b_root, fam, "D.npy")
        if os.path.exists(da) != os.path.exists(db) or (os.path.exists(da) and not np.array_equal(np.load(da), np.load(db))):
            problems.append(f"{fam}/D.npy differs")
    pa, pb = (sd._read_json(os.path.join(r, "parents.json")) for r in (a_root, b_root))
    if pa is None or pb is None or _strip(pa, TIME_KEYS) != _strip(pb, TIME_KEYS):
        problems.append("parents.json differs")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--recorded", required=True, help="radice con <famiglia>/sim/counts e state registrati (sola lettura)")
    ap.add_argument("--reference", required=True, help="radice con parents.json e level1/<famiglia>/phase1.json, ids.json, D.npy")
    ap.add_argument("--compare-root", default=None, help="radice con i file di selezione scritti dal driver da confrontare")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    recorded, reference = (os.path.abspath(os.path.expanduser(p)) for p in (args.recorded, args.reference))
    os.makedirs(TESTS_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=TESTS_DIR)
    os.environ["TMPDIR"] = os.environ["MPLCONFIGDIR"] = os.path.join(work, "tmp")
    os.makedirs(os.environ["TMPDIR"])
    tempfile.tempdir = None
    print(f"[equivalence] work folder {work}")
    cfg = sd.Cfg(args.config)
    root = os.path.join(work, "interface")
    cfg.c["interface_output_dir"] = root
    cfg.c["mutation_output_dir"] = os.path.join(work, "mutation")
    fams = list(cfg.block("interface")["families"])
    cfg.c["INTERFACE"] = dict(cfg.c["INTERFACE"], chunk_size=30, max_open_per_unit=1, max_chunks=len(fams),
                              chunk_size_by_family={}, extra_accounts=[])
    cfg.c["SELECTION_TOTAL_MAX_CHUNKS"] = len(fams)
    replay = Replay(recorded)
    remote = sh.LocalRemote(os.path.join(work, "hpc"), replay, workers=args.workers)
    t0 = time.time()
    sd.run_phase(cfg, "interface", remote, poll_interval=0, sleep=lambda s: time.sleep(0.2),
                 log=lambda *a: print(*a) if "STOPPED" in " ".join(map(str, a)) else None)
    print(f"[equivalence] driver finished in {time.time() - t0:.0f} s; replay failures for candidates "
          f"discarded in level 1: {replay.discarded_failures}")
    problems = [f"unrecorded request for a candidate not discarded in level 1: {u}" for u in replay.unrecorded]
    p2, summary = compare_with_reference(cfg, root, recorded, reference, fams)
    problems += p2
    for line in summary:
        print(f"    {line}")
    if args.compare_root:
        p3 = compare_roots(root, os.path.abspath(args.compare_root), fams)
        print(f"[equivalence] selection files vs {args.compare_root}: {len(p3)} differences")
        problems += p3
    for p in problems[:40]:
        print(f"    PROBLEM {p}")
    ok = not problems
    print(f"[equivalence] {'PASS' if ok else 'FAIL'} ({len(problems)} problems, {time.time() - t0:.0f} s)")
    if ok and not args.keep:
        shutil.rmtree(work)                 # cartella creata da questo test
    else:
        print(f"[equivalence] work folder kept: {work}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
