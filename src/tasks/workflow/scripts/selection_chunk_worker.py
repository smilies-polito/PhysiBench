"""
selection_chunk_worker.py
--------------------------
Worker di un chunk della selezione, fasi interface e mutation (change three-replicates-kcenter-clustering,
spec adaptive-replicate-chunks), eseguito SUL NODO HPC dallo sbatch
selection_pool_job.sh. Solo libreria standard + moduli gia' deployati
(physiboss.py, simulation_model_protocol.py, initial_positions.py,
local_pool_backend.py, replicate_rule.py). postprocess.py non serve piu': i
conteggi delle vive li scrive PhysiCell (output/live_counts.txt), e ogni
simulazione avvia il container una sola volta (change
clustering-live-counts-early-stop).

Ogni candidato del chunk riceve le ripetizioni a blocchi di 2 secondo la regola di
Hoad con tetto (chunk.json "rule"; change level1-campaign-hoad-capped): filtro
zeri dopo il primo blocco, primo controllo a 4, conferma di un blocco, tetto 15.
Con "pilot": true riceve esattamente 15 ripetizioni, senza regola e senza filtro.
Regola sui fallimenti: un retry con lo stesso seed, poi scarto. Le simulazioni di tutti i
candidati condividono una coda unica, servita in ordine (draw_index, ripetizione,
protocollo), e i worker del nodo.

Struttura del chunk (preparata dal client, selection_hpc.py):
  chunk.json          R, seed, retry, sim_params, candidati
  protocols.json      il file dei protocolli rilasciato
  model_pool/<family>/<model>.bnd|.cfg
Scritti qui:
  counts/<id>.jsonl   una riga per simulazione completata: r, p, seed, 37 conteggi e, se chunk.json
                      ha "sectors": true (fase mutation; assente = true), sectors, 37 righe di 9
                      vive per settore (change interface-mutation-selection, design D3)
  state/<id>.json     ripetizioni complete, esito (active/done/discarded), scarto
  summary.json        esito del chunk e tempi
  jobs/               cartelle temporanee delle simulazioni (cancellate)

Ripresa: alla partenza si rileggono counts/ e state/; le simulazioni gia' fatte
non si rifanno, quindi il risultato non dipende da dove il chunk e' stato
interrotto.
"""

import argparse
import dataclasses
import heapq
import json
import os
import shutil
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import replicate_rule as rr

N_PROTOCOLS = rr.N_PROTOCOLS


# --------------------------------------------------------------------------- I/O

def _write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def load_counts(path):
    """{(r, p): riga} da counts/<id>.jsonl; ignora un'ultima riga troncata, tiene la prima di eventuali doppioni."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out.setdefault((rec["r"], rec["p"]), rec)
    return out


# --------------------------------------------------------------------------- stato di un candidato

class Candidate:
    """Stato di un candidato: regola di Hoad a blocchi con tetto (change level1-campaign-hoad-capped).

    status: active, done (fermato dalla regola o dal tetto: rule.cap_reached), removed (filtro
    zeri dopo il primo blocco), discarded (simulazione fallita dopo il retry).
    Un candidato gia' fermo conserva la regola con cui ha girato, anche se il chunk ne porta
    un'altra (riavvio con e diverso): i suoi dati non si toccano.
    """

    def __init__(self, spec, chunk):
        self.id = spec["id"]
        self.spec = spec
        self.draw_index = spec["draw_index"]
        self.counts_path = os.path.join(chunk.dir, "counts", self.id + ".jsonl")
        self.state_path = os.path.join(chunk.dir, "state", self.id + ".json")
        self.counts = load_counts(self.counts_path)
        self.pilot = chunk.pilot
        self.zero_threshold = chunk.zero_threshold
        self.rule = rr.HoadRule(**chunk.rule_params)
        self.cap = self.rule.cap
        self.seeds = rr.candidate_seeds(chunk.replicate_seed, self.id, self.cap)   # errore se due coincidono
        self.rows = []
        self.status = "active"
        self.discard = None
        self.removed = None
        self.attempts = {}            # (r, p) -> tentativi falliti per il modello
        self.env_attempts = {}        # (r, p) -> tentativi falliti per l'ambiente
        self.blocked = None           # problema d'ambiente persistente in QUESTA esecuzione
        if os.path.isfile(self.state_path):
            with open(self.state_path) as f:
                saved = json.load(f)
            if saved["status"] in ("done", "removed", "discarded"):
                self.status, self.discard, self.removed = saved["status"], saved.get("discard"), saved.get("removed")
                if saved.get("rule"):
                    self.rule = rr.HoadRule.from_dict(saved["rule"])
                self.pilot = saved.get("pilot", self.pilot)
        if self.status == "active":
            self._replay()

    def replicate_complete(self, r):
        return all((r, p) in self.counts for p in range(N_PROTOCOLS))

    def complete_replicates(self):
        n = 0
        while n < self.cap and self.replicate_complete(n + 1):
            n += 1
        return n

    def _target(self):
        """Ripetizioni a cui deve arrivare il blocco in corso."""
        return self.cap if self.pilot else self.rule.next_n()

    def _replay(self):
        """Consuma i blocchi completi (anche alla ripresa: deterministico, dipende solo dai conteggi)."""
        while self.status == "active":
            n = self._target()
            if not all(self.replicate_complete(r) for r in range(1, n + 1)):
                return
            for r in range(len(self.rows) + 1, n + 1):
                self.rows.append(rr.signature([self.counts[(r, p)]["counts"] for p in range(N_PROTOCOLS)]))
            if self.pilot:                       # pilota: 15 ripetizioni, niente regola e niente filtro
                self.status = "done"
                return
            if self.rule.n == 0:                 # fine del primo blocco: filtro zeri
                frac = rr.zero_fraction([[self.counts[(r, p)]["counts"] for p in range(N_PROTOCOLS)]
                                         for r in range(1, n + 1)])
                if frac >= self.zero_threshold:
                    self.status = "removed"
                    self.removed = {"reason": "zero_signature", "zero_fraction": frac,
                                    "threshold": self.zero_threshold, "replicates": n}
                    return
            if not self.rule.update(self.rows[:n]):
                self.status = "done"

    def wanted_replicates(self):
        """Ripetizioni che devono essere in coda ora (il blocco in corso)."""
        if self.status != "active":
            return []
        return list(range(1, self._target() + 1))

    def to_state(self):
        return {"id": self.id, "spec": self.spec, "status": self.status, "discard": self.discard,
                "removed": self.removed, "pilot": self.pilot, "rule": self.rule.to_dict(),
                "replicates": self.complete_replicates() if (self.pilot or self.status == "removed") else self.rule.n,
                "N": self.rule.N if self.status == "done" else None,
                "cap_reached": bool(self.rule.cap_reached), "seeds": self.seeds}


# --------------------------------------------------------------------------- il chunk

class Chunk:
    def __init__(self, chunk_dir, jobs_root=None):
        self.dir = os.path.abspath(chunk_dir)
        # Radice delle job dir delle simulazioni. Sull'HPC e' il disco locale del
        # nodo (selection_pool_job.sh passa /tmp/physibench_<job id>): su NFS ogni
        # simulazione era 2,6-3,2 volte piu' lenta (misurato il 2026-11-10, change
        # clustering-node-local-jobs). Default: dentro il chunk, come prima.
        self.jobs_root = os.path.abspath(jobs_root) if jobs_root else os.path.join(self.dir, "jobs")
        with open(os.path.join(self.dir, "chunk.json")) as f:
            self.cfg = json.load(f)
        self.rule_params = self.cfg["rule"]
        self.pilot = bool(self.cfg.get("pilot", False))
        self.zero_threshold = float(self.cfg.get("zero_fraction", rr.ZERO_FRACTION))
        self.replicate_seed = self.cfg["replicate_seed"]
        self.sim_retries = self.cfg.get("sim_retries", 1)
        self.env_retries = self.cfg.get("env_retries", 2)
        for sub in ("counts", "state"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        # summary di una sottomissione precedente: lo riscrive questa, se arriva in fondo
        try:
            os.remove(os.path.join(self.dir, "summary.json"))
        except OSError:
            pass
        # cartelle di simulazioni interrotte: si rifanno da capo
        shutil.rmtree(self.jobs_root, ignore_errors=True)
        os.makedirs(self.jobs_root)
        self.candidates = [Candidate(c, self) for c in sorted(self.cfg["candidates"], key=lambda c: c["draw_index"])]
        for c in self.candidates:
            self.save_state(c)

    def save_state(self, cand):
        _write_json_atomic(cand.state_path, cand.to_state())

    def seed(self, cand, r):
        return cand.seeds[r - 1]


FAILED_LOG_BYTES = 64 * 1024


def keep_failed_logs(chunk_dir, job_dir, name):
    """Copia in chunk_dir/failed_logs/ gli ultimi 64 KB di stdout e stderr di una simulazione
    fallita, prima che la sua job dir (sul disco locale del nodo) venga cancellata."""
    out_dir = os.path.join(chunk_dir, "failed_logs")
    os.makedirs(out_dir, exist_ok=True)
    for src, ext in (("container_stdout.log", "stdout"), ("container_stderr.log", "stderr")):
        try:
            with open(os.path.join(job_dir, src), "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - FAILED_LOG_BYTES))
                data = f.read()
        except OSError:
            continue
        with open(os.path.join(out_dir, f"{name}.{ext}"), "wb") as f:
            f.write(data)


def run_chunk(chunk_dir, simulate, workers, stop_after=None, log=print, jobs_root=None):
    """Esegue il chunk. simulate(cand_spec, protocol_index, seed, job_dir) -> (esito, motivo, counts).

    stop_after: per i test, smette di prendere simulazioni nuove dopo questo
    numero di simulazioni completate (simula un'interruzione).
    jobs_root: dove creare le job dir (default chunk_dir/jobs; sull'HPC il disco
    locale del nodo).
    """
    chunk = Chunk(chunk_dir, jobs_root)
    lock = threading.Condition()
    heap, queued = [], set()
    running = [0]
    completed = [0]
    sim_seconds = [0.0]
    stopping = [False]
    t_start = time.time()

    def schedule(cand):
        for r in cand.wanted_replicates():
            for p in range(N_PROTOCOLS):
                key = (cand.id, r, p)
                if (r, p) in cand.counts or key in queued:
                    continue
                queued.add(key)
                heapq.heappush(heap, (cand.draw_index, r, p, cand.id))
        lock.notify_all()

    by_id = {c.id: c for c in chunk.candidates}
    with lock:
        for c in chunk.candidates:
            schedule(c)

    def finish(cand, r, p, outcome, reason, counts, seed):
        """Sotto lock: registra l'esito di una simulazione."""
        queued.discard((cand.id, r, p))
        if cand.status != "active":
            return
        if cand.blocked and outcome != "ok":
            return
        if outcome == "ok":
            # simulate() da' la lista delle 37 vive, oppure (simulatore vero, change
            # budget-batch-maxmin-selection) {"counts": [...], "sectors": [[9] x 37]}.
            if isinstance(counts, dict):
                rec = {"r": r, "p": p, "seed": seed, "counts": counts["counts"], "sectors": counts["sectors"]}
            else:
                rec = {"r": r, "p": p, "seed": seed, "counts": counts}
            with open(cand.counts_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            cand.counts[(r, p)] = rec
            if cand.replicate_complete(r):
                cand._replay()
                chunk.save_state(cand)
                if cand.status == "done":
                    log(f"[chunk] {cand.id}: done, replicates={cand.to_state()['replicates']}, "
                        f"N={cand.rule.N}, cap_reached={cand.rule.cap_reached}")
                elif cand.status == "removed":
                    log(f"[chunk] {cand.id}: removed (zero_signature {cand.removed['zero_fraction']:.2f})")
            if not cand.blocked:
                schedule(cand)
        elif outcome == "failed":
            n = cand.attempts.get((r, p), 0) + 1
            cand.attempts[(r, p)] = n
            if n <= chunk.sim_retries:
                queued.add((cand.id, r, p))
                heapq.heappush(heap, (cand.draw_index, r, p, cand.id))
                lock.notify_all()
            else:
                cand.status = "discarded"
                cand.discard = {"reason": reason, "replicate": r, "protocol": p, "seed": seed}
                chunk.save_state(cand)
                log(f"[chunk] {cand.id}: DISCARDED ({reason}) at replicate {r}, protocol {p}, seed {seed}")
        else:  # environment
            n = cand.env_attempts.get((r, p), 0) + 1
            cand.env_attempts[(r, p)] = n
            if n <= chunk.env_retries:
                queued.add((cand.id, r, p))
                heapq.heappush(heap, (cand.draw_index, r, p, cand.id))
                lock.notify_all()
            else:
                cand.blocked = reason
                log(f"[chunk] {cand.id}: environment problem ({reason}) at replicate {r}, protocol {p}: "
                    f"left for the next submission")

    def worker():
        while True:
            with lock:
                while True:
                    if stopping[0]:
                        return
                    while heap:
                        _, r, p, cid = heap[0]
                        c = by_id[cid]
                        if c.status != "active" or c.blocked or (r, p) in c.counts:
                            heapq.heappop(heap)
                            queued.discard((cid, r, p))
                            continue
                        break
                    if heap:
                        _, r, p, cid = heapq.heappop(heap)
                        cand = by_id[cid]
                        running[0] += 1
                        break
                    if running[0] == 0:
                        lock.notify_all()
                        return
                    lock.wait()
            seed = chunk.seed(cand, r)
            job_dir = os.path.join(chunk.jobs_root, f"{cand.id}__r{r}_p{p}")
            t0 = time.time()
            try:
                outcome, reason, counts = simulate(cand.spec, p, seed, job_dir)
            except Exception as e:                        # errore del launcher: ambiente
                outcome, reason, counts = "environment", f"launcher_exception: {e}", None
            dt = time.time() - t0
            if outcome == "failed":
                keep_failed_logs(chunk.dir, job_dir, f"{cand.id}__r{r}_p{p}")
            shutil.rmtree(job_dir, ignore_errors=True)
            with lock:
                running[0] -= 1
                sim_seconds[0] += dt
                if outcome == "ok":
                    completed[0] += 1
                    if stop_after is not None and completed[0] >= stop_after:
                        stopping[0] = True
                finish(cand, r, p, outcome, reason, counts, seed)
                lock.notify_all()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    status = {c.id: c.status for c in chunk.candidates}
    summary = {
        "chunk": chunk.cfg.get("chunk"),
        "complete": all(s != "active" for s in status.values()),
        "done": sorted(i for i, s in status.items() if s == "done"),
        "discarded": {c.id: c.discard for c in chunk.candidates if c.status == "discarded"},
        "removed": {c.id: c.removed for c in chunk.candidates if c.status == "removed"},
        "cap_reached": sorted(c.id for c in chunk.candidates if c.status == "done" and c.rule.cap_reached),
        "active": sorted(i for i, s in status.items() if s == "active"),
        "environment_blocked": {c.id: c.blocked for c in chunk.candidates if c.blocked},
        "simulations_this_run": completed[0],
        "simulation_seconds_this_run": sim_seconds[0],
        "wall_seconds_this_run": time.time() - t_start,
        "workers": workers,
        "stopped_early": stopping[0],
    }
    _write_json_atomic(os.path.join(chunk.dir, "summary.json"), summary)
    return summary


# --------------------------------------------------------------------------- simulazione vera

def make_container_simulator(chunk_dir, container_sif):
    """simulate() per il nodo: job dir isolata, container, classificazione sull'output grezzo,
    conteggi delle vive dal file scritto da PhysiCell (completati con 0 dopo l'estinzione)."""
    import local_pool_backend as lpb
    import physiboss
    from simulation_model_protocol import (ModelParameters, SimulationParameters,
                                           load_protocol_set)

    with open(os.path.join(chunk_dir, "chunk.json")) as f:
        cfg = json.load(f)
    protocols = load_protocol_set(os.path.join(chunk_dir, "protocols.json"),
                                  cfg["protocol_seed"], N_PROTOCOLS)
    sim_params = dataclasses.replace(SimulationParameters(**cfg["sim_params"]), num_threads=1)
    if not (sim_params.write_live_counts and sim_params.stop_on_extinction and sim_params.cell_cap_live_only):
        raise RuntimeError(f"{chunk_dir}/chunk.json: the selection switches are off in sim_params "
                           "(chunk prepared before clustering-live-counts-early-stop?)")
    pool_path = os.path.join(chunk_dir, "model_pool")
    runtime = lpb.detect_container_runtime()
    expected = cfg.get("expected_frames", rr.N_FRAMES)
    # Conteggi per settore solo nella fase mutation (change interface-mutation-selection, design D3):
    # la fase interface salva le sole vive, come il livello 1. Un chunk.json senza la chiave e' di
    # prima della change (fase 2 dal 2026-11-15): settori si'.
    sectors = bool(cfg.get("sectors", True))

    def simulate(spec, p, seed, job_dir):
        model = ModelParameters(spec["family"], spec["model"])
        physiboss.LocalPhysiboss.prepare_isolated_job(job_dir, model, protocols[p], sim_params,
                                                      pool_path, random_seed=seed)
        ok = lpb.run_isolated_simulation(job_dir, container_sif, runtime)
        exit_code = 0 if ok else _exit_code(job_dir)
        outcome, reason = rr.classify_simulation(job_dir, exit_code, expected)
        if outcome != "ok":
            return outcome, reason, None
        if not sectors:
            try:
                return "ok", None, rr.live_counts(job_dir, expected)
            except ValueError as e:     # es. immagine senza write_live_counts: ambiente
                return "environment", f"live_counts: {e}", None
        return counts_and_sectors(job_dir, expected)

    return simulate


def counts_and_sectors(job_dir, expected):
    """(esito, motivo, {"counts", "sectors"}) di una simulazione classificata ok.

    counts: vive per frame (live_counts.txt, completate con 0 dopo l'estinzione).
    sectors: vive per settore 3x3 a ogni frame (sector_counts.py), lette dall'output che
    PhysiCell scrive gia', prima che la job dir venga cancellata, completate con righe di
    zeri come i conteggi (change budget-batch-maxmin-selection). La somma dei settori deve
    essere il conteggio delle vive a ogni frame: altrimenti, o se l'output non si legge,
    e' un problema d'ambiente, non del candidato."""
    import sector_counts as sc
    try:
        counts = rr.live_counts(job_dir, expected)
    except ValueError as e:             # es. immagine senza write_live_counts: ambiente
        return "environment", f"live_counts: {e}", None
    try:
        rows = sc.sector_rows(os.path.join(job_dir, "output"), expected)
        sc.check_against_counts(rows, counts)
    except ValueError as e:
        return "environment", f"sectors: {e}", None
    return "ok", None, {"counts": counts, "sectors": rows}


def _exit_code(job_dir):
    try:
        with open(os.path.join(job_dir, "finished.err")) as f:
            text = f.read()
    except OSError:
        return -1
    for tok in text.split():
        if tok.startswith("exit_code="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                return -1
    return -1


def main():
    ap = argparse.ArgumentParser(description="Worker di un chunk della selezione (eseguito dentro un job SLURM)")
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--container-sif", required=True)
    # Non piu' usato dal worker (postprocess.py tolto dal clustering): resta perche'
    # selection_pool_job.sh lo passa.
    ap.add_argument("--python-tools-path", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--jobs-root", default=None,
                    help="radice delle job dir (default: <chunk-dir>/jobs); sull'HPC il disco locale del nodo")
    args = ap.parse_args()
    import local_pool_backend as lpb
    workers = lpb.compute_workers(omp_threads=1, workers_arg=args.workers)
    simulate = make_container_simulator(args.chunk_dir, args.container_sif)
    print(f"[selection_chunk_worker] chunk={args.chunk_dir} workers={workers} "
          f"jobs_root={args.jobs_root or os.path.join(args.chunk_dir, 'jobs')}", flush=True)
    summary = run_chunk(args.chunk_dir, simulate, workers, jobs_root=args.jobs_root)
    print(f"[selection_chunk_worker] complete={summary['complete']} done={len(summary['done'])} "
          f"discarded={len(summary['discarded'])} active={len(summary['active'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
