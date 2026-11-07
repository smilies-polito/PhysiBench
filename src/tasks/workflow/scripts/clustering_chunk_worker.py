"""
clustering_chunk_worker.py
--------------------------
Worker di un chunk del clustering (change two-level-signature-clustering, spec
adaptive-replicate-chunks), eseguito SUL NODO HPC dallo sbatch
clustering_pool_job.sh. Solo libreria standard + moduli gia' deployati
(physiboss.py, simulation_model_protocol.py, initial_positions.py,
local_pool_backend.py, replicate_rule.py).

Per ogni candidato del chunk applica la regola di Hoad (replicate_rule.py)
direttamente qui, senza giri con il client: lancia le n0 ripetizioni, poi una
alla volta finche' la regola non si ferma. Le simulazioni di tutti i candidati
condividono una coda unica, servita in ordine (draw_index, ripetizione,
protocollo), e i worker del nodo.

Struttura del chunk (preparata dal client, clustering_hpc.py):
  chunk.json          parametri della regola, seed, retry, sim_params, candidati
  protocols.json      il file dei protocolli rilasciato
  model_pool/<family>/<model>.bnd|.cfg
Scritti qui:
  counts/<id>.jsonl   una riga per simulazione completata: r, p, seed, 37 conteggi
  state/<id>.json     stato della regola, esito (active/done/discarded), scarto
  summary.json        esito del chunk e tempi
  jobs/               cartelle temporanee delle simulazioni (cancellate)

Ripresa: alla partenza si rileggono counts/ e state/; la regola viene
ricostruita rigiocando le ripetizioni complete in ordine, quindi il risultato
non dipende da dove il chunk e' stato interrotto.
"""

import argparse
import dataclasses
import heapq
import json
import os
import shutil
import subprocess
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
    def __init__(self, spec, chunk):
        self.id = spec["id"]
        self.spec = spec
        self.draw_index = spec["draw_index"]
        self.counts_path = os.path.join(chunk.dir, "counts", self.id + ".jsonl")
        self.state_path = os.path.join(chunk.dir, "state", self.id + ".json")
        self.counts = load_counts(self.counts_path)
        self.rule = rr.HoadRule(**chunk.rule_params)
        self.rows = []
        self.status = "active"
        self.discard = None
        self.scheduled_up_to = 0
        self.attempts = {}            # (r, p) -> tentativi falliti per il modello
        self.env_attempts = {}        # (r, p) -> tentativi falliti per l'ambiente
        self.blocked = None           # problema d'ambiente persistente in QUESTA esecuzione
        if os.path.isfile(self.state_path):
            with open(self.state_path) as f:
                saved = json.load(f)
            if saved["status"] == "discarded":
                self.status, self.discard = "discarded", saved["discard"]
        if self.status != "discarded":
            self._replay()

    def replicate_complete(self, r):
        return all((r, p) in self.counts for p in range(N_PROTOCOLS))

    def _replay(self):
        """Rigioca la regola sulle ripetizioni complete consecutive (ripresa deterministica)."""
        while self.status == "active" and self.replicate_complete(self.rule.n + 1):
            self._consume_next()

    def _consume_next(self):
        r = self.rule.n + 1
        self.rows.append(rr.signature([self.counts[(r, p)]["counts"] for p in range(N_PROTOCOLS)]))
        if not self.rule.update(self.rows):
            self.status = "done"

    def wanted_replicates(self):
        """Ripetizioni che devono essere in coda ora."""
        if self.status != "active":
            return []
        if self.rule.n < self.rule.n0:
            return list(range(1, self.rule.n0 + 1))
        return [self.rule.n + 1]

    def to_state(self):
        return {"id": self.id, "spec": self.spec, "status": self.status, "discard": self.discard,
                "rule": self.rule.to_dict(), "replicates": self.rule.n,
                "N": self.rule.N if self.status == "done" else None}


# --------------------------------------------------------------------------- il chunk

class Chunk:
    def __init__(self, chunk_dir):
        self.dir = os.path.abspath(chunk_dir)
        with open(os.path.join(self.dir, "chunk.json")) as f:
            self.cfg = json.load(f)
        self.rule_params = self.cfg["rule"]
        self.replicate_seed = self.cfg["replicate_seed"]
        self.sim_retries = self.cfg.get("sim_retries", 1)
        self.env_retries = self.cfg.get("env_retries", 2)
        for sub in ("counts", "state", "jobs"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        # summary di una sottomissione precedente: lo riscrive questa, se arriva in fondo
        try:
            os.remove(os.path.join(self.dir, "summary.json"))
        except OSError:
            pass
        # cartelle di simulazioni interrotte: si rifanno da capo
        shutil.rmtree(os.path.join(self.dir, "jobs"), ignore_errors=True)
        os.makedirs(os.path.join(self.dir, "jobs"))
        self.candidates = [Candidate(c, self) for c in sorted(self.cfg["candidates"], key=lambda c: c["draw_index"])]
        for c in self.candidates:
            self.save_state(c)

    def save_state(self, cand):
        _write_json_atomic(cand.state_path, cand.to_state())

    def seed(self, cand, r):
        return rr.replicate_seed(self.replicate_seed, cand.id, r)


def run_chunk(chunk_dir, simulate, workers, stop_after=None, log=print):
    """Esegue il chunk. simulate(cand_spec, protocol_index, seed, job_dir) -> (esito, motivo, counts).

    stop_after: per i test, smette di prendere simulazioni nuove dopo questo
    numero di simulazioni completate (simula un'interruzione).
    """
    chunk = Chunk(chunk_dir)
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
            rec = {"r": r, "p": p, "seed": seed, "counts": counts}
            with open(cand.counts_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            cand.counts[(r, p)] = rec
            before = cand.rule.n
            cand._replay()
            if cand.rule.n != before:
                chunk.save_state(cand)
                if cand.status == "done":
                    log(f"[chunk] {cand.id}: done, N={cand.rule.N}, replicates={cand.rule.n}")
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
            job_dir = os.path.join(chunk.dir, "jobs", f"{cand.id}__r{r}_p{p}")
            t0 = time.time()
            try:
                outcome, reason, counts = simulate(cand.spec, p, seed, job_dir)
            except Exception as e:                        # errore del launcher: ambiente
                outcome, reason, counts = "environment", f"launcher_exception: {e}", None
            dt = time.time() - t0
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

def make_container_simulator(chunk_dir, container_sif, python_tools_path):
    """simulate() per il nodo: job dir isolata, container, classificazione sull'output grezzo, postprocess, conteggi."""
    import local_pool_backend as lpb
    import physiboss
    from simulation_model_protocol import (ModelParameters, SimulationParameters,
                                           load_protocol_set)

    with open(os.path.join(chunk_dir, "chunk.json")) as f:
        cfg = json.load(f)
    protocols = load_protocol_set(os.path.join(chunk_dir, "protocols.json"),
                                  cfg["protocol_seed"], N_PROTOCOLS)
    sim_params = dataclasses.replace(SimulationParameters(**cfg["sim_params"]), num_threads=1)
    pool_path = os.path.join(chunk_dir, "model_pool")
    runtime = lpb.detect_container_runtime()
    expected = cfg.get("expected_frames", rr.N_FRAMES)

    def simulate(spec, p, seed, job_dir):
        model = ModelParameters(spec["family"], spec["model"])
        physiboss.LocalPhysiboss.prepare_isolated_job(job_dir, model, protocols[p], sim_params,
                                                      pool_path, random_seed=seed)
        ok = lpb.run_isolated_simulation(job_dir, container_sif, runtime)
        exit_code = 0 if ok else _exit_code(job_dir)
        outcome, reason = rr.classify_simulation(job_dir, exit_code, expected)
        if outcome != "ok":
            return outcome, reason, None
        cmd = [runtime, "exec", "--cleanenv", "--bind", f"{job_dir}:/mounted", container_sif,
               "python3", os.path.join(python_tools_path, "postprocess.py"),
               "--job-dir", "/mounted", "--suffix", "SIM"]
        with open(os.path.join(job_dir, "postprocess_stdout.log"), "w") as out, \
                open(os.path.join(job_dir, "postprocess_stderr.log"), "w") as err:
            res = subprocess.run(cmd, stdout=out, stderr=err)
        if res.returncode != 0:
            return "environment", f"postprocess_exit_{res.returncode}", None
        try:
            counts = rr.alive_counts_from_post_json(os.path.join(job_dir, "post_json"), expected)
        except (OSError, ValueError) as e:
            return "environment", f"post_json: {e}", None
        return "ok", None, counts

    return simulate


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
    ap = argparse.ArgumentParser(description="Clustering chunk worker (eseguito dentro un job SLURM)")
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--container-sif", required=True)
    ap.add_argument("--python-tools-path", required=True)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    import local_pool_backend as lpb
    workers = lpb.compute_workers(omp_threads=1, workers_arg=args.workers)
    simulate = make_container_simulator(args.chunk_dir, args.container_sif, args.python_tools_path)
    print(f"[clustering_chunk_worker] chunk={args.chunk_dir} workers={workers}", flush=True)
    summary = run_chunk(args.chunk_dir, simulate, workers)
    print(f"[clustering_chunk_worker] complete={summary['complete']} done={len(summary['done'])} "
          f"discarded={len(summary['discarded'])} active={len(summary['active'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
