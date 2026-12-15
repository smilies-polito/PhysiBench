"""
selection_chunk_worker.py
--------------------------
Worker of a selection chunk, interface and mutation phases (change three-replicates-kcenter-clustering,
spec adaptive-replicate-chunks), run ON THE HPC NODE by the sbatch script
selection_pool_job.sh. Standard library only + modules already deployed
(physiboss.py, simulation_model_protocol.py, initial_positions.py,
local_pool_backend.py, replicate_rule.py). postprocess.py non serve piu': i
live counts are written by PhysiCell (output/live_counts.txt), and each
simulation starts the container only once (change
clustering-live-counts-early-stop).

Each candidate of the chunk receives replicates in blocks of 2 according to Hoad's rule
with cap (chunk.json "rule"; change level1-campaign-hoad-capped): zero
filter after the first block, first check at 4, confirmation of a block, cap 15.
With "pilot": true it receives exactly 15 replicates, without rule and without filter.
Rule on failures: one retry with the same seed, then discard. The simulations of all the
candidates share a single queue, served in order (draw_index, replicate,
protocol), and the node workers.

Structure of the chunk (prepared by the client, selection_hpc.py):
  chunk.json          R, seed, retry, sim_params, candidates
  protocols.json      the released protocols file
  model_pool/<family>/<model>.bnd|.cfg
Written here:
  counts/<id>.jsonl   one line per completed simulation: r, p, seed, 37 counts and, if chunk.json
                      has "sectors": true (mutation phase; missing = true), sectors, 37 rows of 9
                      live cells per sector (change interface-mutation-selection, design D3)
  state/<id>.json     complete replicates, outcome (active/done/discarded), discard
  summary.json        outcome of the chunk and times
  jobs/               temporary folders of the simulations (deleted)

Resume: at start counts/ and state/ are read again; the simulations already done
are not redone, so the result does not depend on where the chunk was
interrupted.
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
    """{(r, p): row} from counts/<id>.jsonl; ignores a truncated last row, keeps the first of any duplicates."""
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


# --------------------------------------------------------------------------- state of a candidate

class Candidate:
    """State of a candidate: capped block Hoad rule (change level1-campaign-hoad-capped).

    status: active, done (stopped by the rule or by the cap: rule.cap_reached), removed (zero
    filter after the first block), discarded (simulation failed after the retry).
    A candidate already stopped keeps the rule it ran with, even if the chunk carries
    another one (restart with different e): its data are not touched.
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
        self.seeds = rr.candidate_seeds(chunk.replicate_seed, self.id, self.cap)   # error if two coincide
        self.rows = []
        self.status = "active"
        self.discard = None
        self.removed = None
        self.attempts = {}            # (r, p) -> failed attempts for the model
        self.env_attempts = {}        # (r, p) -> failed attempts for the environment
        self.blocked = None           # persistent environment problem in THIS run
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
        """Replicates the current block must reach."""
        return self.cap if self.pilot else self.rule.next_n()

    def _replay(self):
        """Consumes the complete blocks (also on resume: deterministic, depends only on the counts)."""
        while self.status == "active":
            n = self._target()
            if not all(self.replicate_complete(r) for r in range(1, n + 1)):
                return
            for r in range(len(self.rows) + 1, n + 1):
                self.rows.append(rr.signature([self.counts[(r, p)]["counts"] for p in range(N_PROTOCOLS)]))
            if self.pilot:                       # pilot: 15 replicates, no rule and no filter
                self.status = "done"
                return
            if self.rule.n == 0:                 # end of the first block: zero filter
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
        """Replicates that must be in the queue now (the current block)."""
        if self.status != "active":
            return []
        return list(range(1, self._target() + 1))

    def to_state(self):
        return {"id": self.id, "spec": self.spec, "status": self.status, "discard": self.discard,
                "removed": self.removed, "pilot": self.pilot, "rule": self.rule.to_dict(),
                "replicates": self.complete_replicates() if (self.pilot or self.status == "removed") else self.rule.n,
                "N": self.rule.N if self.status == "done" else None,
                "cap_reached": bool(self.rule.cap_reached), "seeds": self.seeds}


# --------------------------------------------------------------------------- the chunk

class Chunk:
    def __init__(self, chunk_dir, jobs_root=None):
        self.dir = os.path.abspath(chunk_dir)
        # Root of the simulation job dirs. On the HPC it is the local disk of the
        # node (selection_pool_job.sh passes /tmp/physibench_<job id>): on NFS every
        # simulation was 2.6-3.2 times slower (measured on 2026-11-10, change
        # clustering-node-local-jobs). Default: inside the chunk, as before.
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
        # summary of a previous submission: this one rewrites it, if it gets to the end
        try:
            os.remove(os.path.join(self.dir, "summary.json"))
        except OSError:
            pass
        # folders of interrupted simulations: they are redone from scratch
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
    """Copies into chunk_dir/failed_logs/ the last 64 KB of stdout and stderr of a failed
    simulation, before its job dir (on the local disk of the node) is deleted."""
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
    """Runs the chunk. simulate(cand_spec, protocol_index, seed, job_dir) -> (outcome, reason, counts).

    stop_after: for tests, stops taking new simulations after this
    number of completed simulations (simulates an interruption).
    jobs_root: where to create the job dirs (default chunk_dir/jobs; on the HPC the
    local disk of the node).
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
        """Under lock: records the outcome of a simulation."""
        queued.discard((cand.id, r, p))
        if cand.status != "active":
            return
        if cand.blocked and outcome != "ok":
            return
        if outcome == "ok":
            # simulate() gives the list of the 37 live counts, or (real simulator, change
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
            except Exception as e:                        # launcher error: environment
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


# --------------------------------------------------------------------------- real simulation

def make_container_simulator(chunk_dir, container_sif):
    """simulate() for the node: isolated job dir, container, classification on the raw output,
    live counts from the file written by PhysiCell (completed with 0 after extinction)."""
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
    # Counts per sector only in the mutation phase (change interface-mutation-selection, design D3):
    # the interface phase saves only the live cells, like level 1. A chunk.json without the key is from
    # before the change (phase 2 from 2026-11-15): sectors yes.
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
            except ValueError as e:     # e.g. image without write_live_counts: environment
                return "environment", f"live_counts: {e}", None
        return counts_and_sectors(job_dir, expected)

    return simulate


def counts_and_sectors(job_dir, expected):
    """(outcome, reason, {"counts", "sectors"}) of a simulation classified ok.

    counts: live cells per frame (live_counts.txt, completed with 0 after extinction).
    sectors: live cells per 3x3 sector at every frame (sector_counts.py), read from the output that
    PhysiCell already writes, before the job dir is deleted, completed with rows of
    zeros like the counts (change budget-batch-maxmin-selection). The sum of the sectors must
    be the live count at every frame: otherwise, or if the output cannot be read,
    it is an environment problem, not a problem of the candidate."""
    import sector_counts as sc
    try:
        counts = rr.live_counts(job_dir, expected)
    except ValueError as e:             # e.g. image without write_live_counts: environment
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
    ap = argparse.ArgumentParser(description="Worker of a selection chunk (run inside a SLURM job)")
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--container-sif", required=True)
    # No longer used by the worker (postprocess.py removed from the clustering): kept because
    # selection_pool_job.sh passes it.
    ap.add_argument("--python-tools-path", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--jobs-root", default=None,
                    help="root of the job dirs (default: <chunk-dir>/jobs); on the HPC the local disk of the node")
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
