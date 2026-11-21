"""
clustering_hpc.py
-----------------
Client della simulazione di UN insieme di candidati del clustering (una
famiglia al livello 1, un'interfaccia al livello 2). Change
two-level-signature-clustering, spec adaptive-replicate-chunks e
replicate-count.

Per l'insieme:
  1. divide i candidati in chunk di `candidates_per_chunk`, in ordine di estrazione;
  2. prepara ogni chunk (chunk.json, protocols.json, model_pool/) e lo sottomette
     con clustering_pool_job.sh (stessi ssh/scp/sbatch/squeue del filtraggio
     offline, importati da offline_sampling.py), al piu' `max_inflight` alla volta;
  3. a job finito scarica clustering.tar (conteggi e stato); se il chunk non e'
     completo lo risottomette: il worker riparte da cio' che ha gia' sul nodo;
  4. quando tutti i chunk sono chiusi, se fra i primi candidati in ordine di
     estrazione ne mancano di completi (scarti per fallimento), estrae i
     successivi della stessa sequenza e ripete: l'insieme e' fatto dai primi
     M candidati completi in ordine di estrazione.

Scrive in set_dir: counts/, state/ (unione dei chunk), chunks/<nome>/ (copie
locali), timing.json, set_status.json.
"""

import json
import os
import shutil
import subprocess
import tarfile
import threading
import time


# --------------------------------------------------------------------------- remoti

class SshRemote:
    """HPC via ssh/scp/sbatch, con le stesse convenzioni del filtraggio offline."""

    def __init__(self, remote_url, remote_temp_path, remote_results_path, pool_script_name, base_dir,
                 time_limit=None):
        import offline_sampling as osm
        self.osm = osm
        self.url, self.temp, self.results, self.script = remote_url, remote_temp_path, remote_results_path, pool_script_name
        self.base = base_dir          # sbatch parte da qui: base dello sbatch e log in base/logs
        # Limite di tempo SLURM per chunk (es. "02:00:00"), prevale sulle 24 h dello script:
        # job corti entrano nei buchi dello scheduler (change level1-campaign-hoad-capped).
        self.time_limit = time_limit

    def sbatch_command(self, name, time_limit=None):
        # time_limit: limite di questo invio (change level2-time-limit-by-family, limite per famiglia);
        # assente = quello del remote
        limit = time_limit or self.time_limit
        opt = f"--time={limit} " if limit else ""
        return f"cd {self.base} && sbatch {opt}{self.script} {name}"

    def _ssh(self, cmd, timeout=60):
        return subprocess.check_output(
            self.osm.SSH_ENV_PREFIX + ["ssh"] + self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED.split() + [self.url, cmd],
            stderr=subprocess.STDOUT, timeout=timeout).decode()

    def ship(self, local_dir, name):
        """Prima sottomissione: copia la cartella del chunk (che sull'HPC non deve esistere)."""
        self._ssh(f"test ! -e {self.temp}/{name}")
        rc = os.system(f"{self.osm.SSH_ENV_PREFIX_STR} scp {self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED} -r "
                       f"{local_dir} {self.url}:{self.temp}/{name}")
        if rc != 0:
            raise RuntimeError(f"scp of chunk {name} failed (exit {rc})")

    def submit(self, name, time_limit=None):
        out = self._ssh(f"rm -f {self.results}/{name}/finished.ok {self.results}/{name}/finished.err; "
                        f"{self.sbatch_command(name, time_limit)}")
        job = self.osm._parse_slurm_job_id(out)
        if job is None:
            raise RuntimeError(f"sbatch did not return a job id for {name}: {out.strip()}")
        return job

    def alive(self, job):
        return self.osm._slurm_job_alive(job, self.url)

    def fetch(self, name, dest_tar):
        """Scarica clustering.tar del chunk; True se c'e'."""
        rc = os.system(f"{self.osm.SSH_ENV_PREFIX_STR} scp {self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED} "
                       f"{self.url}:{self.results}/{name}/clustering.tar {dest_tar}")
        return rc == 0 and os.path.isfile(dest_tar)


class LocalRemote:
    """'HPC' locale per i test: esegue il worker in un thread con un simulatore dato."""

    def __init__(self, root, simulate, workers=4, stop_after_first=None, kill_first=None, delay=None):
        self.root, self.simulate, self.workers = root, simulate, workers
        # delay: nome -> secondi di attesa prima di girare, al primo invio (change
        # level2-fill-slots-fast-first: un chunk dopo torna prima di uno prima, per i test)
        self.delay = dict(delay or {})
        self.stop_after_first = dict(stop_after_first or {})
        # kill_first: come stop_after_first, ma senza summary.json (job ucciso da walltime/scancel)
        self.kill_first = dict(kill_first or {})
        self.threads = {}
        self.time_limit = None
        # invii con il loro limite, (nome, limite), per i test (change level2-time-limit-by-family)
        self.submissions = []
        os.makedirs(os.path.join(root, "jobs"), exist_ok=True)
        os.makedirs(os.path.join(root, "results"), exist_ok=True)

    def ship(self, local_dir, name):
        dst = os.path.join(self.root, "jobs", name)
        if os.path.exists(dst):
            raise RuntimeError(f"{dst} already exists")
        shutil.copytree(local_dir, dst)

    def submit(self, name, time_limit=None):
        import clustering_chunk_worker as w
        self.submissions.append((name, time_limit or self.time_limit))
        job_path = os.path.join(self.root, "jobs", name)
        res = os.path.join(self.root, "results", name)
        os.makedirs(res, exist_ok=True)
        for m in ("finished.ok", "finished.err"):
            if os.path.exists(os.path.join(res, m)):
                os.remove(os.path.join(res, m))
        stop = self.stop_after_first.pop(name, None)
        kill = self.kill_first.pop(name, None)
        wait = self.delay.pop(name, 0)

        def job():
            if wait:
                time.sleep(wait)
            start = time.time()
            w.run_chunk(job_path, self.simulate, self.workers, stop_after=stop or kill, log=lambda *a: None)
            if kill:
                os.remove(os.path.join(job_path, "summary.json"))
            # come clustering_pool_job.sh (change level2-bigger-chunks): run.json a ogni uscita
            with open(os.path.join(job_path, "run.json"), "w") as f:
                json.dump({"job": name, "node": "local", "start": start, "end": time.time(),
                           "reason": "walltime" if kill else "done", "exit_code": 143 if kill else 0}, f)
            with tarfile.open(os.path.join(res, "clustering.tar"), "w") as t:
                for sub in ("counts", "state", "summary.json", "failed_logs", "run.json"):
                    p = os.path.join(job_path, sub)
                    if os.path.exists(p):
                        t.add(p, arcname=sub)
            open(os.path.join(res, "finished.ok"), "w").close()

        th = threading.Thread(target=job, daemon=True)
        th.start()
        self.threads[name] = th
        return name

    def alive(self, job):
        return self.threads[job].is_alive()

    def fetch(self, name, dest_tar):
        src = os.path.join(self.root, "results", name, "clustering.tar")
        if not os.path.isfile(src):
            return False
        shutil.copy(src, dest_tar)
        return True


# --------------------------------------------------------------------------- un insieme

def _chunk_name(set_name, index):
    return f"{set_name}__c{index:03d}"


def _prepare_chunk(local_dir, name, candidates, set_cfg):
    os.makedirs(os.path.join(local_dir, "model_pool"), exist_ok=True)
    specs = []
    for c in candidates:
        fam_dir = os.path.join(local_dir, "model_pool", c["family"])
        os.makedirs(fam_dir, exist_ok=True)
        for ext in (".bnd", ".cfg"):
            shutil.copy(c["base"] + ext, os.path.join(fam_dir, c["model"] + ext))
        specs.append({"id": c["id"], "family": c["family"], "model": c["model"], "draw_index": c["draw_index"]})
    shutil.copy(set_cfg["protocols_file"], os.path.join(local_dir, "protocols.json"))
    cfg = {"chunk": name, "rule": set_cfg["rule"], "pilot": bool(set_cfg.get("pilot", False)),
           "zero_fraction": set_cfg["zero_fraction"], "replicate_seed": set_cfg["replicate_seed"],
           "sim_retries": set_cfg.get("sim_retries", 1), "env_retries": set_cfg.get("env_retries", 2),
           "protocol_seed": set_cfg["protocol_seed"], "sim_params": set_cfg["sim_params"],
           "expected_frames": set_cfg.get("expected_frames", 37), "candidates": specs}
    with open(os.path.join(local_dir, "chunk.json"), "w") as f:
        json.dump(cfg, f, indent=1)


def _append_new_counts(src, dst):
    """Accoda a dst le righe di src con (r, p) non ancora presenti in dst (append-only)."""
    def keys(path):
        out = set()
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    out.add((rec["r"], rec["p"]))
        return out
    have = keys(dst)
    new = []
    with open(src) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            k = (rec["r"], rec["p"])
            if k not in have:
                have.add(k)
                new.append(json.dumps(rec) + "\n")
    if new:
        with open(dst, "a") as f:
            f.writelines(new)
            f.flush()
            os.fsync(f.fileno())


def _merge_tar(tar_path, set_dir):
    """Estrae counts/state/summary del chunk e li copia nell'insieme, con i log delle
    simulazioni fallite (failed_logs/, change clustering-node-local-jobs). Ritorna il summary del chunk."""
    tmp = tar_path + ".d"
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tar_path) as t:
        t.extractall(tmp)
    # I conteggi si AGGIUNGONO e basta (change level1-campaign-hoad-capped: i dati simulati
    # non si cancellano mai): si scrivono in coda solo le righe (r, p) che il file dell'insieme
    # non ha ancora; nessuna riga gia' presente viene tolta o riscritta.
    src = os.path.join(tmp, "counts")
    if os.path.isdir(src):
        os.makedirs(os.path.join(set_dir, "counts"), exist_ok=True)
        for f in os.listdir(src):
            _append_new_counts(os.path.join(src, f), os.path.join(set_dir, "counts", f))
    for sub in ("state", "failed_logs"):
        src = os.path.join(tmp, sub)
        if os.path.isdir(src):
            os.makedirs(os.path.join(set_dir, sub), exist_ok=True)
            for f in os.listdir(src):
                shutil.copy(os.path.join(src, f), os.path.join(set_dir, sub, f))
    summary = None
    if os.path.isfile(os.path.join(tmp, "summary.json")):
        with open(os.path.join(tmp, "summary.json")) as f:
            summary = json.load(f)
    shutil.rmtree(tmp, ignore_errors=True)
    return summary


def _chunk_progress(set_dir, ids):
    """(simulazioni completate, {id: stato}) per i candidati di un chunk, dai file gia' uniti nell'insieme."""
    from clustering_chunk_worker import load_counts
    sims, statuses = 0, {}
    for cid in ids:
        sims += len(load_counts(os.path.join(set_dir, "counts", cid + ".jsonl")))
        p = os.path.join(set_dir, "state", cid + ".json")
        statuses[cid] = json.load(open(p))["status"] if os.path.isfile(p) else None
    return sims, statuses


def run_set(set_dir, set_name, provider, m, set_cfg, remote, candidates_per_chunk, max_inflight,
            poll_interval=30, max_no_progress=2, log=print):
    """Simula l'insieme finche' i primi m candidati completi in ordine di estrazione non ci sono.

    provider(n) -> i primi n candidati dell'estrazione (prefix-stable), ognuno
    {id, family, model, draw_index, base} con base = percorso senza estensione.
    """
    os.makedirs(os.path.join(set_dir, "chunks"), exist_ok=True)
    timing_path = os.path.join(set_dir, "timing.json")
    timing = json.load(open(timing_path)) if os.path.isfile(timing_path) else {}
    status_path = os.path.join(set_dir, "chunks", "chunks.json")
    chunks = json.load(open(status_path)) if os.path.isfile(status_path) else {}

    def save():
        with open(status_path + ".tmp", "w") as f:
            json.dump(chunks, f, indent=1)
        os.replace(status_path + ".tmp", status_path)
        with open(timing_path + ".tmp", "w") as f:
            json.dump(timing, f, indent=1)
        os.replace(timing_path + ".tmp", timing_path)

    def state_of(cid):
        p = os.path.join(set_dir, "state", cid + ".json")
        return json.load(open(p))["status"] if os.path.isfile(p) else None

    n_wanted = m
    while True:
        cands = provider(n_wanted)
        # nuovi chunk per i candidati non ancora assegnati, in ordine di estrazione
        assigned = {cid for ch in chunks.values() for cid in ch["ids"]}
        todo = [c for c in cands if c["id"] not in assigned]
        start = len(chunks)
        for i in range(0, len(todo), candidates_per_chunk):
            part = todo[i:i + candidates_per_chunk]
            name = _chunk_name(set_name, start + i // candidates_per_chunk)
            local = os.path.join(set_dir, "chunks", name, "payload")
            shutil.rmtree(local, ignore_errors=True)
            _prepare_chunk(local, name, part, set_cfg)
            chunks[name] = {"ids": [c["id"] for c in part], "shipped": False, "job": None,
                            "complete": False, "submissions": 0, "no_progress": 0, "done_seen": 0}
        save()

        # ciclo di sottomissione/attesa
        while not all(ch["complete"] for ch in chunks.values()):
            running = [n for n, ch in chunks.items() if ch["job"] is not None]
            for name, ch in chunks.items():
                if ch["complete"] or ch["job"] is not None:
                    continue
                if len(running) >= max_inflight:
                    break
                if not ch["shipped"]:
                    remote.ship(os.path.join(set_dir, "chunks", name, "payload"), name)
                    ch["shipped"] = True
                ch["job"] = remote.submit(name)
                ch["submissions"] += 1
                ch["submitted_at"] = time.time()
                running.append(name)
                log(f"[{set_name}] submitted {name} (submission {ch['submissions']}, job {ch['job']})")
                save()
            time.sleep(poll_interval)
            for name, ch in chunks.items():
                if ch["job"] is None or remote.alive(ch["job"]) is not False:
                    continue
                tar = os.path.join(set_dir, "chunks", name, "clustering.tar")
                fetched = remote.fetch(name, tar)
                summary = _merge_tar(tar, set_dir) if fetched else None
                ch["job"] = None
                # Progressi e completezza dai file del chunk (counts/, state/), non da
                # summary.json: il worker lo scrive solo se arriva in fondo, e un job
                # fermato dal walltime o da scancel non ce l'ha.
                sims, statuses = _chunk_progress(set_dir, ch["ids"])
                progressed = sims > ch.get("sims_seen", 0)
                ch["sims_seen"] = sims
                ch["no_progress"] = 0 if progressed else ch["no_progress"] + 1
                ch["complete"] = all(s in ("done", "discarded", "removed") for s in statuses.values())
                if summary is not None:
                    t = timing.setdefault(name, {"submissions": []})
                    t["submissions"].append({k: summary.get(k) for k in (
                        "simulations_this_run", "simulation_seconds_this_run", "wall_seconds_this_run",
                        "workers", "complete")})
                    if summary.get("environment_blocked"):
                        log(f"[{set_name}] {name}: environment problems {summary['environment_blocked']}")
                n_done = sum(1 for s in statuses.values() if s == "done")
                n_disc = sum(1 for s in statuses.values() if s == "discarded")
                log(f"[{set_name}] {name}: {'fetched' if fetched else 'NOTHING FETCHED'}, simulations {sims}, "
                    f"complete={ch['complete']} done={n_done} discarded={n_disc}")
                if not ch["complete"] and ch["no_progress"] >= max_no_progress:
                    save()
                    raise RuntimeError(f"[{set_name}] chunk {name}: {ch['no_progress']} submissions without "
                                       f"progress -- check the HPC (container, tools, paths) before resuming")
                save()

        # i primi m completi in ordine di estrazione
        cands = provider(n_wanted)
        complete, discarded = [], []
        for c in cands:
            s = state_of(c["id"])
            if s == "done":
                complete.append(c)
            elif s == "discarded":
                discarded.append(c["id"])
            if len(complete) == m:
                break
        if len(complete) == m:
            break
        if len(cands) < n_wanted:
            # spazio esaurito (per esempio una famiglia presa tutta): niente da rimpiazzare
            log(f"[{set_name}] candidate space exhausted: {len(complete)} complete out of {m} wanted")
            break
        missing = m - len(complete)
        n_wanted += missing
        log(f"[{set_name}] {len(discarded)} discarded so far: drawing {missing} more candidates (total {n_wanted})")

    selected = complete
    status = {"set": set_name, "m": m, "drawn": n_wanted,
              "selected": [c["id"] for c in selected],
              "discarded": {cid: json.load(open(os.path.join(set_dir, "state", cid + ".json")))["discard"]
                            for cid in [c["id"] for c in provider(n_wanted)] if state_of(cid) == "discarded"},
              "chunks": {n: {k: ch[k] for k in ("ids", "submissions")} for n, ch in chunks.items()}}
    with open(os.path.join(set_dir, "set_status.json"), "w") as f:
        json.dump(status, f, indent=1)
    return status
