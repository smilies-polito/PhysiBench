"""
selection_hpc.py
----------------
Parte HPC della selezione (fasi interface e mutation, change interface-mutation-selection):
il remote SSH (sbatch di selection_pool_job.sh, stessi ssh/scp/squeue del filtraggio offline,
importati da offline_sampling.py), il remote locale dei test, la preparazione di un chunk
(chunk.json, protocols.json, model_pool/) e l'unione del suo archivio nell'insieme.

Nessun file gia' su disco si sovrascrive (design D11): un chunk si prepara solo in una cartella
nuova; i conteggi si accodano soltanto; stato e log falliti si copiano solo per i candidati del
chunk. Le uniche cartelle cancellate sono le temporanee create qui.
"""

import json
import os
import shutil
import subprocess
import tarfile
import threading
import time


CHUNK_TAR = "clustering.tar"   # nome dell'archivio di un chunk: lo stesso dei chunk gia' su disco e sull'HPC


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
        """Scarica l'archivio del chunk (CHUNK_TAR); True se c'e'."""
        rc = os.system(f"{self.osm.SSH_ENV_PREFIX_STR} scp {self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED} "
                       f"{self.url}:{self.results}/{name}/{CHUNK_TAR} {dest_tar}")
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
        import selection_chunk_worker as w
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
            # come selection_pool_job.sh (change level2-bigger-chunks): run.json a ogni uscita
            with open(os.path.join(job_path, "run.json"), "w") as f:
                json.dump({"job": name, "node": "local", "start": start, "end": time.time(),
                           "reason": "walltime" if kill else "done", "exit_code": 143 if kill else 0}, f)
            with tarfile.open(os.path.join(res, CHUNK_TAR), "w") as t:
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
        src = os.path.join(self.root, "results", name, CHUNK_TAR)
        if not os.path.isfile(src):
            return False
        shutil.copy(src, dest_tar)
        return True


# --------------------------------------------------------------------------- un insieme

def _chunk_name(set_name, index):
    return f"{set_name}__c{index:03d}"


def _prepare_chunk(local_dir, name, candidates, set_cfg):
    """Prepara la cartella di un chunk NUOVO (change interface-mutation-selection, design D11): se la
    cartella del chunk (local_dir o la sua cartella madre chunks/<nome>) esiste gia', errore e nessun
    file toccato. Un registro dei chunk incompleto non puo' cosi' sovrascrivere un chunk su disco."""
    chunk_dir = os.path.dirname(local_dir) if os.path.basename(local_dir) == "payload" else local_dir
    if os.path.lexists(chunk_dir) or os.path.lexists(local_dir):
        raise RuntimeError(f"chunk folder {chunk_dir} already exists: refusing to prepare {name} over it "
                           f"(is the chunk registry chunks.json complete?)")
    os.makedirs(os.path.join(local_dir, "model_pool"))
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
           "expected_frames": set_cfg.get("expected_frames", 37), "sectors": bool(set_cfg["sectors"]),
           "candidates": specs}
    with open(os.path.join(local_dir, "chunk.json"), "x") as f:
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


def _belongs(filename, ids):
    """True se un file di state/ (<id>.json) o di failed_logs/ (<id>__r<r>_p<p>.<ext>) e' di uno dei candidati."""
    for cid in ids:
        if filename == cid + ".json" or filename.startswith(cid + "__r"):
            return True
    return False


def _merge_tar(tar_path, set_dir, ids):
    """Estrae counts/state/summary del chunk e li copia nell'insieme, con i log delle
    simulazioni fallite (failed_logs/, change clustering-node-local-jobs). Ritorna il summary del chunk.
    ids: i candidati del chunk (change interface-mutation-selection, design D11): si toccano solo i
    loro file; un file dell'archivio di un altro candidato e' un errore e non si copia nulla."""
    ids = list(ids)
    tmp = tar_path + ".d"            # cartella temporanea di questa funzione
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tar_path) as t:
        t.extractall(tmp)
    for sub, name_of in (("counts", lambda f: f[:-len(".jsonl")] + ".json" if f.endswith(".jsonl") else f),
                         ("state", lambda f: f), ("failed_logs", lambda f: f)):
        src = os.path.join(tmp, sub)
        if os.path.isdir(src):
            foreign = [f for f in os.listdir(src) if not _belongs(name_of(f), ids)]
            if foreign:
                shutil.rmtree(tmp, ignore_errors=True)
                raise RuntimeError(f"{tar_path}: {sub}/ holds files of candidates outside the chunk: {foreign[:3]}")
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
    from selection_chunk_worker import load_counts
    sims, statuses = 0, {}
    for cid in ids:
        sims += len(load_counts(os.path.join(set_dir, "counts", cid + ".jsonl")))
        p = os.path.join(set_dir, "state", cid + ".json")
        statuses[cid] = json.load(open(p))["status"] if os.path.isfile(p) else None
    return sims, statuses
