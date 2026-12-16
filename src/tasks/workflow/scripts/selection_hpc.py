"""
selection_hpc.py
----------------
HPC part of the selection (interface and mutation phases, change interface-mutation-selection):
the SSH remote (sbatch of selection_pool_job.sh, same ssh/scp/squeue as the offline filtering,
imported from offline_sampling.py), the local remote for tests, the preparation of a chunk
(chunk.json, protocols.json, model_pool/) and the merge of its archive into the set.

No file already on disk is overwritten (design D11): a chunk is prepared only in a new
folder; the counts are only appended; state and failed logs are copied only for the candidates of the
chunk. The only folders deleted are the temporary ones created here.
"""

import json
import os
import shutil
import subprocess
import tarfile
import threading
import time


CHUNK_TAR = "clustering.tar"   # name of the archive of a chunk: the same as the chunks already on disk and on the HPC


# --------------------------------------------------------------------------- remotes

class SshRemote:
    """HPC via ssh/scp/sbatch, with the same conventions as the offline filtering."""

    def __init__(self, remote_url, remote_temp_path, remote_results_path, pool_script_name, base_dir,
                 time_limit=None):
        import offline_sampling as osm
        self.osm = osm
        self.url, self.temp, self.results, self.script = remote_url, remote_temp_path, remote_results_path, pool_script_name
        self.base = base_dir          # sbatch starts from here: base of the sbatch and logs in base/logs
        # SLURM time limit per chunk (e.g. "02:00:00"), overrides the 24 h of the script:
        # short jobs fit in the gaps of the scheduler (change level1-campaign-hoad-capped).
        self.time_limit = time_limit

    def sbatch_command(self, name, time_limit=None):
        # time_limit: limit of this submission (change level2-time-limit-by-family, limit per family);
        # missing = the one of the remote
        limit = time_limit or self.time_limit
        opt = f"--time={limit} " if limit else ""
        return f"cd {self.base} && sbatch {opt}{self.script} {name}"

    def _ssh(self, cmd, timeout=60):
        return subprocess.check_output(
            self.osm.SSH_ENV_PREFIX + ["ssh"] + self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED.split() + [self.url, cmd],
            stderr=subprocess.STDOUT, timeout=timeout).decode()

    def ship(self, local_dir, name):
        """First submission: copies the chunk folder (which must not exist on the HPC)."""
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
        """Downloads the archive of the chunk (CHUNK_TAR); True if it is there."""
        rc = os.system(f"{self.osm.SSH_ENV_PREFIX_STR} scp {self.osm.SSH_MULTIPLEX_ARGS_STRINGIFIED} "
                       f"{self.url}:{self.results}/{name}/{CHUNK_TAR} {dest_tar}")
        return rc == 0 and os.path.isfile(dest_tar)


class LocalRemote:
    """Local 'HPC' for tests: runs the worker in a thread with a given simulator."""

    def __init__(self, root, simulate, workers=4, stop_after_first=None, kill_first=None, delay=None):
        self.root, self.simulate, self.workers = root, simulate, workers
        # delay: name -> seconds to wait before running, at the first submission (change
        # level2-fill-slots-fast-first: a later chunk returns before an earlier one, for tests)
        self.delay = dict(delay or {})
        self.stop_after_first = dict(stop_after_first or {})
        # kill_first: like stop_after_first, but without summary.json (job killed by walltime/scancel)
        self.kill_first = dict(kill_first or {})
        self.threads = {}
        self.time_limit = None
        # submissions with their limit, (name, limit), for tests (change level2-time-limit-by-family)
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
            # like selection_pool_job.sh (change level2-bigger-chunks): run.json at every exit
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


# --------------------------------------------------------------------------- a set

def _chunk_name(set_name, index):
    return f"{set_name}__c{index:03d}"


def _prepare_chunk(local_dir, name, candidates, set_cfg):
    """Prepares the folder of a NEW chunk (change interface-mutation-selection, design D11): if the
    chunk folder (local_dir or its parent folder chunks/<name>) already exists, error and no
    file touched. An incomplete chunk registry thus cannot overwrite a chunk on disk."""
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
    """Appends to dst the rows of src with (r, p) not yet present in dst (append-only)."""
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
    """True if a file of state/ (<id>.json) or of failed_logs/ (<id>__r<r>_p<p>.<ext>) belongs to one of the candidates."""
    for cid in ids:
        if filename == cid + ".json" or filename.startswith(cid + "__r"):
            return True
    return False


def _merge_tar(tar_path, set_dir, ids):
    """Extracts counts/state/summary of the chunk and copies them into the set, with the logs of the
    failed simulations (failed_logs/, change clustering-node-local-jobs). Returns the summary of the chunk.
    ids: the candidates of the chunk (change interface-mutation-selection, design D11): only their
    files are touched; a file of the archive of another candidate is an error and nothing is copied."""
    ids = list(ids)
    tmp = tar_path + ".d"            # temporary folder of this function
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
    # The counts are only ADDED (change level1-campaign-hoad-capped: the simulated data
    # are never deleted): only the rows (r, p) that the set file does not have yet are
    # appended; no row already present is removed or rewritten.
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
    """(completed simulations, {id: state}) for the candidates of a chunk, from the files already merged into the set."""
    from selection_chunk_worker import load_counts
    sims, statuses = 0, {}
    for cid in ids:
        sims += len(load_counts(os.path.join(set_dir, "counts", cid + ".jsonl")))
        p = os.path.join(set_dir, "state", cid + ".json")
        statuses[cid] = json.load(open(p))["status"] if os.path.isfile(p) else None
    return sims, statuses
