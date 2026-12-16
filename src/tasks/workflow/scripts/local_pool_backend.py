"""
local_pool_backend.py
----------------------
Backend "local pool": runs many PhysiCell/PhysiBoSS simulations in
parallel with a thread pool inside ONE SINGLE SLURM job (a whole
node), instead of submitting one SLURM job per simulation. Same
principle used in tubulomodel for Morris/Sobol
(uq_physicell ModelAnalysisContext, parallel_method='inter-process',
num_workers~94): few "fat" jobs, each one fans out internally,
removing the scheduling overhead of hundreds of thousands of individual
submissions.

Isolation between concurrent simulations: every simulation runs inside
`apptainer exec --bind job_dir:/mounted container_sif ...`, where job_dir is
a PRIVATE directory for that simulation (never shared between workers).
In the container, /opt/PhysiCell/config and /opt/PhysiCell/output are symlinks
to /mounted/config and /mounted/output (see
hpc_setup_helper/remote_container.def) -- so concurrent workers never
step on each other, exactly as happens today when launching N separate
SLURM jobs, each with its own bind mount.

It is not an entry point: it is imported by offline_sampling.py and
data_extraction_hpc.py for the `--backend local-pool` branch. The
preparation of the isolated job_dir (config/, boolean network, XML) stays
in the respective modules physiboss.py/data_extraction_physiboss.py, to
reuse the same logic of "what to write in the XML" already shared with the
existing backends (serial local, remote-per-job).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple


def detect_container_runtime() -> str:
    """Same fallback already used in hpc_setup_helper/run_job_data_extraction.sh."""
    for runtime in ("apptainer", "singularity"):
        if shutil.which(runtime):
            return runtime
    raise RuntimeError(
        "No container runtime found (neither apptainer nor singularity) on the node."
    )


def compute_workers(omp_threads: int = 1, workers_arg: Optional[int] = None, reserved: int = 2) -> int:
    """
    Number of workers computed AT RUNTIME on the node that runs the job, not
    fixed: HPC nodes have different core counts, so the value cannot be decided
    in advance (unlike tubulomodel, which always runs on the same type of
    node and hardcodes --workers 94 in the sbatch).

    SLURM_CPUS_PER_TASK reflects the cores ACTUALLY allocated to THIS job
    (set by SLURM from --cpus-per-task) -- more reliable than
    os.cpu_count(), which on some clusters returns the physical cores of the node
    even if the job received fewer via cgroup/cpuset.

    omp_threads is the number of OpenMP threads that each simulation
    will use internally (in local-pool it must be forced to 1 in the preparation
    of the job dir, see physiboss.py/data_extraction_physiboss.py) -- it is needed
    to avoid over-subscription: N workers x M OpenMP threads must not
    exceed the available cores.
    """
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        total_cpus = int(slurm_cpus)
    else:
        try:
            total_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            total_cpus = os.cpu_count() or 1
    available = max(1, total_cpus - reserved)
    max_safe = max(1, available // max(1, omp_threads))
    workers = workers_arg if workers_arg is not None else max_safe
    return max(1, min(workers, max_safe))


def run_timed(cmd, stdout_path: str, stderr_path: str, timeout_seconds: Optional[int] = None):
    """Run cmd and return (exit_code, cpu_s, wall_s) of THAT process.

    The CPU time (user + system) is the one that os.wait4 reports for the child and
    its already collected descendants (the container): measured process by
    process, so it is correct even with many simulations in parallel in the
    same worker (change offline-dataset-simulations, design D7). Before, the
    local-pool backend recorded no time. exit_code is negative if the
    process was killed by a signal (also by the timeout)."""
    t0 = time.monotonic()
    with open(stdout_path, "w") as out, open(stderr_path, "w") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        timer = threading.Timer(timeout_seconds, proc.kill) if timeout_seconds else None
        if timer:
            timer.start()
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        finally:
            if timer:
                timer.cancel()
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    proc.returncode = code   # already collected with wait4: Popen must not wait for it again
    return code, usage.ru_utime + usage.ru_stime, time.monotonic() - t0


def write_cpu_time_csv(post_json_dir: str, suffix: str, timing: dict) -> str:
    """CPU_time_<suffix>.csv in the format of hpc_setup_helper/tools/postprocess_time.py
    (source,metric,value,unit,notes), plus the wall-clock time rows."""
    import csv
    sim_cpu, sim_wall = timing.get("sim", (0.0, 0.0))
    post_cpu, post_wall = timing.get("post", (0.0, 0.0))
    path = os.path.join(post_json_dir, f"CPU_time_{suffix}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "metric", "value", "unit", "notes"])
        w.writerow(["timers", "StepUserSys_sim", f"{sim_cpu:.3f}", "s", "user+sys (os.wait4)"])
        w.writerow(["timers", "StepUserSys_post", f"{post_cpu:.3f}", "s", "user+sys (os.wait4)"])
        w.writerow(["timers", "StepUserSys_total", f"{sim_cpu + post_cpu:.3f}", "s", "sum of steps"])
        w.writerow(["wall", "Wall_sim", f"{sim_wall:.3f}", "s", "elapsed"])
        w.writerow(["wall", "Wall_post", f"{post_wall:.3f}", "s", "elapsed"])
    return path


def run_isolated_simulation(
    job_dir: str,
    container_sif: str,
    container_runtime: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
    timing: Optional[dict] = None,
) -> bool:
    """
    timing: if given, receives timing["sim"] = (cpu_s, wall_s).

    Run ONE already prepared simulation (config/ inside job_dir, produced
    by prepare_isolated_job() in physiboss.py/data_extraction_physiboss.py)
    inside an isolated container, with the same command already used on the
    remote side in hpc_setup_helper/run_job_data_extraction.sh:

        apptainer exec --bind job_dir:/mounted container_sif \\
            bash -lc 'cd /opt/PhysiCell && ./project'

    Write job_dir/finished.ok or job_dir/finished.err (same convention
    as the markers already used on the remote side), so the caller can check them
    without having to run the simulation again.
    """
    runtime = container_runtime or detect_container_runtime()
    stdout_path = os.path.join(job_dir, "container_stdout.log")
    stderr_path = os.path.join(job_dir, "container_stderr.log")
    ok_marker = os.path.join(job_dir, "finished.ok")
    err_marker = os.path.join(job_dir, "finished.err")

    cmd = [
        runtime, "exec", "--env", "PYTHONNOUSERSITE=1", "--bind", f"{job_dir}:/mounted",
        container_sif, "bash", "-lc", "cd /opt/PhysiCell && ./project",
    ]
    try:
        code, cpu, wall = run_timed(cmd, stdout_path, stderr_path, timeout_seconds)
        if timing is not None:
            timing["sim"] = (cpu, wall)
        if code == 0:
            with open(ok_marker, "w") as f:
                f.write("exit_code=0\n")
            return True
        with open(err_marker, "w") as f:
            f.write(f"exit_code={code}\n")
        return False
    except Exception as e:
        with open(err_marker, "w") as f:
            f.write(f"exit_code=exception\n{e}\n")
        return False


def run_isolated_simulation_native(
    job_dir: str,
    project_bin: str,
    timeout_seconds: Optional[int] = None,
) -> bool:
    """
    Like run_isolated_simulation, but runs the PhysiCell/PhysiBoSS binary
    compiled NATIVELY (no container) instead of via apptainer/
    singularity -- for nodes/machines (e.g. a local server without
    Singularity/Apptainer installed, as verified during the development of
    physibench_pipeline_smoke_test) where the container is not available but
    project is already compiled locally (see README, "Manual Setup (Conda)").

    The isolation between concurrent workers is obtained here ONLY with the working
    directory (job_dir, produced by prepare_isolated_job -- it contains its own
    config/ and output/): the binary reads/writes relative paths
    (./config/..., ./output/...) so running it with cwd=job_dir makes it
    read/write inside the isolated folder, exactly as the bind-mount of the
    container does for the remote path -- verified
    empirically (two jobs with different protocols, run with the same
    project_bin but different cwd, produce distinct and correct outputs).
    """
    stdout_path = os.path.join(job_dir, "native_stdout.log")
    stderr_path = os.path.join(job_dir, "native_stderr.log")
    ok_marker = os.path.join(job_dir, "finished.ok")
    err_marker = os.path.join(job_dir, "finished.err")

    try:
        with open(stdout_path, "w") as out, open(stderr_path, "w") as err:
            result = subprocess.run([project_bin], cwd=job_dir, stdout=out, stderr=err, timeout=timeout_seconds)
        if result.returncode == 0:
            with open(ok_marker, "w") as f:
                f.write("exit_code=0\n")
            return True
        with open(err_marker, "w") as f:
            f.write(f"exit_code={result.returncode}\n")
        return False
    except subprocess.TimeoutExpired:
        with open(err_marker, "w") as f:
            f.write("exit_code=timeout\n")
        return False
    except Exception as e:
        with open(err_marker, "w") as f:
            f.write(f"exit_code=exception\n{e}\n")
        return False


def run_isolated_simulation_with_postprocess(
    job_dir: str,
    container_sif: str,
    python_tools_path: str,
    suffix: str = "SIM",
    container_runtime: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
) -> bool:
    """
    Like run_isolated_simulation, but also runs postprocess.py after the
    simulation -- same two-step sequence as
    hpc_setup_helper/run_job_data_extraction.sh (simulation, then
    postprocess that produces post_json/). Used by the local-pool backend of the
    extraction pipeline (data_extraction_hpc.py), which expects a
    post_json/ produced by postprocess.py, not the raw output. postprocess.py
    is not part of this repo (see README, "Python tools on the HPC") and
    must already be pre-deployed on the HPC at --python-tools-path, as for the
    existing remote-per-job backend.
    """
    timing: dict = {}
    ok = run_isolated_simulation(job_dir, container_sif, container_runtime, timeout_seconds, timing=timing)
    if not ok:
        return False
    runtime = container_runtime or detect_container_runtime()
    cmd = [
        runtime, "exec", "--cleanenv", "--env", "PYTHONNOUSERSITE=1", "--bind", f"{job_dir}:/mounted",
        container_sif, "python3", os.path.join(python_tools_path, "postprocess.py"),
        "--job-dir", "/mounted", "--suffix", suffix,
    ]
    try:
        code, cpu, wall = run_timed(cmd, os.path.join(job_dir, "postprocess_stdout.log"),
                                    os.path.join(job_dir, "postprocess_stderr.log"), timeout_seconds)
        timing["post"] = (cpu, wall)
        if code != 0:
            with open(os.path.join(job_dir, "finished.err"), "w") as f:
                f.write(f"postprocess exit_code={code}\n")
            return False
        # Times of the simulation and of the postprocess next to its files: they go
        # back to the client with the post_json (design D7).
        write_cpu_time_csv(os.path.join(job_dir, "post_json"), suffix, timing)
        return True
    except Exception as e:
        with open(os.path.join(job_dir, "finished.err"), "w") as f:
            f.write(f"postprocess exception\n{e}\n")
        return False


@dataclass
class PoolTask:
    task_id: str
    payload: object


@dataclass
class PoolResult:
    completed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)


def run_pool(
    tasks: List[PoolTask],
    run_one_fn: Callable[[PoolTask], bool],
    workers: int,
    done_marker_dir: str,
    max_retries: int = 1,
    progress_every: int = 50,
) -> PoolResult:
    """
    Thread pool orchestrator for a chunk of simulations.

    Resumability (explicit requirement: do not lose simulations already done
    if the chunk is interrupted by walltime/crash and resubmitted): before
    running a task, it checks whether `done_marker_dir/{task_id}.ok` already
    exists and skips it. Each worker writes a DISTINCT marker
    file per task, so no lock is needed (unlike
    a shared log written by several threads).

    It does not use multiprocessing: every task blocks on subprocess.run (it releases
    the GIL while waiting), so threads are enough and avoid the pickling
    overhead of a ProcessPoolExecutor.
    """
    os.makedirs(done_marker_dir, exist_ok=True)

    def _marker_path(task_id: str, ok: bool) -> str:
        return os.path.join(done_marker_dir, f"{task_id}.{'ok' if ok else 'err'}")

    def _already_done(task_id: str) -> bool:
        return os.path.exists(_marker_path(task_id, ok=True))

    def _run_with_retry(task: PoolTask) -> Tuple[str, bool]:
        attempt = 0
        success = False
        while attempt <= max_retries and not success:
            success = run_one_fn(task)
            attempt += 1
        marker = _marker_path(task.task_id, ok=success)
        with open(marker, "w") as f:
            f.write(f"attempts={attempt}\n")
        return task.task_id, success

    result = PoolResult()
    already_done_ids = [t.task_id for t in tasks if _already_done(t.task_id)]
    pending = [t for t in tasks if t.task_id not in already_done_ids]
    if already_done_ids:
        print(f"[local_pool] {len(already_done_ids)}/{len(tasks)} tasks already completed "
              f"(resume), running the remaining {len(pending)}.")
    result.completed.extend(already_done_ids)

    done_count = len(already_done_ids)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_with_retry, t): t for t in pending}
        for future in concurrent.futures.as_completed(futures):
            task_id, success = future.result()
            done_count += 1
            if success:
                result.completed.append(task_id)
            else:
                result.failed.append(task_id)
            if done_count % progress_every == 0 or done_count == len(tasks):
                print(f"[local_pool] {done_count}/{len(tasks)} completed "
                      f"({len(result.failed)} failed)")

    return result


# ==================== CLIENT: retrieval of a chunk ====================
# Used by offline_sampling.py and data_extraction_hpc.py (client side), with the
# same scheme as the online selection (design D7): one tar per chunk.

def download_chunk_tar(scp_fn, remote_tar: str, local_tar: str, dest_dir: str,
                       attempts: int = 4, wait_seconds: int = 5, extract: bool = True) -> bool:
    """Download the tar of a chunk with scp_fn(remote, local) and unpack it in dest_dir.
    False if the tar does not arrive: the caller falls back on the per-file scp.
    extract=False: leave it in local_tar without unpacking it; the caller reads and
    deletes it (offline, change offline-compact-chunk-storage D7)."""
    for attempt in range(attempts):
        scp_fn(remote_tar, local_tar)
        if os.path.isfile(local_tar) and os.path.getsize(local_tar) > 0:
            break
        if attempt < attempts - 1:
            time.sleep(wait_seconds)
    else:
        return False
    if not extract:
        return True
    import tarfile
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(local_tar) as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:      # Python < 3.12
            tf.extractall(dest_dir)
    os.remove(local_tar)
    return True


# Chunk folders on the HPC (change pre-offline-fixes, D3-D5). They are deleted when
# the HPC has no cell_data that is missing locally. With the tar downloaded and unpacked
# this is true by construction: harvest() puts in the tar every job with finished.ok, and
# the tar appears only complete (written as .tmp and renamed). The missing simulations
# were not produced (failed, or interrupted by the walltime). Without a tar (job killed
# without harvest) ONE ssh call per chunk is enough, which lists the cell_data left on the HPC.
REMOTE_LIST_END = "__physibench_list_end__"


def remote_cell_jobs_command(remote_dirs: List[str]) -> str:
    """Remote command that lists the cell_data under the jobs/ folders of the chunk, with a
    final check line: without it, a failed ssh would look like "no file"."""
    dirs = " ".join(f'"{d}"' for d in remote_dirs)
    return (f"for d in {dirs}; do [ -d \"$d\" ] && find \"$d\" -path '*/post_json/cell_data_*'; done; "
            f"echo {REMOTE_LIST_END}")


def parse_remote_cell_jobs(returncode: int, stdout: str) -> Optional[set]:
    """Names of the jobs with a cell_data on the HPC; None if the call did not succeed."""
    if returncode != 0 or REMOTE_LIST_END not in stdout:
        return None
    jobs = set()
    for line in stdout.splitlines():
        parts = line.strip().split("/")
        if len(parts) >= 3 and parts[-2] == "post_json":
            jobs.add(parts[-3])
    return jobs


def remote_dirs_removable(tar_ok: bool, missing_jobs: List[str],
                          list_remote_cell_jobs: Callable[[], Optional[set]]) -> Tuple[bool, str]:
    """(can be deleted, reason). list_remote_cell_jobs is called only without a tar and
    with missing simulations: in the normal case no extra call to the HPC."""
    if not missing_jobs:
        return True, "all expected cell_data are local"
    if tar_ok:
        return True, (f"{len(missing_jobs)} simulations not produced (failed or interrupted), "
                      f"archive retrieved: nothing else is left on the HPC")
    on_hpc = list_remote_cell_jobs()
    if on_hpc is None:
        return False, "remote listing failed"
    left = sorted(set(missing_jobs) & on_hpc)
    if left:
        return False, f"{len(left)} cell_data missing locally are still on the HPC (e.g. {left[:3]})"
    return True, f"{len(missing_jobs)} missing simulations, none on the HPC"


def keep_chunk_records(local_jobs: str, records_dir: str) -> None:
    """run.json, failed_logs/ and markers/ (only the .err: the simulations failed after the
    retries of the chunk) of a chunk, arrived in the tar, into records_dir; then remove the
    folder of the unpacked files: locally only the results remain."""
    os.makedirs(records_dir, exist_ok=True)
    for name in ("run.json", "failed_logs", "markers"):
        src = os.path.join(local_jobs, name)
        if os.path.exists(src):
            dst = os.path.join(records_dir, name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
    shutil.rmtree(local_jobs, ignore_errors=True)



def claim_chunk_attempt(records_root: str, prefix: str) -> int:
    """Number of the next attempt of the chunk `prefix` (remote name `<prefix>_a<n>`).

    The counter is saved in <records_root>/chunk_attempts.json BEFORE the
    submission, so a restarted client never reuses a name already given: before, it
    restarted from a0 and the new chunk overwrote the records of the old one (losing the
    .err, hence the count of failures) and ended up in the remote folders left over
    from the old one. It also counts the records already present (work dir from before the counter)."""
    os.makedirs(records_root, exist_ok=True)
    path = os.path.join(records_root, "chunk_attempts.json")
    try:
        with open(path) as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    seen = [state.get(prefix, -1)]
    for name in os.listdir(records_root):
        if name.startswith(prefix + "_a") and name[len(prefix) + 2:].isdigit():
            seen.append(int(name[len(prefix) + 2:]))
    n = max(seen) + 1
    state[prefix] = n
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return n


# Failures in offline and extraction (change offline-dataset-failures-cell-cap, D2).
# A simulation failed in a chunk if that chunk has its final .err marker
# (written by run_pool after the internal retries). A simulation with no result and no
# .err did not start (walltime, job killed) and does not count. With MAX_CHUNK_FAILURES
# failed chunks the simulation is abandoned: the first time plus ONE repetition.
MAX_CHUNK_FAILURES = 2


def _last_line(path: str) -> str:
    try:
        with open(path, errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError:
        return ""
    return lines[-1][:300] if lines else ""


def chunk_failures(records_root: str) -> dict:
    """{job: {"attempts": n, "reason": str}} from the chunk records kept on the client,
    records_root/<chunk>/markers/<job>.err. Derived from disk: a restarted client
    finds the same counts (spec chunk-fault-tolerance). The reason is
    the last line of finished.err in the most recent record in which the simulation
    failed (exit code, or the last line of the traceback)."""
    out = {}
    if not os.path.isdir(records_root):
        return out
    records = []
    for rec in os.listdir(records_root):
        mdir = os.path.join(records_root, rec, "markers")
        if os.path.isdir(mdir):
            records.append((os.path.getmtime(mdir), rec, mdir))
    for _, rec, mdir in sorted(records):
        for fname in os.listdir(mdir):
            if not fname.endswith(".err"):
                continue
            job = fname[:-len(".err")]
            entry = out.setdefault(job, {"attempts": 0, "reason": ""})
            entry["attempts"] += 1
            reason = _last_line(os.path.join(records_root, rec, "failed_logs", f"{job}.finished.err"))
            entry["reason"] = reason or entry["reason"] or "fallita (finished.err assente)"
    return out


def abandoned_simulations(records_root: str, max_chunk_failures: int = MAX_CHUNK_FAILURES) -> dict:
    """The simulations failed in at least max_chunk_failures chunks: they are not resubmitted."""
    return {job: e for job, e in chunk_failures(records_root).items() if e["attempts"] >= max_chunk_failures}


def write_abandoned_csv(path: str, rows) -> None:
    """rows: (model, simulation, attempts, reason). Rewritten at the end of every run."""
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "simulation", "chunk_attempts", "reason"])
        for row in rows:
            w.writerow(row)


def write_done_file(path: str, info: dict) -> None:
    """Completion marker of a stage (D7): the only Snakemake output of the rule,
    written last and only when the plan is complete."""
    import json
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1)
    os.replace(tmp, path)
