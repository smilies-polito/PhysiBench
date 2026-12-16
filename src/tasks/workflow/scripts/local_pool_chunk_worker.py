"""
local_pool_chunk_worker.py
----------------------------
Entry point run INSIDE the SLURM job of a chunk (local-pool backend),
on the assigned HPC node -- invoked by sampling_pool_job.sh/
extraction_pool_job.sh, not by the user directly. It reads tasks.pickle
(prepared client-side by offline_sampling.py/data_extraction_hpc.py with
`--backend local-pool`), runs the simulations assigned to this chunk with
a pool of local workers (local_pool_backend.run_pool) and writes the results
in the same structure that the client expects to find after the scp back.

It depends ONLY on modules that do not require numpy/scipy (physiboss.py,
data_extraction_physiboss.py, initial_positions.py, local_pool_backend.py,
stdlib) -- offline_sampling.py/data_extraction_hpc.py themselves import
numpy at module level (for Context.get_random_vector / the grid),
so they are not imported here: the PhysiBench container (see
hpc_setup_helper/remote_container.def) installs python3 via apt but does not
guarantee numpy, and it is not needed anyway to run the simulations
of a chunk already planned by the client.

Deploy: it must be copied to the HPC together with physiboss.py, data_extraction_physiboss.py,
initial_positions.py, local_pool_backend.py, in the same path
(--python-tools-path), on the same model already used for
postprocess.py/postprocess_time.py (see README, section "Python tools on
the HPC").
"""

import argparse
import gzip
import json
import os
import pickle
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import local_pool_backend as lpb


FAILED_LOG_BYTES = 64 * 1024
FAILED_LOGS = ("container_stdout.log", "container_stderr.log",
               "postprocess_stdout.log", "postprocess_stderr.log", "finished.err")


def keep_failed_logs(chunk_dir: str, job_dir: str, job_name: str) -> None:
    """The last 64 KB of the logs of a failed simulation in chunk_dir/failed_logs/,
    before its folder on the node disk is deleted (like
    selection_chunk_worker.keep_failed_logs in the online selection)."""
    out_dir = os.path.join(chunk_dir, "failed_logs")
    os.makedirs(out_dir, exist_ok=True)
    for src in FAILED_LOGS:
        try:
            with open(os.path.join(job_dir, src), "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - FAILED_LOG_BYTES))
                data = f.read()
        except OSError:
            continue
        with open(os.path.join(out_dir, f"{job_name}.{src}"), "wb") as f:
            f.write(data)


# Message that main.cpp writes when it stops the simulation at the cell cap
# (the same as replicate_rule.CELL_CAP_MARKER, repeated here because the worker
# imports only standard library modules).
CELL_CAP_MARKER = "The number of live cells exceeds the maximum allowed"


def write_run_info(job_dir: str, job_name: str) -> None:
    """post_json/run_info_<job>.json: how the simulation stopped and how many frames
    its cell_data has (change offline-dataset-failures-cell-cap, D4).
      stop      "cell_cap" if the simulator wrote the cap message, otherwise "end"
      n_frames  frames in the cell_data, which contains only the written frames (no padding)
    The number of frames alone is not enough: at the stop the simulator writes one more
    frame, so a stopped simulation can have 37 or 38."""
    stop = "end"
    try:
        with open(os.path.join(job_dir, "container_stdout.log"), errors="replace") as f:
            if any(CELL_CAP_MARKER in line for line in f):
                stop = "cell_cap"
    except OSError:
        pass
    post = os.path.join(job_dir, "post_json")
    with gzip.open(os.path.join(post, f"cell_data_{job_name}.json.gz"), "rt", encoding="utf-8") as f:
        n_frames = len(json.load(f))
    with open(os.path.join(post, f"run_info_{job_name}.json"), "w") as f:
        json.dump({"stop": stop, "n_frames": n_frames}, f)


def run_on_node(chunk_dir: str, jobs_root: str, job_name: str, prepare, run) -> bool:
    """One simulation on the local disk of the node, like the online selection
    (change offline-dataset-simulations, design D7).

    The simulation and the postprocess run in jobs_root/<job>; on the shared
    disk, in chunk_dir/jobs/<job>/, only post_json/ (per-simulation files and
    times) and, last, finished.ok are copied. A failed simulation leaves only
    the tail of its logs. The folder on the node, with the raw output, is
    deleted at once, whether it succeeded or not."""
    local = os.path.join(jobs_root, job_name)
    shutil.rmtree(local, ignore_errors=True)
    try:
        try:
            prepare(local)
            ok = run(local)
            if ok:
                write_run_info(local, job_name)
        except Exception:
            # An exception (e.g. in the preparation) is a failed simulation, not
            # a crash of the worker: the traceback ends up among the kept logs.
            import traceback
            os.makedirs(local, exist_ok=True)
            with open(os.path.join(local, "finished.err"), "a") as f:
                f.write(traceback.format_exc())
            ok = False
        if ok:
            dst = os.path.join(chunk_dir, "jobs", job_name)
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            shutil.copytree(os.path.join(local, "post_json"), os.path.join(dst, "post_json"))
            shutil.copy2(os.path.join(local, "finished.ok"), os.path.join(dst, "finished.ok"))
        else:
            keep_failed_logs(chunk_dir, local, job_name)
        return ok
    finally:
        shutil.rmtree(local, ignore_errors=True)


def _run_sampling_task(chunk_dir: str, pool_path: str, container_sif: str,
                        python_tools_path: str, jobs_root: str):
    """Simulate AND post-process, like the extraction branch: the filtering scores
    and the dataset both read the cell_data of the post_json."""
    import physiboss

    def run_one(task: "lpb.PoolTask") -> bool:
        job_name, model, protocol, sim_params, random_seed = task.payload
        return run_on_node(
            chunk_dir, jobs_root, job_name,
            lambda d: physiboss.LocalPhysiboss.prepare_isolated_job(
                d, model, protocol, sim_params, pool_path, random_seed=random_seed),
            lambda d: lpb.run_isolated_simulation_with_postprocess(
                d, container_sif, python_tools_path, suffix=job_name))

    return run_one


def _run_extraction_task(chunk_dir: str, pool_path: str, container_sif: str, python_tools_path: str,
                          jobs_root: str):
    import data_extraction_physiboss as dep

    def run_one(task: "lpb.PoolTask") -> bool:
        job_name, model, protocol, sim_params, random_seed = task.payload
        base_path = os.path.join(pool_path, model.boolean_family, model.boolean_model)
        return run_on_node(
            chunk_dir, jobs_root, job_name,
            lambda d: dep.Physiboss.prepare_isolated_job(
                d, model, protocol, sim_params, base_path, random_seed=random_seed),
            lambda d: lpb.run_isolated_simulation_with_postprocess(
                d, container_sif, python_tools_path, suffix=job_name))

    return run_one


def main():
    parser = argparse.ArgumentParser(description="Local-pool chunk worker (run inside a SLURM job)")
    parser.add_argument("--chunk-dir", required=True, help="Chunk folder (tasks.pickle + model_pool/ already present)")
    parser.add_argument("--pipeline", required=True, choices=["sampling", "extraction"])
    parser.add_argument("--container-sif", required=True)
    parser.add_argument("--python-tools-path", default=None,
                         help="Required by both pipelines: postprocess.py runs on the node, "
                              "both for the extraction and for the sampling (the runs reused as "
                              "simulations 1-215 of the dataset)")
    parser.add_argument("--jobs-root", required=True,
                        help="Folder on the LOCAL disk of the node where the simulations run "
                             "(design D7); the pool script deletes it at the end of the chunk")
    parser.add_argument("--workers", type=int, default=None, help="Explicit override; default: computed from SLURM_CPUS_PER_TASK")
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()

    if not args.python_tools_path:
        parser.error("--python-tools-path is required (postprocess.py, both pipelines)")

    with open(os.path.join(args.chunk_dir, "tasks.pickle"), "rb") as f:
        raw_tasks = pickle.load(f)

    tasks = [lpb.PoolTask(task_id=t[0], payload=t) for t in raw_tasks]
    pool_path = os.path.join(args.chunk_dir, "model_pool")

    if args.pipeline == "sampling":
        run_one = _run_sampling_task(args.chunk_dir, pool_path, args.container_sif,
                                      args.python_tools_path, args.jobs_root)
    else:
        run_one = _run_extraction_task(args.chunk_dir, pool_path, args.container_sif, args.python_tools_path,
                                        args.jobs_root)
    os.makedirs(args.jobs_root, exist_ok=True)

    # Force omp_num_threads=1 per simulation (the sim_params already pickled by the
    # client should have it, but we do not rely only on that): the
    # worker computation below assumes 1 thread/simulation.
    workers = lpb.compute_workers(omp_threads=1, workers_arg=args.workers)
    print(f"[chunk_worker] pipeline={args.pipeline} chunk_dir={args.chunk_dir} "
          f"n_tasks={len(tasks)} workers={workers}")

    result = lpb.run_pool(
        tasks, run_one, workers=workers,
        done_marker_dir=os.path.join(args.chunk_dir, "markers"),
        max_retries=args.max_retries,
    )

    summary_path = os.path.join(args.chunk_dir, "summary.json")
    import json
    with open(summary_path, "w") as f:
        json.dump({"completed": result.completed, "failed": result.failed}, f)

    print(f"[chunk_worker] done: {len(result.completed)} completed, {len(result.failed)} failed")
    # The chunk is considered "executed" even with some permanent per-task
    # failure (already retried max_retries times): it is the client,
    # comparing the markers with the expected total, that decides whether
    # to resubmit the whole chunk or to accept the remaining failures.
    return 0


if __name__ == "__main__":
    sys.exit(main())
