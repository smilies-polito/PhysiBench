#!/bin/bash
# Submission script for the chunks of the two-level CLUSTERING
# (change two-level-signature-clustering, selection_hpc.py). Derived from
# sampling_pool_job.sh: only the launched worker changes
# (selection_chunk_worker.py, which applies the Hoad rule on the node) and what
# harvest() collects (counts and candidate state, not post_json).
#
# Original text of sampling_pool_job.sh, also valid here:
# Submission script for the "local-pool" backend of the pipeline of
# sampling/filtering (offline_sampling.py --backend local-pool).
#
# One job = ONE CHUNK, i.e. hundreds/thousands of simulations (subject,
# context), not a single one as in run_job.sh -- the client (offline_sampling.py)
# already prepares the chunk folder (config template, model_pool/, tasks.pickle)
# and sends it via scp BEFORE submitting this script, on the same
# model as run_job.sh/run_job_data_extraction.sh. Inside the chunk, the
# simulations run in parallel with a pool of local workers
# (local_pool_chunk_worker.py + local_pool_backend.py), each isolated in
# its own apptainer/singularity container with a dedicated bind mount -- see
# local_pool_backend.run_isolated_simulation.
#
# --cpus-per-task must be chosen according to the target node/partition type: the
# number of workers adapts at runtime to what SLURM actually allocates
# (SLURM_CPUS_PER_TASK, see local_pool_backend.compute_workers),
# so the same script works unchanged on nodes with different core
# counts.
#
# TO CUSTOMISE (as in run_job.sh):
#   - the #SBATCH lines below (partition, cpus-per-task, mem, time)
#   - "base" and "container_sif" below
#   - make sure python_tools_path contains: local_pool_backend.py,
#     selection_chunk_worker.py, replicate_rule.py, physiboss.py,
#     initial_positions.py, simulation_model_protocol.py, sector_counts.py, postprocess.py (none of these needs numpy/scipy,
#     they run with the python3 already in the container -- see
#     local_pool_chunk_worker.py, docstring at the top of the file)

#SBATCH --job-name=PhysiBench_selection_pool
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@300
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# Logs inside BASE/logs: the client runs sbatch from BASE (cd BASE && sbatch ...),
# and the relative paths of --output/--error start from the submission
# folder. SLURM does not create the folder: BASE/logs must exist.
#SBATCH --output=logs/PhysiBench_selection_pool_%j.out
#SBATCH --error=logs/PhysiBench_selection_pool_%j.err

set -euo pipefail

# BASE = folder from which the client runs sbatch (selection_hpc.SshRemote.submit).
base="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set: submit with cd BASE && sbatch selection_pool_job.sh <chunk>}"
# Container: the SANDBOX (folder) if present, otherwise the .sif. The nodes lack
# squashfuse, and with the .sif apptainer converts the WHOLE image into a temporary
# sandbox at every "apptainer exec" (two per simulation): measured on
# 2026-11-07, ~5 s of simulation against ~25 min of waiting per simulation.
# The sandbox is built only once from the .sif:
#   apptainer build --sandbox ${base}/container_sandbox ${base}/container.sif
# (same solution used for the offline filtering, ~/repo/PhysyBench).
if [ -d "${base}/container_sandbox" ]; then
    container_sif="${base}/container_sandbox"
else
    container_sif="${base}/container.sif"
fi
# Worker log straight into the .out (unbuffered).
export PYTHONUNBUFFERED=1
# Only the Python packages of the container, never those in ~/.local (change interface-mutation-selection, D10).
export PYTHONNOUSERSITE=1
python_tools_path="${base}/tools"                    # same path as PYTHON_TOOLS_PATH in run_job_data_extraction.sh
# Config template from which prepare_isolated_job builds each job dir.
# In the container /opt/PhysiCell/config is a symlink to /mounted/config, which
# exists only DURING the simulation: it cannot be the source. Images
# built after the fix also have it in /opt/physibench_config_template;
# this variable allows updating it without rebuilding the container.
export PHYSIBENCH_CONFIG_TEMPLATE="${base}/config_template"

chunk_name="${1:?Usage: selection_pool_job.sh <chunk_name>}"
job_path="${base}/jobs/${chunk_name}"
result_path="${base}/results/${chunk_name}"
# Simulation job dir on the LOCAL disk of the node, not on NFS (change
# clustering-node-local-jobs). Measured on 2026-11-10 on compute-4-7, dt 1.0:
# cell_cycle__I069 p0 5.0 s local, 7.9 s on BeeGFS, 12.6 s on NFS;
# cell_cycle__I090 p22 12.4 / 19.4 / 35.6 s. The cost is the I/O of PhysiCell
# during the run (even without saving frames on NFS it stays slow). Counts and state
# stay in job_path (NFS); $TMPDIR on Legion is not set.
local_jobs="${PHYSIBENCH_NODE_TMP:-/tmp}/physibench_${SLURM_JOB_ID}"   # PHYSIBENCH_NODE_TMP only for tests (fake HPC)

# Start of the run, for run.json (change level2-bigger-chunks).
start_epoch=$(date +%s)

echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Chunk: $chunk_name"
echo "Container: $container_sif"
echo "Local job dirs: $local_jobs"
echo "Started at: $(date)"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"

mkdir -p "$result_path"
# Markers of a previous submission of the same chunk: removed, the client
# must read only those of this one.
rm -f "$result_path"/finished.ok "$result_path"/finished.err

# --------------------------------------------------------------------------
# Surviving the walltime (critical case: SLURM kills the job when time runs out).
#
# --signal=B:TERM@300 delivers a SIGTERM to the batch shell 300 s before
# the limit. The worker therefore runs in the background with `wait`: a command in
# the foreground would block the trap until its own end, i.e. until the
# SIGKILL, and the trap would be useless.
#
# harvest() moves the already completed jobs under result_path (each has its own
# per-task finished.ok, independent of the chunk outcome) and writes the chunk
# marker. Every exit path calls it -- normal end, error, SIGTERM from
# walltime -- and it is idempotent, so the client always finds the work done
# and resubmits only what is really missing.
#
# The case with no local remedy remains: plain SIGKILL, node crash, OOM.
# No trap runs there; the client covers it: it detects the dead chunk
# via squeue and also recovers from job_path/jobs.
# --------------------------------------------------------------------------
cleanup_local() {
    rm -rf "$local_jobs" && echo "cleanup: $local_jobs removed"
}

harvested=0
harvest() {
    local reason="$1"
    local code="$2"
    if [ "$harvested" -eq 1 ]; then return 0; fi
    harvested=1
    # run.json (change level2-bigger-chunks): job, node, start, end, reason and code of THIS
    # run, written at every exit, walltime included (summary.json is written only by a worker that got
    # to the end). The client uses it for the times of each run and to recognise an archive left over from
    # a previous run (different job).
    printf '{"job": "%s", "node": "%s", "start": %s, "end": %s, "reason": "%s", "exit_code": %s}\n' \
        "${SLURM_JOB_ID:-}" "${SLURMD_NODENAME:-$(hostname)}" "$start_epoch" "$(date +%s)" "$reason" "$code" \
        > "$job_path/run.json" || echo "harvest: WARNING, run.json not written" >&2
    # The worker writes counts and state INSIDE job_path as it goes (one line per
    # completed simulation): the resubmitted chunk restarts from there. Here a
    # copy is made into a single archive for the client.
    if ( cd "$job_path" && tar -cf "$result_path/clustering.tar.tmp" counts state $(ls -d summary.json failed_logs run.json 2>/dev/null) ) \
        && mv "$result_path/clustering.tar.tmp" "$result_path/clustering.tar"; then
        echo "harvest: clustering.tar created ($(du -h "$result_path/clustering.tar" | cut -f1))"
    else
        echo "harvest: WARNING, tar failed (exit $?)" >&2
    fi
    if [ "$code" -eq 0 ]; then
        touch "$result_path/finished.ok"
    else
        echo "reason=${reason} exit_code=${code}" > "$result_path/finished.err"
    fi
    echo "Chunk $chunk_name harvested (${reason}, exit_code=${code}) at $(date)"
    # The local root is deleted AFTER the archive, and with the worker stopped (on_term stops it
    # before calling harvest): a running simulation that lost its
    # job dir could be recorded as failed and wrongly cause the
    # candidate to be discarded. harvest() runs on every exit path, so does the cleanup.
    cleanup_local
}

worker_pid=""
on_term() {
    # Final harvest already in progress (harvest sets harvested=1 at the start): bash
    # ran the trap between two of its commands. We return without stopping anything and without
    # exiting, and bash resumes the harvest through marker and cleanup. Exiting here
    # left it half done: no marker, incomplete tar, node folder left behind
    # (change pre-offline-fixes, D1). If even 300 s are not enough, SLURM kills the job.
    if [ "$harvested" -eq 1 ]; then
        echo "SIGTERM received during the final harvest: letting it finish." >&2
        return 0
    fi
    echo "SIGTERM received (walltime imminent): stopping the worker, harvesting the completed jobs and exiting." >&2
    # The worker stops before the archive: running simulations are not
    # recorded and are redone with the same seed at resubmission.
    if [ -n "$worker_pid" ]; then
        # The whole process group of the worker (setsid below), not just the
        # worker: otherwise the running simulations outlive it, hold the
        # cores and rewrite into the local folder while it is deleted, so it stays
        # in the /tmp of the node (change pre-offline-fixes, D9; as in sampling/extraction).
        kill -TERM -- "-$worker_pid" 2>/dev/null || kill -TERM "$worker_pid" 2>/dev/null || true
        wait "$worker_pid" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-$worker_pid" 2>/dev/null || true
    fi
    harvest "walltime" 143
    exit 143
}
trap on_term TERM
trap 'harvest "exit" $?' EXIT

if command -v apptainer >/dev/null 2>&1; then
    CONTAINER_RUNTIME="apptainer"
elif command -v singularity >/dev/null 2>&1; then
    CONTAINER_RUNTIME="singularity"
else
    echo "ERROR: neither apptainer nor singularity is available on this node." >&2
    exit 127
fi

# The already completed (subject,context) jobs have their own finished.ok inside
# job_path/jobs/<job_name>/ regardless of the outcome of the worker as a
# whole -- harvest() moves them under result_path anyway and the client
# resubmits only what is missing.
#
# `set -e` is disabled around the wait: a failed worker must go through
# harvest(), not make the shell exit skipping the trap.
# The worker runs ON THE NODE, not inside the container: inside the image there is
# no container runtime, and the worker launches one for each
# simulation (run_isolated_simulation). Nesting apptainer is not
# possible. It depends only on the stdlib precisely so that it can run with the
# system python3 of the node -- no numpy/scipy required.
# setsid: the worker and the simulations it launches are in their own process
# group (pgid = worker_pid), which on_term stops as a whole.
setsid python3 "${python_tools_path}/selection_chunk_worker.py" \
        --chunk-dir "$job_path" \
        --container-sif "$container_sif" \
        --python-tools-path "$python_tools_path" \
        --jobs-root "$local_jobs" &
worker_pid=$!
set +e
wait "$worker_pid"
exit_code=$?
set -e

harvest "done" "$exit_code"
exit "$exit_code"
