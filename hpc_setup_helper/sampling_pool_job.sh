#!/bin/bash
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
#     local_pool_chunk_worker.py, physiboss.py, initial_positions.py,
#     simulation_model_protocol.py (none of these needs numpy/scipy,
#     they run with the python3 already in the container -- see
#     local_pool_chunk_worker.py, docstring at the top of the file)

#SBATCH --job-name=PhysiBench_sampling_pool
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@300
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=PhysiBench_sampling_pool_%j.out
#SBATCH --error=PhysiBench_sampling_pool_%j.err

set -euo pipefail

base="/home/CHANGE_ME/masera/meta_model_rick"       # as in run_job.sh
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
# If container.sif changes, the sandbox must be rebuilt (rm -rf container_sandbox and
# apptainer build again): otherwise the old simulator would run. The log
# of the job prints which container was used.
python_tools_path="${base}/tools"                    # same path as PYTHON_TOOLS_PATH in run_job_data_extraction.sh
# Config template from which prepare_isolated_job builds each job dir.
# In the container /opt/PhysiCell/config is a symlink to /mounted/config, which
# exists only DURING the simulation: it cannot be the source. Images
# built after the fix also have it in /opt/physibench_config_template;
# this variable allows updating it without rebuilding the container.
export PHYSIBENCH_CONFIG_TEMPLATE="${base}/config_template"

chunk_name="${1:?Usage: sampling_pool_job.sh <chunk_name>}"
job_path="${base}/jobs/${chunk_name}"
result_path="${base}/results/${chunk_name}"
# The simulations run on the LOCAL disk of the node, as in the online selection
# (selection_pool_job.sh; change offline-dataset-simulations, design D7): on the
# shared disk only post_json/ (per-simulation files and times) and the
# finished.ok of each simulation come back, plus the logs of the failed ones. The raw output
# never leaves the node. PHYSIBENCH_NODE_TMP is only for tests (fake HPC).
local_jobs="${PHYSIBENCH_NODE_TMP:-/tmp}/physibench_${SLURM_JOB_ID}"
start_epoch=$(date +%s)

echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Chunk: $chunk_name"
echo "Container: $container_sif"
echo "Local job dirs: $local_jobs"
echo "Started at: $(date)"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"

mkdir -p "$result_path"
rm -f "$result_path"/finished.ok "$result_path"/finished.err

cleanup_local() {
    # A few attempts: a process just killed can still close files.
    for _ in 1 2 3 4 5; do
        rm -rf "$local_jobs" 2>/dev/null && break
        sleep 2
    done
    if [ -e "$local_jobs" ]; then
        echo "cleanup: WARNING, $local_jobs not removed" >&2
    else
        echo "cleanup: $local_jobs removed"
    fi
}

# --------------------------------------------------------------------------
# Surviving the walltime (SLURM kills the job when time runs out).
#
# --signal=B:TERM@300 delivers a SIGTERM to the batch shell 300 s before
# the limit. The worker runs in the background with `wait`, so the trap fires
# at once; on_term stops the worker before harvesting.
#
# harvest() moves the completed jobs under result_path (each has its own
# finished.ok), writes run.json (node, start, end, outcome), packs into ONE
# tar the post_json, markers, logs of the failed ones, .err markers of those failed after the retries
# (the client counts them: change offline-dataset-failures-cell-cap, D1) and run.json,
# and deletes the
# local folder of the node. Every exit path calls it and it is idempotent.
#
# The case with no local remedy remains: plain SIGKILL, node crash, OOM.
# No trap runs there; the client detects the dead chunk via squeue and recovers
# from job_path/jobs, where only the files to keep are already present.
# --------------------------------------------------------------------------
harvested=0
harvest() {
    local reason="$1"
    local code="$2"
    if [ "$harvested" -eq 1 ]; then return 0; fi
    harvested=1
    printf '{"job": "%s", "node": "%s", "start": %s, "end": %s, "reason": "%s", "exit_code": %s}\n' \
        "${SLURM_JOB_ID:-}" "${SLURMD_NODENAME:-$(hostname)}" "$start_epoch" "$(date +%s)" "$reason" "$code" \
        > "$job_path/run.json" || echo "harvest: WARNING, run.json not written" >&2
    mkdir -p "$result_path/jobs"
    mv "$job_path"/jobs/* "$result_path/jobs/" 2>/dev/null || true
    # ONE file instead of thousands: with per-file scp the transfer cost
    # 18 times the computation, because every file pays an SSH round trip. No
    # 2>/dev/null: if the tar fails the client falls back to per-file scp, and
    # without a message it would not be clear why.
    if ( done_jobs=$(cd "$result_path/jobs" && ls -d */post_json */finished.ok 2>/dev/null || true)
         extra=$(cd "$job_path" && ls -d failed_logs run.json markers/*.err 2>/dev/null || true)
         tar -cf "$result_path/post_json.tar.tmp" -C "$result_path/jobs" $done_jobs -C "$job_path" $extra ) \
        && mv "$result_path/post_json.tar.tmp" "$result_path/post_json.tar"; then
        echo "harvest: post_json.tar created ($(du -h "$result_path/post_json.tar" | cut -f1))"
    else
        echo "harvest: WARNING, tar failed (exit $?) -- the client will download file by file" >&2
    fi
    if [ "$code" -eq 0 ]; then
        touch "$result_path/finished.ok"
    else
        echo "reason=${reason} exit_code=${code}" > "$result_path/finished.err"
    fi
    echo "Chunk $chunk_name harvested (${reason}, exit_code=${code}) at $(date)"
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
    if [ -n "$worker_pid" ]; then
        # The whole process group of the worker (setsid below), not just the
        # worker: otherwise the running simulations outlive it and
        # keep writing into the local folder while it is deleted.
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

# `set -e` is disabled around the wait: a failed worker must go through
# harvest(), not make the shell exit skipping the trap.
# The worker runs ON THE NODE, not inside the container: inside the image there is
# no container runtime, and the worker launches one for each
# simulation. It depends only on the stdlib, to run with the python3 of the node.
# setsid: the worker and the simulations it launches are in their own process
# group (pgid = worker_pid), which on_term stops as a whole.
setsid python3 "${python_tools_path}/local_pool_chunk_worker.py" \
        --chunk-dir "$job_path" \
        --pipeline sampling \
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
