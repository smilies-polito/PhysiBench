#!/bin/bash
# Script di sottomissione per il backend "local-pool" della pipeline di
# sampling/filtering (offline_sampling.py --backend local-pool).
#
# Un job = UN CHUNK, cioe' centinaia/migliaia di simulazioni (subject,
# context), non una sola come in run_job.sh -- il client (offline_sampling.py)
# prepara gia' la cartella del chunk (config template, model_pool/, tasks.pickle)
# e la spedisce via scp PRIMA di sottomettere questo script, sullo stesso
# modello di run_job.sh/run_job_data_extraction.sh. Dentro il chunk, le
# simulazioni girano in parallelo con un pool di worker locali
# (local_pool_chunk_worker.py + local_pool_backend.py), ciascuna isolata in
# un proprio container apptainer/singularity con bind mount dedicato -- vedi
# local_pool_backend.run_isolated_simulation.
#
# --cpus-per-task va scelto in base al tipo di nodo/partizione target: il
# numero di worker si adatta comunque a runtime a quanto SLURM alloca
# davvero (SLURM_CPUS_PER_TASK, vedi local_pool_backend.compute_workers),
# quindi lo stesso script funziona senza modifiche su nodi con core count
# diversi.
#
# DA PERSONALIZZARE (come run_job.sh):
#   - le #SBATCH sotto (partizione, cpus-per-task, mem, time)
#   - "base" e "container_sif" qui sotto
#   - assicurarsi che python_tools_path contenga: local_pool_backend.py,
#     local_pool_chunk_worker.py, physiboss.py, initial_positions.py,
#     simulation_model_protocol.py (nessuno di questi richiede numpy/scipy,
#     girano con il python3 gia' presente nel container -- vedi
#     local_pool_chunk_worker.py, docstring in testa al file)

#SBATCH --job-name=PhysiBench_sampling_pool
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@300
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=PhysiBench_sampling_pool_%j.out
#SBATCH --error=PhysiBench_sampling_pool_%j.err

set -euo pipefail

base="/home/CHANGE_ME/masera/meta_model_rick"       # come in run_job.sh
# Container: la SANDBOX (cartella) se c'e', altrimenti il .sif. Sui nodi manca
# squashfuse, e con il .sif apptainer converte TUTTA l'immagine in una sandbox
# temporanea a ogni "apptainer exec" (due per simulazione): misurato il
# 2026-11-07, ~5 s di simulazione contro ~25 min di attesa per simulazione.
# La sandbox si costruisce una volta sola dal .sif:
#   apptainer build --sandbox ${base}/container_sandbox ${base}/container.sif
# (stessa soluzione usata per il filtraggio offline, ~/repo/PhysyBench).
if [ -d "${base}/container_sandbox" ]; then
    container_sif="${base}/container_sandbox"
else
    container_sif="${base}/container.sif"
fi
# Log del worker subito nel .out (senza buffer).
export PYTHONUNBUFFERED=1
# Solo i pacchetti Python del container, mai quelli di ~/.local (change interface-mutation-selection, D10).
export PYTHONNOUSERSITE=1
# Se container.sif cambia, la sandbox va ricostruita (rm -rf container_sandbox e
# di nuovo apptainer build): altrimenti girerebbe il simulatore vecchio. Il log
# del job stampa quale container e' stato usato.
python_tools_path="${base}/tools"                    # stesso path di PYTHON_TOOLS_PATH in run_job_data_extraction.sh
# Template di config da cui prepare_isolated_job costruisce ogni job dir.
# Nel container /opt/PhysiCell/config e' un symlink a /mounted/config, che
# esiste solo DURANTE la simulazione: non puo' fare da sorgente. Le immagini
# costruite dopo il fix lo hanno anche in /opt/physibench_config_template;
# questa variabile permette di aggiornarlo senza ricostruire il container.
export PHYSIBENCH_CONFIG_TEMPLATE="${base}/config_template"

chunk_name="${1:?Usage: sampling_pool_job.sh <chunk_name>}"
job_path="${base}/jobs/${chunk_name}"
result_path="${base}/results/${chunk_name}"
# Le simulazioni girano sul disco LOCALE del nodo, come nella selezione online
# (selection_pool_job.sh; change offline-dataset-simulations, design D7): sul
# disco condiviso tornano solo post_json/ (file per simulazione e tempi) e
# finished.ok di ogni simulazione, piu' i log delle fallite. L'output grezzo
# non lascia mai il nodo. PHYSIBENCH_NODE_TMP serve solo ai test (HPC finto).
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
    # Qualche tentativo: un processo appena ucciso puo' ancora chiudere file.
    for _ in 1 2 3 4 5; do
        rm -rf "$local_jobs" 2>/dev/null && break
        sleep 2
    done
    if [ -e "$local_jobs" ]; then
        echo "cleanup: ATTENZIONE, $local_jobs non rimossa" >&2
    else
        echo "cleanup: $local_jobs rimossa"
    fi
}

# --------------------------------------------------------------------------
# Sopravvivenza al walltime (SLURM uccide il job a tempo scaduto).
#
# --signal=B:TERM@300 fa arrivare un SIGTERM alla shell di batch 300 s prima
# del limite. Il worker gira in background con `wait`, cosi' il trap parte
# subito; on_term ferma il worker prima di raccogliere.
#
# harvest() sposta sotto result_path i job completati (ognuno ha il suo
# finished.ok), scrive run.json (nodo, inizio, fine, esito), impacchetta in UN
# tar post_json, marker, log delle fallite, marker .err delle fallite dopo i retry
# (il client li conta: change offline-dataset-failures-cell-cap, D1) e run.json,
# e cancella la cartella
# locale del nodo. La invoca ogni via d'uscita ed e' idempotente.
#
# Resta il caso senza rimedio locale: SIGKILL secco, crash del nodo, OOM. Li'
# non gira nessun trap; il client rileva il chunk morto via squeue e recupera
# da job_path/jobs, dove ci sono gia' solo i file da trattenere.
# --------------------------------------------------------------------------
harvested=0
harvest() {
    local reason="$1"
    local code="$2"
    if [ "$harvested" -eq 1 ]; then return 0; fi
    harvested=1
    printf '{"job": "%s", "node": "%s", "start": %s, "end": %s, "reason": "%s", "exit_code": %s}\n' \
        "${SLURM_JOB_ID:-}" "${SLURMD_NODENAME:-$(hostname)}" "$start_epoch" "$(date +%s)" "$reason" "$code" \
        > "$job_path/run.json" || echo "harvest: ATTENZIONE, run.json non scritto" >&2
    mkdir -p "$result_path/jobs"
    mv "$job_path"/jobs/* "$result_path/jobs/" 2>/dev/null || true
    # UN file invece di migliaia: con lo scp per-file il trasferimento costava
    # 18 volte il calcolo, perche' ogni file paga un round-trip SSH. Niente
    # 2>/dev/null: se il tar fallisce il client ricade sullo scp per-file, e
    # senza messaggio non si capirebbe perche'.
    if ( done_jobs=$(cd "$result_path/jobs" && ls -d */post_json */finished.ok 2>/dev/null || true)
         extra=$(cd "$job_path" && ls -d failed_logs run.json markers/*.err 2>/dev/null || true)
         tar -cf "$result_path/post_json.tar.tmp" -C "$result_path/jobs" $done_jobs -C "$job_path" $extra ) \
        && mv "$result_path/post_json.tar.tmp" "$result_path/post_json.tar"; then
        echo "harvest: post_json.tar creato ($(du -h "$result_path/post_json.tar" | cut -f1))"
    else
        echo "harvest: ATTENZIONE, tar fallito (exit $?) -- il client scarichera' file per file" >&2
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
    # Raccolta finale gia' in corso (harvested=1 lo mette harvest all'inizio): bash
    # ha eseguito il trap fra due suoi comandi. Si torna senza fermare niente e senza
    # uscire, e bash riprende la raccolta fino a marker e pulizia. Uscire qui la
    # lasciava a meta': niente marker, tar incompleto, cartella del nodo rimasta
    # (change pre-offline-fixes, D1). Se nemmeno 300 s bastano, SLURM uccide il job.
    if [ "$harvested" -eq 1 ]; then
        echo "SIGTERM ricevuto durante la raccolta finale: la lascio finire." >&2
        return 0
    fi
    echo "SIGTERM ricevuto (walltime imminente): fermo il worker, raccolgo i job completati ed esco." >&2
    if [ -n "$worker_pid" ]; then
        # Tutto il gruppo di processi del worker (setsid sotto), non solo il
        # worker: altrimenti le simulazioni in corso gli sopravvivono e
        # continuano a scrivere nella cartella locale mentre la si cancella.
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

# `set -e` e' disattivato attorno al wait: un worker fallito deve passare da
# harvest(), non far uscire la shell saltando il trap.
# Il worker gira SUL NODO, non dentro il container: dentro l'immagine non
# esiste nessun runtime container, e il worker ne lancia uno per ogni
# simulazione. Dipende solo dalla stdlib, per girare con il python3 del nodo.
# setsid: il worker e le simulazioni che lancia stanno in un gruppo di processi
# proprio (pgid = worker_pid), che on_term ferma per intero.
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
