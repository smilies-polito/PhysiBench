#!/bin/bash
# Script di sottomissione per i chunk del CLUSTERING a due livelli
# (change two-level-signature-clustering, selection_hpc.py). Ricavato da
# sampling_pool_job.sh: cambiano solo il worker lanciato
# (selection_chunk_worker.py, che applica la regola di Hoad sul nodo) e cio'
# che harvest() raccoglie (conteggi e stato dei candidati, non post_json).
#
# Testo originale di sampling_pool_job.sh, valido anche qui:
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
#     selection_chunk_worker.py, replicate_rule.py, physiboss.py,
#     initial_positions.py, simulation_model_protocol.py, sector_counts.py, postprocess.py (nessuno di questi richiede numpy/scipy,
#     girano con il python3 gia' presente nel container -- vedi
#     local_pool_chunk_worker.py, docstring in testa al file)

#SBATCH --job-name=PhysiBench_selection_pool
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@300
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# Log dentro BASE/logs: il client lancia sbatch da BASE (cd BASE && sbatch ...),
# e i percorsi relativi di --output/--error partono dalla cartella di
# sottomissione. SLURM non crea la cartella: BASE/logs deve esistere.
#SBATCH --output=logs/PhysiBench_selection_pool_%j.out
#SBATCH --error=logs/PhysiBench_selection_pool_%j.err

set -euo pipefail

# BASE = cartella da cui il client lancia sbatch (selection_hpc.SshRemote.submit).
base="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set: submit with cd BASE && sbatch selection_pool_job.sh <chunk>}"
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
python_tools_path="${base}/tools"                    # stesso path di PYTHON_TOOLS_PATH in run_job_data_extraction.sh
# Template di config da cui prepare_isolated_job costruisce ogni job dir.
# Nel container /opt/PhysiCell/config e' un symlink a /mounted/config, che
# esiste solo DURANTE la simulazione: non puo' fare da sorgente. Le immagini
# costruite dopo il fix lo hanno anche in /opt/physibench_config_template;
# questa variabile permette di aggiornarlo senza ricostruire il container.
export PHYSIBENCH_CONFIG_TEMPLATE="${base}/config_template"

chunk_name="${1:?Usage: selection_pool_job.sh <chunk_name>}"
job_path="${base}/jobs/${chunk_name}"
result_path="${base}/results/${chunk_name}"
# Job dir delle simulazioni sul disco LOCALE del nodo, non su NFS (change
# clustering-node-local-jobs). Misurato il 2026-11-10 su compute-4-7, dt 1.0:
# cell_cycle__I069 p0 5,0 s in locale, 7,9 s su BeeGFS, 12,6 s su NFS;
# cell_cycle__I090 p22 12,4 / 19,4 / 35,6 s. Il costo e' l'I/O di PhysiCell
# durante la run (senza salvare frame su NFS resta lento). Conteggi e stato
# restano in job_path (NFS); $TMPDIR su Legion non e' impostato.
local_jobs="${PHYSIBENCH_NODE_TMP:-/tmp}/physibench_${SLURM_JOB_ID}"   # PHYSIBENCH_NODE_TMP solo per i test (HPC finto)

# Inizio del run, per run.json (change level2-bigger-chunks).
start_epoch=$(date +%s)

echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Chunk: $chunk_name"
echo "Container: $container_sif"
echo "Local job dirs: $local_jobs"
echo "Started at: $(date)"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"

mkdir -p "$result_path"
# Marker di una sottomissione precedente dello stesso chunk: via, il client
# deve leggere solo quelli di questa.
rm -f "$result_path"/finished.ok "$result_path"/finished.err

# --------------------------------------------------------------------------
# Sopravvivenza al walltime (caso critico: SLURM uccide il job a tempo scaduto).
#
# --signal=B:TERM@300 fa arrivare un SIGTERM alla shell di batch 300 s prima
# del limite. Il worker gira quindi in background con `wait`: un comando in
# foreground bloccherebbe il trap fino alla propria fine, cioe' fino al
# SIGKILL, e il trap non servirebbe a niente.
#
# harvest() sposta sotto result_path i job gia' completati (ognuno ha il suo
# finished.ok per-task, indipendente dall'esito del chunk) e scrive il marker
# di chunk. La invoca ogni via d'uscita -- fine normale, errore, SIGTERM da
# walltime -- ed e' idempotente, cosi' il client trova sempre il lavoro fatto
# e risottomette solo cio' che manca davvero.
#
# Resta il caso senza rimedio locale: SIGKILL secco, crash del nodo, OOM.
# Li' non gira nessun trap; a coprirlo e' il client, che rileva il chunk morto
# via squeue e recupera anche da job_path/jobs.
# --------------------------------------------------------------------------
cleanup_local() {
    rm -rf "$local_jobs" && echo "cleanup: $local_jobs rimossa"
}

harvested=0
harvest() {
    local reason="$1"
    local code="$2"
    if [ "$harvested" -eq 1 ]; then return 0; fi
    harvested=1
    # run.json (change level2-bigger-chunks): job, nodo, inizio, fine, motivo e codice di QUESTO
    # run, scritto a ogni uscita, walltime compreso (summary.json lo scrive solo il worker arrivato
    # in fondo). Il client lo usa per i tempi di ogni run e per riconoscere un archivio rimasto da
    # un run precedente (job diverso).
    printf '{"job": "%s", "node": "%s", "start": %s, "end": %s, "reason": "%s", "exit_code": %s}\n' \
        "${SLURM_JOB_ID:-}" "${SLURMD_NODENAME:-$(hostname)}" "$start_epoch" "$(date +%s)" "$reason" "$code" \
        > "$job_path/run.json" || echo "harvest: ATTENZIONE, run.json non scritto" >&2
    # Il worker scrive conteggi e stato DENTRO job_path man mano (una riga per
    # simulazione completata): il chunk risottomesso riparte da li'. Qui se ne
    # fa una copia in un unico archivio per il client.
    if ( cd "$job_path" && tar -cf "$result_path/clustering.tar.tmp" counts state $(ls -d summary.json failed_logs run.json 2>/dev/null) ) \
        && mv "$result_path/clustering.tar.tmp" "$result_path/clustering.tar"; then
        echo "harvest: clustering.tar creato ($(du -h "$result_path/clustering.tar" | cut -f1))"
    else
        echo "harvest: ATTENZIONE, tar fallito (exit $?)" >&2
    fi
    if [ "$code" -eq 0 ]; then
        touch "$result_path/finished.ok"
    else
        echo "reason=${reason} exit_code=${code}" > "$result_path/finished.err"
    fi
    echo "Chunk $chunk_name harvested (${reason}, exit_code=${code}) at $(date)"
    # La radice locale si cancella DOPO l'archivio, e a worker fermo (on_term lo
    # ferma prima di chiamare harvest): una simulazione in corso che perdesse la
    # sua job dir potrebbe essere registrata come fallita e far scartare a torto
    # il candidato. harvest() gira su ogni via d'uscita, quindi anche la pulizia.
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
    # Il worker si ferma prima dell'archivio: le simulazioni in corso non
    # vengono registrate e si rifanno con lo stesso seed alla risottomissione.
    if [ -n "$worker_pid" ]; then
        # Tutto il gruppo di processi del worker (setsid sotto), non solo il
        # worker: altrimenti le simulazioni in corso gli sopravvivono, tengono i
        # core e riscrivono nella cartella locale mentre la si cancella, che resta
        # nel /tmp del nodo (change pre-offline-fixes, D9; come sampling/extraction).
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

# I job (subject,context) gia' completati hanno il proprio finished.ok dentro
# job_path/jobs/<job_name>/ indipendentemente dall'esito del worker nel suo
# complesso -- harvest() li sposta comunque sotto result_path e il client
# risottomette solo cio' che manca.
#
# `set -e` e' disattivato attorno al wait: un worker fallito deve passare da
# harvest(), non far uscire la shell saltando il trap.
# Il worker gira SUL NODO, non dentro il container: dentro l'immagine non
# esiste nessun runtime container, e il worker ne lancia uno per ogni
# simulazione (run_isolated_simulation). Annidare apptainer non e'
# possibile. Dipende solo dalla stdlib proprio per poter girare con il
# python3 di sistema del nodo -- nessun numpy/scipy richiesto.
# setsid: il worker e le simulazioni che lancia stanno in un gruppo di processi
# proprio (pgid = worker_pid), che on_term ferma per intero.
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
