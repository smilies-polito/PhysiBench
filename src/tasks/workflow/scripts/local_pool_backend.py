"""
local_pool_backend.py
----------------------
Backend "local pool": esegue molte simulazioni PhysiCell/PhysiBoSS in
parallelo con un pool di thread all'interno di UN SOLO job SLURM (un nodo
intero), invece di sottomettere un job SLURM per simulazione. Stesso
principio usato in tubulomodel per Morris/Sobol
(uq_physicell ModelAnalysisContext, parallel_method='inter-process',
num_workers~94): pochi job "grassi", ciascuno fa fan-out internamente,
azzerando l'overhead di scheduling di centinaia di migliaia di submission
individuali.

Isolamento tra simulazioni concorrenti: ogni simulazione gira dentro
`apptainer exec --bind job_dir:/mounted container_sif ...`, dove job_dir e'
una directory PRIVATA per quella simulazione (mai condivisa fra worker).
Nel container, /opt/PhysiCell/config e /opt/PhysiCell/output sono symlink
verso /mounted/config e /mounted/output (vedi
hpc_setup_helper/remote_container.def) -- quindi worker concorrenti non si
pestano mai i piedi, esattamente come oggi accade lanciando N job SLURM
separati ciascuno con il proprio bind mount.

Non e' un entry point: viene importato da offline_sampling.py e
data_extraction_hpc.py per il branch `--backend local-pool`. La
preparazione della job_dir isolata (config/, boolean network, XML) resta
nei rispettivi moduli physiboss.py/data_extraction_physiboss.py, per
riusare la stessa logica di "cosa scrivere nell'XML" gia' condivisa con i
backend esistenti (local seriale, remote-per-job).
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
    """Stesso fallback gia' usato in hpc_setup_helper/run_job_data_extraction.sh."""
    for runtime in ("apptainer", "singularity"):
        if shutil.which(runtime):
            return runtime
    raise RuntimeError(
        "Nessun runtime container trovato (ne' apptainer ne' singularity) sul nodo."
    )


def compute_workers(omp_threads: int = 1, workers_arg: Optional[int] = None, reserved: int = 2) -> int:
    """
    Numero di worker calcolato A RUNTIME sul nodo che esegue il job, non
    fisso: i nodi HPC hanno core count diversi, quindi non si puo' decidere
    il valore in anticipo (a differenza di tubulomodel, che gira sempre
    sullo stesso tipo di nodo e hardcoda --workers 94 nello sbatch).

    SLURM_CPUS_PER_TASK riflette i core REALMENTE allocati a QUESTO job
    (settato da SLURM in base a --cpus-per-task) -- piu' affidabile di
    os.cpu_count(), che su alcuni cluster ritorna i core fisici del nodo
    anche se il job ne ha ricevuti meno via cgroup/cpuset.

    omp_threads e' il numero di thread OpenMP che ciascuna simulazione
    userà internamente (in local-pool va forzato a 1 nella preparazione
    della job dir, vedi physiboss.py/data_extraction_physiboss.py) -- serve
    per non sovra-sottoscrivere: N worker x M thread OpenMP non deve
    superare i core disponibili.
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
    """Esegue cmd e ritorna (exit_code, cpu_s, wall_s) di QUEL processo.

    Il tempo CPU (user + system) e' quello che os.wait4 riporta per il figlio e
    i suoi discendenti gia' raccolti (il container): misurato processo per
    processo, quindi giusto anche con molte simulazioni in parallelo nello
    stesso worker (change offline-dataset-simulations, design D7). Prima il
    backend local-pool non registrava nessun tempo. exit_code e' negativo se il
    processo e' stato ucciso da un segnale (anche dal timeout)."""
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
    proc.returncode = code   # gia' raccolto con wait4: Popen non deve riaspettarlo
    return code, usage.ru_utime + usage.ru_stime, time.monotonic() - t0


def write_cpu_time_csv(post_json_dir: str, suffix: str, timing: dict) -> str:
    """CPU_time_<suffix>.csv nel formato di hpc_setup_helper/tools/postprocess_time.py
    (source,metric,value,unit,notes), piu' le righe del tempo reale."""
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
    timing: se dato, riceve timing["sim"] = (cpu_s, wall_s).

    Esegue UNA simulazione gia' preparata (config/ dentro job_dir, prodotta
    da prepare_isolated_job() in physiboss.py/data_extraction_physiboss.py)
    dentro un container isolato, con lo stesso comando gia' usato lato
    remoto in hpc_setup_helper/run_job_data_extraction.sh:

        apptainer exec --bind job_dir:/mounted container_sif \\
            bash -lc 'cd /opt/PhysiCell && ./project'

    Scrive job_dir/finished.ok o job_dir/finished.err (stessa convenzione
    dei marker gia' usati lato remoto), cosi' il chiamante puo' verificarli
    senza dover rieseguire la simulazione.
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
    Come run_isolated_simulation, ma esegue il binario PhysiCell/PhysiBoSS
    compilato NATIVAMENTE (nessun container) invece che via apptainer/
    singularity -- per nodi/macchine (es. un server locale senza
    Singularity/Apptainer installato, come verificato durante lo sviluppo di
    physibench_pipeline_smoke_test) dove il container non e' disponibile ma
    project e' gia' compilato in loco (vedi README, "Manual Setup (Conda)").

    L'isolamento tra worker concorrenti si ottiene qui SOLO con la working
    directory (job_dir, prodotta da prepare_isolated_job -- contiene
    config/ e output/ propri): il binario legge/scrive percorsi relativi
    (./config/..., ./output/...) quindi eseguirlo con cwd=job_dir lo fa
    leggere/scrivere dentro la cartella isolata, esattamente come il
    bind-mount del container fa per il path remoto -- verificato
    empiricamente (due job con protocolli diversi, eseguiti con lo stesso
    project_bin ma cwd diverse, producono output distinti e corretti).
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
    Come run_isolated_simulation, ma esegue anche postprocess.py dopo la
    simulazione -- stessa sequenza in due passi di
    hpc_setup_helper/run_job_data_extraction.sh (simulazione, poi
    postprocess che produce post_json/). Usata dal backend local-pool della
    pipeline di estrazione (data_extraction_hpc.py), che si aspetta un
    post_json/ prodotto da postprocess.py, non l'output grezzo. postprocess.py
    non fa parte di questo repo (vedi README, "Python tools on the HPC") e
    va gia' pre-deployato sull'HPC a --python-tools-path, come per il
    backend remote-per-job esistente.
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
        # Tempi della simulazione e del postprocess accanto ai suoi file: tornano
        # al client con il post_json (design D7).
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
    Orchestratore a thread pool per un chunk di simulazioni.

    Resumability (requisito esplicito: non perdere simulazioni gia' fatte
    se il chunk viene interrotto per walltime/crash e risottomesso): prima
    di eseguire un task, controlla se esiste gia'
    `done_marker_dir/{task_id}.ok` e lo salta. Ogni worker scrive un marker
    file DISTINTO per task, quindi nessun lock e' necessario (a differenza
    di un log condiviso scritto da piu' thread).

    Non usa multiprocessing: ogni task blocca su subprocess.run (rilascia
    il GIL durante l'attesa), quindi i thread bastano ed evitano l'overhead
    di pickling di un ProcessPoolExecutor.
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
        print(f"[local_pool] {len(already_done_ids)}/{len(tasks)} task gia' completati "
              f"(resume), eseguo i restanti {len(pending)}.")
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
                print(f"[local_pool] {done_count}/{len(tasks)} completati "
                      f"({len(result.failed)} falliti)")

    return result


# ==================== CLIENT: recupero di un chunk ====================
# Usati da offline_sampling.py e data_extraction_hpc.py (lato client), con lo
# stesso schema della selezione online (design D7): un tar per chunk.

def download_chunk_tar(scp_fn, remote_tar: str, local_tar: str, dest_dir: str,
                       attempts: int = 4, wait_seconds: int = 5, extract: bool = True) -> bool:
    """Scarica il tar di un chunk con scp_fn(remote, local) e lo scompatta in dest_dir.
    False se il tar non arriva: il chiamante ricade sullo scp per-file.
    extract=False: lo lascia in local_tar senza scompattarlo; lo legge e lo cancella
    il chiamante (offline, change offline-compact-chunk-storage D7)."""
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


# Cartelle del chunk sull'HPC (change pre-offline-fixes, D3-D5). Si cancellano quando
# l'HPC non ha nessun cell_data che manchi in locale. Con il tar scaricato e scompattato
# e' vero per costruzione: harvest() mette nel tar ogni job con finished.ok, e il tar
# compare solo completo (scritto in .tmp e rinominato). Le simulazioni che mancano non
# sono state prodotte (fallite, o interrotte dal walltime). Senza tar (job ucciso senza
# harvest) basta UNA chiamata ssh per chunk, che elenca i cell_data rimasti sull'HPC.
REMOTE_LIST_END = "__physibench_list_end__"


def remote_cell_jobs_command(remote_dirs: List[str]) -> str:
    """Comando remoto che elenca i cell_data sotto le cartelle jobs/ del chunk, con una
    riga finale di controllo: senza, un ssh fallito sembrerebbe "nessun file"."""
    dirs = " ".join(f'"{d}"' for d in remote_dirs)
    return (f"for d in {dirs}; do [ -d \"$d\" ] && find \"$d\" -path '*/post_json/cell_data_*'; done; "
            f"echo {REMOTE_LIST_END}")


def parse_remote_cell_jobs(returncode: int, stdout: str) -> Optional[set]:
    """Nomi dei job con un cell_data sull'HPC; None se la chiamata non e' andata a buon fine."""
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
    """(si possono cancellare, motivo). list_remote_cell_jobs si chiama solo senza tar e
    con simulazioni mancanti: nel caso normale nessuna chiamata in piu' all'HPC."""
    if not missing_jobs:
        return True, "tutti i cell_data attesi sono in locale"
    if tar_ok:
        return True, (f"{len(missing_jobs)} simulazioni non prodotte (fallite o interrotte), "
                      f"archivio recuperato: sull'HPC non resta altro")
    on_hpc = list_remote_cell_jobs()
    if on_hpc is None:
        return False, "elenco remoto non riuscito"
    left = sorted(set(missing_jobs) & on_hpc)
    if left:
        return False, f"{len(left)} cell_data mancanti in locale sono ancora sull'HPC (es. {left[:3]})"
    return True, f"{len(missing_jobs)} simulazioni mancanti, nessuna sull'HPC"


def keep_chunk_records(local_jobs: str, records_dir: str) -> None:
    """run.json, failed_logs/ e markers/ (solo i .err: le simulazioni fallite dopo i
    retry del chunk) di un chunk, arrivati nel tar, in records_dir; poi via la cartella
    dei file scompattati: in locale restano solo i risultati."""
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
    """Numero del prossimo tentativo del chunk `prefix` (nome remoto `<prefix>_a<n>`).

    Il contatore e' salvato in <records_root>/chunk_attempts.json PRIMA della
    sottomissione, cosi' un client riavviato non riusa mai un nome gia' dato: prima
    ripartiva da a0 e il nuovo chunk sovrascriveva i record del vecchio (perdendo i
    .err, quindi il conteggio dei fallimenti) e finiva nelle cartelle remote rimaste
    del vecchio. Conta anche i record gia' presenti (work dir di prima del contatore)."""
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


# Fallimenti in offline ed estrazione (change offline-dataset-failures-cell-cap, D2).
# Una simulazione e' fallita in un chunk se quel chunk ha il suo marker finale .err
# (scritto da run_pool dopo i retry interni). Una simulazione senza risultato e senza
# .err non e' partita (walltime, job ucciso) e non conta. Con MAX_CHUNK_FAILURES
# chunk falliti la simulazione si abbandona: la prima volta piu' UNA ripetizione.
MAX_CHUNK_FAILURES = 2


def _last_line(path: str) -> str:
    try:
        with open(path, errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError:
        return ""
    return lines[-1][:300] if lines else ""


def chunk_failures(records_root: str) -> dict:
    """{job: {"attempts": n, "reason": str}} dai record dei chunk tenuti sul client,
    records_root/<chunk>/markers/<job>.err. Derivato dal disco: un client fatto
    ripartire ritrova gli stessi conteggi (spec chunk-fault-tolerance). Il motivo e'
    l'ultima riga di finished.err nel record piu' recente in cui la simulazione e'
    fallita (exit code, oppure l'ultima riga del traceback)."""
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
    """Le simulazioni fallite in almeno max_chunk_failures chunk: non si risottomettono."""
    return {job: e for job, e in chunk_failures(records_root).items() if e["attempts"] >= max_chunk_failures}


def write_abandoned_csv(path: str, rows) -> None:
    """rows: (model, simulation, attempts, reason). Riscritto a ogni fine run."""
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "simulation", "chunk_attempts", "reason"])
        for row in rows:
            w.writerow(row)


def write_done_file(path: str, info: dict) -> None:
    """Marker di completamento di uno stadio (D7): unico output Snakemake della regola,
    scritto per ultimo e solo a piano completo."""
    import json
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1)
    os.replace(tmp, path)
