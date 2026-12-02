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
import os
import shutil
import subprocess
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


def run_isolated_simulation(
    job_dir: str,
    container_sif: str,
    container_runtime: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
) -> bool:
    """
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
        with open(stdout_path, "w") as out, open(stderr_path, "w") as err:
            result = subprocess.run(cmd, stdout=out, stderr=err, timeout=timeout_seconds)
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
    ok = run_isolated_simulation(job_dir, container_sif, container_runtime, timeout_seconds)
    if not ok:
        return False
    runtime = container_runtime or detect_container_runtime()
    cmd = [
        runtime, "exec", "--cleanenv", "--env", "PYTHONNOUSERSITE=1", "--bind", f"{job_dir}:/mounted",
        container_sif, "python3", os.path.join(python_tools_path, "postprocess.py"),
        "--job-dir", "/mounted", "--suffix", suffix,
    ]
    try:
        result = subprocess.run(
            cmd,
            stdout=open(os.path.join(job_dir, "postprocess_stdout.log"), "w"),
            stderr=open(os.path.join(job_dir, "postprocess_stderr.log"), "w"),
            timeout=timeout_seconds,
        )
        if result.returncode != 0:
            with open(os.path.join(job_dir, "finished.err"), "w") as f:
                f.write(f"postprocess exit_code={result.returncode}\n")
            return False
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
