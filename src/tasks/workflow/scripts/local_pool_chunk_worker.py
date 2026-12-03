"""
local_pool_chunk_worker.py
----------------------------
Entry point eseguito DENTRO il job SLURM di un chunk (backend local-pool),
sul nodo HPC assegnato -- invocato da sampling_pool_job.sh/
extraction_pool_job.sh, non dall'utente direttamente. Legge tasks.pickle
(preparato client-side da offline_sampling.py/data_extraction_hpc.py con
`--backend local-pool`), esegue le simulazioni assegnate a questo chunk con
un pool di worker locali (local_pool_backend.run_pool) e scrive i risultati
nella stessa struttura che il client si aspetta di ritrovare dopo lo scp di
ritorno.

Dipende SOLO da moduli che non richiedono numpy/scipy (physiboss.py,
data_extraction_physiboss.py, initial_positions.py, local_pool_backend.py,
stdlib) -- offline_sampling.py/data_extraction_hpc.py stessi importano
numpy a livello di modulo (per Context.get_random_vector / la griglia),
quindi non vengono importati qui: il container PhysiBench (vedi
hpc_setup_helper/remote_container.def) installa python3 via apt ma non
garantisce numpy, e non e' comunque necessario per eseguire le simulazioni
di un chunk gia' pianificato dal client.

Deploy: va copiato sull'HPC insieme a physiboss.py, data_extraction_physiboss.py,
initial_positions.py, local_pool_backend.py, nello stesso percorso
(--python-tools-path), sullo stesso modello gia' usato per
postprocess.py/postprocess_time.py (vedi README, sezione "Python tools on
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
    """Gli ultimi 64 KB dei log di una simulazione fallita in chunk_dir/failed_logs/,
    prima che la sua cartella sul disco del nodo venga cancellata (come
    selection_chunk_worker.keep_failed_logs nella selezione online)."""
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


# Messaggio che main.cpp scrive quando ferma la simulazione al tetto di cellule
# (lo stesso di replicate_rule.CELL_CAP_MARKER, ripetuto qui perche' il worker
# importa solo moduli della libreria standard).
CELL_CAP_MARKER = "The number of live cells exceeds the maximum allowed"


def write_run_info(job_dir: str, job_name: str) -> None:
    """post_json/run_info_<job>.json: come si e' fermata la simulazione e quanti frame
    ha il suo cell_data (change offline-dataset-failures-cell-cap, D4).
      stop      "cell_cap" se il simulatore ha scritto il messaggio del tetto, se no "end"
      n_frames  frame nel cell_data, che contiene solo i frame scritti (niente padding)
    Il numero di frame da solo non basta: allo stop il simulatore scrive un frame in
    piu', quindi una simulazione fermata puo' averne 37 o 38."""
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
    """Una simulazione sul disco locale del nodo, come la selezione online
    (change offline-dataset-simulations, design D7).

    La simulazione e il postprocess girano in jobs_root/<job>; sul disco
    condiviso, in chunk_dir/jobs/<job>/, si copiano solo post_json/ (file per
    simulazione e tempi) e, per ultimo, finished.ok. Una simulazione fallita
    lascia solo la coda dei suoi log. La cartella sul nodo, con l'output grezzo,
    si cancella subito, riuscita o no."""
    local = os.path.join(jobs_root, job_name)
    shutil.rmtree(local, ignore_errors=True)
    try:
        try:
            prepare(local)
            ok = run(local)
            if ok:
                write_run_info(local, job_name)
        except Exception:
            # Un'eccezione (es. nella preparazione) e' una simulazione fallita, non
            # la caduta del worker: il traceback finisce fra i log trattenuti.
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
    """Simula E post-processa, come il ramo di estrazione: gli score del
    filtraggio e il dataset leggono entrambi il cell_data del post_json."""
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
    parser = argparse.ArgumentParser(description="Local-pool chunk worker (eseguito dentro un job SLURM)")
    parser.add_argument("--chunk-dir", required=True, help="Cartella del chunk (tasks.pickle + model_pool/ gia' presenti)")
    parser.add_argument("--pipeline", required=True, choices=["sampling", "extraction"])
    parser.add_argument("--container-sif", required=True)
    parser.add_argument("--python-tools-path", default=None,
                         help="Richiesto da entrambe le pipeline: postprocess.py gira sul nodo, "
                              "sia per l'estrazione sia per il sampling (le run riusate come "
                              "simulazioni 1-215 del dataset)")
    parser.add_argument("--jobs-root", required=True,
                        help="Cartella sul disco LOCALE del nodo dove girano le simulazioni "
                             "(design D7); il pool script la cancella a fine chunk")
    parser.add_argument("--workers", type=int, default=None, help="Override esplicito; default: calcolato da SLURM_CPUS_PER_TASK")
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()

    if not args.python_tools_path:
        parser.error("--python-tools-path e' richiesto (postprocess.py, entrambe le pipeline)")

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

    # Forza omp_num_threads=1 per simulazione (i sim_params gia' pickled dal
    # client dovrebbero averlo, ma non ci si affida solo a quello): il
    # calcolo dei worker qui sotto assume 1 thread/simulazione.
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

    print(f"[chunk_worker] done: {len(result.completed)} completati, {len(result.failed)} falliti")
    # Il chunk e' considerato "eseguito" anche con qualche fallimento
    # permanente per-task (gia' ritentati max_retries volte): e' il client,
    # confrontando i marker con il totale atteso, a decidere se
    # risottomettere l'intero chunk oppure accettare i fallimenti residui.
    return 0


if __name__ == "__main__":
    sys.exit(main())
