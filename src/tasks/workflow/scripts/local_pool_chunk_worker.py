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
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import local_pool_backend as lpb


def _run_sampling_task(chunk_dir: str, pool_path: str, container_sif: str,
                        python_tools_path: str):
    """Simula E post-processa, come il ramo di estrazione.

    Il post-processing qui non serve al filtraggio (che legge i .mat con
    scipy) ma al DATASET: le run di filtraggio dei 60 modelli selezionati
    vengono riusate come simulazioni 1-215, e convert_sampling_to_dataset.py
    non fa altro che invocare postprocess su di esse. Produrlo subito, sul
    nodo che ha appena scritto l'output, evita di dover riportare a casa il
    MultiCellDS grezzo: 2.252 byte di json.gz contro ~6 MB di .mat, ~2000
    volte meno, per la stessa informazione rilasciata.
    """
    import physiboss

    def run_one(task: "lpb.PoolTask") -> bool:
        job_name, model, protocol, sim_params, random_seed = task.payload
        job_dir = os.path.join(chunk_dir, "jobs", job_name)
        # prepare_isolated_job e' uno @staticmethod di LocalPhysiboss, non una
        # funzione di modulo: chiamarlo come physiboss.prepare_isolated_job dava
        # AttributeError su OGNI task di sampling. Il ramo di estrazione qui
        # sotto usava gia' la forma corretta (dep.Physiboss.prepare_isolated_job).
        physiboss.LocalPhysiboss.prepare_isolated_job(
            job_dir, model, protocol, sim_params, pool_path, random_seed=random_seed)
        return lpb.run_isolated_simulation_with_postprocess(
            job_dir, container_sif, python_tools_path, suffix=job_name,
        )

    return run_one


def _run_extraction_task(chunk_dir: str, pool_path: str, container_sif: str, python_tools_path: str):
    import data_extraction_physiboss as dep

    def run_one(task: "lpb.PoolTask") -> bool:
        job_name, model, protocol, sim_params, random_seed = task.payload
        base_path = os.path.join(pool_path, model.boolean_family, model.boolean_model)
        job_dir = os.path.join(chunk_dir, "jobs", job_name)
        dep.Physiboss.prepare_isolated_job(job_dir, model, protocol, sim_params, base_path, random_seed=random_seed)
        return lpb.run_isolated_simulation_with_postprocess(
            job_dir, container_sif, python_tools_path, suffix=job_name,
        )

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
                                      args.python_tools_path)
    else:
        run_one = _run_extraction_task(args.chunk_dir, pool_path, args.container_sif, args.python_tools_path)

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
