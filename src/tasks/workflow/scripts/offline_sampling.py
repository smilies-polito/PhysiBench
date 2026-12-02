from dataclasses import dataclass
import dataclasses
import gzip
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import tarfile
import pickle
import random
import time
import argparse
import re
import concurrent.futures
from simulation_model_protocol import SimulationParameters
import evaluation_functions as ef
from evaluation_functions import AliveCellsFunction, CircularEvaluationFunction, SpatialEvaluationFunctionType, SquaredEvaluationFunction
from initial_positions import InitialPosition, model_stream, log_coverage_parameters
from physiboss import ModelParameters, Protocols, RemotePhysiboss, LocalPhysiboss, SSH_MULTIPLEX_ARGS_STRINGIFIED, run_command
from doe_covering_array import build_combinations_topN, subsample_pairwise_from_pool
import local_pool_backend as lpb
import subprocess
import numpy as np
import time
### Produce a pool of << Subject of analysis; Context>, Function Value>
MAX_REMOTE_JOBS_STOPS_AT = 160*3
MAX_REMOTE_JOBS_RESUME_AT = 70*3

# Sampling Subject - Model + Initial Positions to be tested
@dataclass
class Subjects:
    initial_positions: InitialPosition
    model: ModelParameters
    @staticmethod
    def get_random_vector(pool_path, stage_seed: int):
        """
        Un subject per modello -- UNA sola InitialPosition campionata a
        caso per (family, model), non una per ogni "N_SUBJECT" come faceva
        prima (bug: sampling_number_of_subjects=2122 in config.yaml era
        inteso come "totale posizioni iniziali, una per ciascuno dei ~2122
        modelli del pool", non come moltiplicatore PER modello -- con la
        vecchia implementazione avrebbe generato 2122 posizioni diverse per
        OGNI modello, ~2122x troppe).

        Questa e' la stessa posizione iniziale che, una volta creato lo
        script (ancora mancante) di selezione dei 60 modelli finali, si
        propaga in initial_positions.json e viene quindi riusata anche
        nella fase di estrazione (data_extraction_hpc.py) per quello
        stesso modello.
        """
        log_coverage_parameters()
        subjects = []
        families = sorted([x for x in os.listdir(pool_path) if os.path.isdir(f"{pool_path}/{x}")])
        for boolean_family in families:
            all_choices = sorted([x for x in os.listdir(f"{pool_path}/{boolean_family}") if x.endswith(".bnd")])
            for boolean_model in all_choices:
                boolean_model = boolean_model.replace(".bnd", "")
                model = ModelParameters(
                    boolean_family=boolean_family,
                    boolean_model=boolean_model,
                )
                # Un generatore per modello, derivato da (stage_seed, famiglia,
                # nome): geometria e seed di riempimento escono entrambi da li'.
                # Prima uscivano dal generatore globale nell'ordine di
                # enumerazione della cartella, quindi la posizione di un modello
                # dipendeva da quanti modelli lo precedevano -- dividere il pool
                # fra due cluster, o aggiungerne uno, spostava tutte le altre.
                rng = model_stream(stage_seed, boolean_family, boolean_model)
                initial_positions_type = InitialPosition.get_random(
                    seed=rng.randint(0, 2**31 - 1), rng=rng)
                subject = Subjects(
                    initial_positions=initial_positions_type,
                    model=model
                )
                subjects.append(subject)
        return subjects

    @staticmethod
    def get_random():
        initial_positions_type = InitialPosition.get_random(seed=random.randint(0, 2**31 - 1))
        boolean_family = random.choice([
            "EGFTNF", "drosophila","prostate_cancer", "tnf_cell_fate", "cell_cycle", "gastric_cancer", "macrophage"
        ])
        all_choices = sorted([x for x in os.listdir(f"../protocols/v1/pool/{boolean_family}") if x.endswith(".bnd")])
        boolean_model = random.choice(all_choices).replace(".bnd", "")
        model = ModelParameters(
            boolean_family=boolean_family,
            boolean_model=boolean_model,
        )
        return Subjects(
            initial_positions=initial_positions_type,
            model=model
        )
    
    @staticmethod
    def fromCSV(parts):
        parts = parts[1:]
        seed = int(parts[9]) if len(parts) > 9 and parts[9] not in ("None", "") else None
        initial_positions = InitialPosition(
            type=parts[0],
            center=(float(parts[1]), float(parts[2])),
            density=float(parts[3]),
            cell_type=parts[4],
            mode=parts[5],
            length=float(parts[6]),
            seed=seed
        )
        model = ModelParameters(
            boolean_family=parts[7],
            boolean_model=parts[8]
        )
        return Subjects(
            initial_positions=initial_positions,
            model=model
        )

    def toCSV(self):
        x = [
            self.initial_positions.type,
            self.initial_positions.center[0],
            self.initial_positions.center[1],
            self.initial_positions.density,
            self.initial_positions.cell_type,
            self.initial_positions.mode,
            self.initial_positions.length,
            self.model.boolean_family,
            self.model.boolean_model,
            self.initial_positions.seed,
        ]
        return ",".join(map(str, x))
        

# Sampling Context - Protocol to be tested with the Subject
@dataclass
class Context:
    #protocol.initial position is ignored and replaced by the one in the Subject
    protocol: Protocols

    @staticmethod
    def get_covering_vector(N, extraction_grid_seed, subsample_seed, extraction_grid_size=2000):
        """
        Costruisce N contesti come sottocampione LETTERALE (nessun valore
        nuovo generato) della stessa griglia usata per l'estrazione
        (data_extraction_hpc.py, build_combinations_topN(extraction_grid_size,
        seed=extraction_grid_seed)) -- stesso spazio parametri e stessa
        convenzione dei 48 protocolli online (change unify-context-ranges):
        treatment_period frazione di max_time in (0, 0.5], treatment_duration
        frazione del periodo in (0, 1], xmin/xmax/ymin/ymax 0-10; stesso seed ->
        stesso identico array di partenza in entrambe le pipeline. Il sottoinsieme copre tutte le
        coppie di parametri (2-way covering, subsample_pairwise_from_pool),
        poi viene completato fino a N pescando altre righe dallo STESSO pool
        -- mai contesti generati ex novo, mai un covering array t=2
        costruito separatamente (vedi doe_covering_array.py).
        """
        pool = build_combinations_topN(extraction_grid_size, seed=extraction_grid_seed)
        rows = subsample_pairwise_from_pool(pool, target_n=N, seed=subsample_seed, t=2)
        contexts = []
        for (tp, td, xmin, xmax, ymin, ymax) in rows:
            contexts.append(Context(
                protocol=Protocols(
                    treatment_duration=td,
                    treatment_period=tp,
                    xmin=xmin,
                    xmax=xmax,
                    ymin=ymin,
                    ymax=ymax,
                    initial_positions=None,
                    absolute=False,     # frazioni, come i 48: stessa conversione in minuti
                )
            ))
        return contexts



EVALUATION_FUNCTIONS = [
    AliveCellsFunction(),
    CircularEvaluationFunction(center=(0, 0), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    CircularEvaluationFunction(center=(0, 0), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    SquaredEvaluationFunction(center=(0, 0), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    SquaredEvaluationFunction(center=(0, 0), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    CircularEvaluationFunction(center=(-50, -50), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    CircularEvaluationFunction(center=(-50, -50), radius=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
    SquaredEvaluationFunction(center=(-50, -50), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR),
    SquaredEvaluationFunction(center=(-50, -50), side_length=100, function_type=SpatialEvaluationFunctionType.LINEAR_WT_DISTRIBUTION),
]
EVALUATION_FUNCTIONS_NAMES = [
    "AliveCells",
    "Circular",
    "Circular_WT_DISTRIBUTION",
    "Squared",
    "Squared_WT_DISTRIBUTION",
    "Circular_2",
    "Circular_2_WT_DISTRIBUTION",
    "Squared_2",
    "Squared_2_WT_DISTRIBUTION"
]


class RemotePhysibossInterface:

    def __init__(self, 
                boolean_model_pool: str, 
                remote_hpc_results_path: str,
                remote_hpc_failed_path: str,
                hpc_temp_path: str,
                hpc_login: str,
                hpc_script_name: str
                ):
        self.lock = multiprocessing.Lock()
        self.physiboss = RemotePhysiboss(
            boolean_model_pool,
            remote_hpc_results_path,
            remote_hpc_failed_path,
            hpc_temp_path,
            hpc_login,
            hpc_script_name,
        )

    def run_job(self, model: ModelParameters, protocol: Protocols, job_name: str, sim_params: SimulationParameters,
                random_seed: int = 0):
        self.physiboss.run_remote_and_not_fetch(
            model, protocol, job_name, sim_params, self.lock, random_seed=random_seed
        )

    def get_job_list(self):
        return self.physiboss.get_remote_job_list()
    
    def retrieve_job_results(self, destination_folder: str):
        self.physiboss.retrieve_all_remote_jobs(destination_folder)

class LocalPhysibossInterface:
    """
    Esecuzione locale (nessun HPC/SSH), IN PARALLELO su un pool di worker
    (nodo singolo, stile tubulomodel/local-pool ma nativo -- nessun
    container richiesto) -- comportamento di DEFAULT, non un'opzione.
    Prima ogni run_job() bloccava fino al termine della singola simulazione
    (una alla volta); ora run_job() sottomette a un ThreadPoolExecutor
    interno e ritorna subito -- il resto della logica in run_sampling()
    (throttling, resume via get_job_list(), attesa finale) NON e' stato
    toccato: funziona invariato perche' get_job_list() continua a
    riflettere solo i job REALMENTE completati (la cartella
    results_path/job_name compare solo a fine simulazione, via rename
    atomico -- mai a meta').
    """
    def __init__(self, pool_path, results_path, workers=None):
        self.pool_path = pool_path
        self.results_path = results_path
        self.workers = lpb.compute_workers(omp_threads=1, workers_arg=workers)
        self.project_bin = os.path.abspath(os.path.join(LocalPhysiboss.PHYSICELL_PATH, LocalPhysiboss.BIN_NAME))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.workers)
        self._futures = []
        print(f"[LocalPhysibossInterface] esecuzione locale in parallelo, {self.workers} worker "
              f"(compute_workers, 1 thread OpenMP/simulazione)")

    def run_job(self, model: ModelParameters, protocol: Protocols, job_name: str, sim_params: SimulationParameters,
                random_seed: int = 0):
        sim_params_1t = dataclasses.replace(sim_params, num_threads=1)
        final_dir = os.path.join(self.results_path, job_name)
        tmp_dir = os.path.join(self.results_path, f".tmp_{job_name}")

        def _do():
            try:
                os.makedirs(tmp_dir, exist_ok=True)
                out = LocalPhysiboss.prepare_isolated_job(tmp_dir, model, protocol, sim_params_1t, self.pool_path, random_seed=random_seed)
                lpb.run_isolated_simulation_native(out, self.project_bin)
            except Exception as e:
                print(f"[LocalPhysibossInterface] job {job_name} failed: {e}")
            # Il job conta come "completato" (per get_job_list()/il conteggio
            # di run_sampling) solo dopo che la cartella finale compare --
            # successo o fallimento, sempre: run_sampling si aspetta un
            # completamento per ogni job sottomesso, altrimenti il ciclo
            # d'attesa finale (while num_sent != num_received) resta appeso.
            if os.path.exists(final_dir):
                shutil.rmtree(final_dir, ignore_errors=True)
            if os.path.isdir(tmp_dir):
                os.rename(tmp_dir, final_dir)
            else:
                os.makedirs(final_dir, exist_ok=True)

        self._futures.append(self._executor.submit(_do))

    def get_job_list(self):
        return os.listdir(self.results_path)

    def retrieve_job_results(self, destination_folder: str):
        concurrent.futures.wait(self._futures)

def _load_or_generate_subjects_contexts(work_path, pool_path, N_SUBJECT, N_CONTEXT, extraction_grid_seed, subsample_seed):
    """
    Carica subjects/contexts da subjects.csv/contexts.pickle se gia'
    presenti (resume), altrimenti li genera e li salva atomicamente. Estratta da
    run_sampling (era inline li') cosi' e' condivisa anche da
    run_sampling_local_pool -- entrambi i backend devono enumerare
    esattamente lo stesso spazio subject x context, a parita' di
    N_SUBJECT/N_CONTEXT/pool_path/work_path.
    """
    output_dir = work_path
    subjects_file = os.path.join(output_dir, "subjects.csv")
    contexts_file = os.path.join(output_dir, "contexts.pickle")

    if (os.path.exists(subjects_file) and os.path.exists(contexts_file) and
            os.path.getsize(subjects_file) > 0 and os.path.getsize(contexts_file) > 0):
        try:
            with open(contexts_file, "rb") as f:
                contexts = pickle.load(f)
            subjects = []
            with open(subjects_file, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if parts and len(parts) > 1:
                        subjects.append(Subjects.fromCSV(parts))
            if len(subjects) != N_SUBJECT or len(contexts) != N_CONTEXT:
                exit("The number of subjects or contexts in the existing files does not match the requested number. Please delete the existing files to regenerate them.")
            return subjects, contexts
        except Exception as e:
            print(f"Warning: Existing subjects/contexts files could not be loaded cleanly ({e}). Regenerating...")

    subjects = Subjects.get_random_vector(pool_path, stage_seed=subsample_seed)
    if len(subjects) != N_SUBJECT:
        print(f"⚠️ Generati {len(subjects)} subject (uno per modello nel pool), "
              f"diverso da N_SUBJECT={N_SUBJECT} atteso -- controlla sampling_number_of_subjects "
              f"in config.yaml (deve combaciare col numero di modelli nel pool mutato).")
    contexts = Context.get_covering_vector(N_CONTEXT, extraction_grid_seed, subsample_seed)

    # Atomic writes to prevent corrupt files upon interruption
    tmp_subj = os.path.join(output_dir, "subjects.csv.tmp")
    tmp_ctx = os.path.join(output_dir, "contexts.pickle.tmp")
    with open(tmp_subj, "w") as f:
        for i, subject in enumerate(subjects):
            f.write(f"{i},{subject.toCSV()}\n")
    with open(tmp_ctx, "wb") as f:
        pickle.dump(contexts, f)
    os.replace(tmp_subj, subjects_file)
    os.replace(tmp_ctx, contexts_file)

    return subjects, contexts


def run_sampling(N_CONTEXT, N_SUBJECT, work_path, pool_path, physiboss, max_jobs_stop=None, max_jobs_resume=None,
                  n_replicates=1, extraction_grid_seed=46, subsample_seed=45):
    """
    Run the sampling process.

    n_replicates (R3.5.a rebuttal, reviewer 3): repliche stocastiche per
    (subject, context) -- stesso setup, random_seed diverso (0..n_replicates-1)
    -- per stimare la variabilita' dovuta al simulatore.

    extraction_grid_seed/subsample_seed: vedi Context.get_covering_vector --
    i contesti sono un sottocampione della stessa griglia a 2000 usata
    dall'estrazione (stesso seed -> stesso array di partenza).
    """
    # Setup output directories
    output_dir = work_path
    result_dir = os.path.join(work_path, "results")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    evaluation_functions = EVALUATION_FUNCTIONS
    evaluation_functions_names = EVALUATION_FUNCTIONS_NAMES

    # Load or generate subjects and contexts
    if (os.path.exists(f"{output_dir}/subjects.csv") and os.path.exists(f"{output_dir}/contexts.pickle")):
        with open(f"{output_dir}/contexts.pickle", "rb") as f:
            contexts = pickle.load(f)
        subjects = []
        with open(f"{output_dir}/subjects.csv", "r") as f:
            for line in f:
                parts = line.strip().split(",")
                subjects.append(Subjects.fromCSV(parts))
        num_sent = len(os.listdir(result_dir))
        results = physiboss.get_job_list()
        num_received = len(results)
        if len(subjects) != N_SUBJECT or len(contexts) != N_CONTEXT:
            exit("The number of subjects or contexts in the existing files does not match the requested number. Please delete the existing files to regenerate them.")
        print(f"Restoring sampling procedure. Sent {num_sent} jobs, received {num_received} results.")

    else:
        subjects = Subjects.get_random_vector(pool_path, stage_seed=subsample_seed)
        if len(subjects) != N_SUBJECT:
            print(f"⚠️ Generati {len(subjects)} subject (uno per modello nel pool), "
                  f"diverso da N_SUBJECT={N_SUBJECT} atteso -- controlla sampling_number_of_subjects "
                  f"in config.yaml (deve combaciare col numero di modelli nel pool mutato).")
        contexts = Context.get_covering_vector(N_CONTEXT, extraction_grid_seed, subsample_seed)
        # Save the subject
        with open(f"{output_dir}/subjects.csv", "w") as f:
            for i, subject in enumerate(subjects):
                f.write(f"{i},{subject.toCSV()}\n")
        # Save the context
        with open(f"{output_dir}/contexts.pickle", "wb") as f:
            pickle.dump(contexts, f)
        num_sent = 0
        results = []
        num_received = 0


    simulationParameters = SimulationParameters.get_defaults()

    # Compute the raw simulation outputs
    for i, subject in enumerate(subjects):
        for context_index, context in enumerate(contexts):
            # Test the model and protocol
            context.protocol.initial_positions = subject.initial_positions
            for replicate_idx in range(n_replicates):
                try:
                    job_name = _job_name(i, context_index, replicate_idx)
                    if job_name in results:
                        print(f"Skipping job {job_name} as result already exists.")
                        continue

                    physiboss.run_job(model=subject.model, protocol=context.protocol, job_name=job_name,
                                       sim_params=simulationParameters, random_seed=replicate_idx)
                    num_sent += 1

                    if max_jobs_stop and max_jobs_resume:
                        if (num_sent - num_received) >= max_jobs_stop:
                            while (num_sent - num_received) >= max_jobs_resume:
                                print(f"Sent {num_sent} jobs, received {num_received} results. Waiting for results...")
                                results = physiboss.get_job_list()
                                num_received = len(results)
                                time.sleep(30)
                except KeyboardInterrupt:
                    print("Process interrupted by user. Exiting...")
                    return
                except Exception as e:
                    print(f"Error: {e} - Skipping subject {i}, context {context_index}, replicate {replicate_idx}.")

    results = physiboss.get_job_list()
    num_received = len(results)
    while num_sent != num_received:
        print("Waiting for all jobs to complete...")
        print(f"Sent {num_sent} jobs, received {num_received} results. Waiting for results...")
        time.sleep(30)
        results = physiboss.get_job_list()
        num_received = len(results)

    # Compute the evaluation scores
    print("Computing evaluation scores...")
    physiboss.retrieve_job_results(destination_folder=result_dir)
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates)


def _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates=1,
                                subject_range=None):
    """
    Estratta da run_sampling (era inline li') cosi' e' condivisa anche da
    run_sampling_local_pool: entrambi i backend, una volta che result_dir
    contiene tutti gli output delle simulazioni (indipendentemente da come
    ci sono arrivati), calcolano gli score allo stesso modo.

    n_replicates (R3.5.a rebuttal, reviewer 3): {i}_evaluation_step_{step}.csv
    resta UNA riga per contesto (media sulle n_replicates repliche), per non
    rompere i consumer esistenti (es. resource_characterization.py, che
    interpreta ogni riga come "un contesto osservato" per calcolare
    mean/std/cv fra contesti). I valori grezzi per replica -- necessari per
    stimare la variabilita' dovuta al simulatore, distinta dalla variabilita'
    fra contesti -- vanno in un file SEPARATO,
    {i}_evaluation_step_{step}_replicates.csv (context_index, replicate, ...).
    """
    evaluation_functions = EVALUATION_FUNCTIONS
    evaluation_functions_names = EVALUATION_FUNCTIONS_NAMES

    # Ensure evaluation placeholder header exists atomically
    _lo, _hi = (0, len(subjects)) if subject_range is None else subject_range
    for i in range(_lo, _hi):
        eval_placeholder = os.path.join(output_dir, f"{i}_evaluations.csv")
        if not os.path.exists(eval_placeholder):
            tmp_eval = f"{eval_placeholder}.tmp"
            with open(tmp_eval, "w") as f:
                f.write(",".join(evaluation_functions_names) + "\n")
            os.replace(tmp_eval, eval_placeholder)

    # Ciclo per SOGGETTO e non per step: ogni simulazione viene caricata una
    # volta sola e valutata su tutti gli step, invece di essere riaperta 11
    # volte. Sui 1.368.690 job del sampling completo la differenza e' fra
    # ~1,4 e ~15 milioni di decompressioni gzip. I file prodotti, e il criterio
    # di resume che li salta se gia' completi, restano identici a prima.
    # I CSV sono per soggetto, quindi calcolarne un sottoinsieme produce
    # esattamente gli stessi file che produrrebbe una run intera per quei
    # soggetti: gli indici restano globali. Serve a valutare la propria meta'
    # in un run partizionato, e a poter testare su due modelli soli.
    #
    # Si valuta SOLO il frame finale, che e' l'unico che qualcuno legge: sia il
    # filtraggio offline (sensitivity_analysis.ipynb) sia la selezione dei 60
    # usano quello. Prima se ne calcolavano 11 -- i primi dieci frame piu'
    # l'ultimo -- e dieci finivano su disco senza essere aperti da nessuno,
    # 42.000 file in piu' sull'intero sampling.
    #
    # Il file prende l'indice del frame di PhysiCell (output00000036 -> 36),
    # non un contatore separato: con max_time 2160 e save_interval 60 sono 37
    # frame, quindi 36. Se le impostazioni cambiassero, cambierebbe il nome, e
    # i consumatori prendono comunque l'indice piu' alto presente.
    lo, hi = (0, len(subjects)) if subject_range is None else subject_range
    for i in range(lo, hi):
        n_fn = len(evaluation_functions)
        scores = [[None] * n_replicates for _ in range(len(contexts))]
        last_index = None

        for context_index in range(len(contexts)):
            for replicate_idx in range(n_replicates):
                job_dir_name = _job_name(i, context_index, replicate_idx)
                frames = load_cell_data(result_dir, job_dir_name)
                if not frames:
                    print(f"Skipping subject {i}, context {context_index}, "
                          f"replicate {replicate_idx}: nessun cell_data.")
                    scores[context_index][replicate_idx] = [np.nan] * n_fn
                    continue
                if last_index is None:
                    last_index = len(frames) - 1
                fr = frames[-1]
                try:
                    scores[context_index][replicate_idx] = ef.evaluate_frame(
                        fr["x_position"], fr["y_position"], fr["current_phase"])
                except Exception:
                    scores[context_index][replicate_idx] = [np.nan] * n_fn

        if last_index is None:
            print(f"Subject {i}: nessuna simulazione disponibile, salto.")
            continue

        step_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}.csv")
        step_rep_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}_replicates.csv")
        if os.path.isfile(step_csv) and os.path.isfile(step_rep_csv):
            with open(step_csv, "r") as f_check:
                if sum(1 for _ in f_check) == len(contexts) + 1:
                    continue

        tmp_step_csv, tmp_step_rep_csv = f"{step_csv}.tmp", f"{step_rep_csv}.tmp"
        with open(tmp_step_csv, "w") as f, open(tmp_step_rep_csv, "w") as f_rep:
            f.write(",".join(evaluation_functions_names) + "\n")
            f_rep.write("context_index,replicate," + ",".join(evaluation_functions_names) + "\n")
            for context_index in range(len(contexts)):
                for replicate_idx in range(n_replicates):
                    f_rep.write(f"{context_index},{replicate_idx}," +
                                ",".join(map(str, scores[context_index][replicate_idx])) + "\n")
                arr = np.array(scores[context_index], dtype=float)
                with np.errstate(all="ignore"):
                    mean = np.nanmean(arr, axis=0) if arr.size else np.array([np.nan] * n_fn)
                f.write(",".join(map(str, mean.tolist())) + "\n")
        os.replace(tmp_step_csv, step_csv)
        os.replace(tmp_step_rep_csv, step_rep_csv)


# ==================== BACKEND local-pool (chunked SLURM + pool locale) ====================

def _stage_model_pool(subjects, pool_path, staging_dir):
    """
    Copia in staging_dir SOLO i file .bnd/.cfg dei modelli effettivamente
    usati da questi subjects (deduplicati), preservando il layout
    {family}/{model}.bnd|.cfg atteso da physiboss.prepare_isolated_job.
    Evita di spedire l'intero pool ad ogni chunk.
    """
    seen = set()
    for subject in subjects:
        key = (subject.model.boolean_family, subject.model.boolean_model)
        if key in seen:
            continue
        seen.add(key)
        family, model = key
        os.makedirs(os.path.join(staging_dir, family), exist_ok=True)
        for ext in ("bnd", "cfg"):
            src = os.path.join(pool_path, family, f"{model}.{ext}")
            dst = os.path.join(staging_dir, family, f"{model}.{ext}")
            shutil.copyfile(src, dst)


# ssh/scp sono compilati contro l'OpenSSL di SISTEMA. Dentro il container
# LD_LIBRARY_PATH punta alle librerie di conda (serve alla libstdc++ per
# numpy/scipy), e quei binari finiscono per caricare una libcrypto di minor
# version diversa: OpenSSH se ne accorge, stampa "OpenSSL version mismatch"
# e chiama fatal(). Il driver vedeva solo scp/ssh falliti e ritentava a vuoto
# ogni 60 s, senza sottomettere niente.
#
# Si antepone quindi "env -u LD_LIBRARY_PATH" a ogni invocazione: il processo
# padre tiene le sue librerie gia' caricate, i figli ssh/scp partono puliti.
SSH_ENV_PREFIX = ["env", "-u", "LD_LIBRARY_PATH"]
SSH_ENV_PREFIX_STR = "env -u LD_LIBRARY_PATH"


# ==================== ACCESSO AI RISULTATI DI UNA SIMULAZIONE ====================
# Il filtraggio legge il json.gz prodotto da postprocess sul nodo, non il
# MultiCellDS grezzo: stesso contenuto per le nove funzioni (verificato, la
# differenza e' esattamente 0), ma 2 KB contro ~6 MB. Su 1.368.690 simulazioni
# sono ~4 GB invece di 9,3 TB da riportare dall'HPC.
#
# I .mat restano sull'HPC: servono solo se un giorno si volesse rilasciare piu'
# dei quattro campi che il dataset espone (x, y, z, fase su 87 disponibili).

def cell_data_path(result_dir, job_name):
    return os.path.join(result_dir, job_name, "post_json", f"cell_data_{job_name}.json.gz")


def simulation_is_present(result_dir, job_name):
    """Una simulazione conta come fatta quando c'e' il suo json.gz.

    Prima si guardava la cartella output/ del MultiCellDS. Non si trasferisce
    piu', quindi il criterio di resume si sposta su cio' che effettivamente
    arriva: se cambiasse solo qui e non anche nei punti che decidono cosa
    risottomettere, la pipeline rifarebbe tutto ogni volta.
    """
    return os.path.isfile(cell_data_path(result_dir, job_name))


def load_cell_data(result_dir, job_name):
    """Frame ordinati per tempo, o None se la simulazione non c'e'."""
    path = cell_data_path(result_dir, job_name)
    if not os.path.isfile(path):
        return None
    try:
        with gzip.open(path, "rt") as f:
            data = json.load(f)
    except Exception as exc:
        print(f"WARNING: {path} illeggibile ({type(exc).__name__}), simulazione saltata.")
        return None
    return [data[k] for k in sorted(data, key=float)]


def _job_name(i, context_index, replicate_idx):
    return f"subject_{i}_context_{context_index}_rep_{replicate_idx}"


def build_work_units(subjects, contexts, n_replicates, subject_range=None):
    """(subject, contesto, replica) da eseguire, con indici SEMPRE globali.

    subject_range restringe QUALI unita' questa invocazione esegue, non come
    sono numerate: subjects e contexts restano l'enumerazione intera, uguale
    su ogni sito. Cosi' subject_1500_context_3_rep_1 significa la stessa cosa
    ovunque, i risultati di due range complementari si uniscono per unione
    senza rinumerare niente, e nessun nome di job puo' collidere.

    Dividere invece la cartella del pool farebbe ripartire entrambi i lati da
    zero: stessi indici, modelli diversi.
    """
    lo, hi = (0, len(subjects)) if subject_range is None else subject_range
    return [
        (i, context_index, replicate_idx)
        for i in range(lo, hi)
        for context_index in range(len(contexts))
        for replicate_idx in range(n_replicates)
    ]


def resolve_subject_range(n_subjects, subject_start=None, subject_end=None):
    """Range mezzo-aperto [start, end) sui subject, validato contro l'insieme intero."""
    lo = 0 if subject_start is None else int(subject_start)
    hi = n_subjects if subject_end is None else int(subject_end)
    if not (0 <= lo < hi <= n_subjects):
        raise SystemExit(
            f"Range di subject non valido: [{lo}, {hi}) su {n_subjects} subject. "
            f"Atteso 0 <= start < end <= {n_subjects}.")
    return lo, hi


def _pending_job_names(work_units, result_dir):
    """Fra le work unit assegnate a questa invocazione, quelle ancora senza output."""
    pending = []
    for (i, context_index, replicate_idx) in work_units:
        job_name = _job_name(i, context_index, replicate_idx)
        if not simulation_is_present(result_dir, job_name):
            pending.append((job_name, i, context_index, replicate_idx))
    return pending


def _chunk_ranges(n_tasks, chunk_total):
    chunk_total = max(1, min(chunk_total, max(n_tasks, 1)))
    base, rem = divmod(n_tasks, chunk_total)
    ranges = []
    start = 0
    for c in range(chunk_total):
        size = base + (1 if c < rem else 0)
        ranges.append((start, start + size))
        start += size
    return ranges


def _prepare_chunk_payload(chunk_dir_local, pending, subjects, contexts, pool_path, sim_params):
    os.makedirs(chunk_dir_local, exist_ok=True)
    model_pool_dir = os.path.join(chunk_dir_local, "model_pool")
    if os.path.exists(model_pool_dir):
        shutil.rmtree(model_pool_dir)
    needed_subjects = [subjects[i] for (_, i, _, _) in pending]
    _stage_model_pool(needed_subjects, pool_path, model_pool_dir)

    tasks = []
    for job_name, i, context_index, replicate_idx in pending:
        subject = subjects[i]
        context = contexts[context_index]
        protocol = Protocols(
            treatment_duration=context.protocol.treatment_duration,
            treatment_period=context.protocol.treatment_period,
            xmin=context.protocol.xmin, xmax=context.protocol.xmax,
            ymin=context.protocol.ymin, ymax=context.protocol.ymax,
            initial_positions=subject.initial_positions,
            absolute=context.protocol.absolute,
        )
        tasks.append((job_name, subject.model, protocol, sim_params, replicate_idx))

    with open(os.path.join(chunk_dir_local, "tasks.pickle"), "wb") as f:
        # protocol=4 e non il default: il payload viene scritto dal python del
        # driver e riletto dal python3 DI SISTEMA del nodo, che puo' essere piu'
        # vecchio. Il protocollo 4 e' leggibile da qualunque Python 3.4+.
        pickle.dump(tasks, f, protocol=4)


# Un chunk ucciso di brutto (SIGKILL, crash del nodo, OOM) non scrive nessun
# marker: il trap di sampling_pool_job.sh non gira. Senza questo controllo il
# poll resterebbe su "ancora in esecuzione" per sempre. squeue e' la verita':
# se il job non e' piu' in coda e nessun marker e' comparso, e' morto.
SLURM_GRACE_SECONDS = 180    # squeue puo' non vederlo subito dopo sbatch
SLURM_STALE_SECONDS = 90000  # squeue muto cosi' a lungo: si recupera comunque


def _parse_slurm_job_id(sbatch_output):
    m = re.search(r"Submitted batch job (\d+)", sbatch_output)
    return m.group(1) if m else None


def _slurm_job_alive(job_id, remote_url):
    """True in coda/in esecuzione, False sparito, None se squeue non risponde.

    None non e' False: un ssh andato in timeout non e' un job morto, e
    risottomettere un chunk ancora vivo raddoppierebbe il lavoro.

    Si chiede la lista dei propri job (squeue -u "$USER") e non il singolo id:
    `squeue -j <id>` esce con codice 1 sia per un job finito sia per un errore
    momentaneo di Slurm, e i due casi non si distinguono (misurato su Legion il
    2026-11-10). False solo se squeue esce con 0 e l'id non e' nella lista;
    qualunque errore (codice != 0, timeout, eccezione) da' None.
    """
    if job_id is None:
        return None
    try:
        out = subprocess.check_output(
            SSH_ENV_PREFIX + ["ssh"] + SSH_MULTIPLEX_ARGS_STRINGIFIED.split()
            + [remote_url, 'squeue -h -u "$USER" -o %i'],
            stderr=subprocess.DEVNULL, timeout=20,
        )
        return str(job_id).strip() in {line.strip() for line in out.decode().splitlines()}
    except Exception:
        return None


def _submit_chunk(chunk_dir_local, chunk_remote_name, remote_url, remote_temp_path, pool_script_name):
    while True:
        rc = os.system(
            f"{SSH_ENV_PREFIX_STR} scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} -r {chunk_dir_local} {remote_url}:{remote_temp_path}/{chunk_remote_name}"
        )
        if rc == 0:
            break
        print(f"⚠️ scp failed for chunk {chunk_remote_name} (exit={rc}). Retry in 60s...")
        time.sleep(60)
    while True:
        try:
            out = subprocess.check_output(
                SSH_ENV_PREFIX + ["ssh"] + SSH_MULTIPLEX_ARGS_STRINGIFIED.split()
                + [remote_url, f"sbatch {pool_script_name} {chunk_remote_name}"],
                stderr=subprocess.STDOUT,
            ).decode()
            print(out.strip())
            return _parse_slurm_job_id(out)
        except Exception as e:
            print(f"⚠️ sbatch failed for chunk {chunk_remote_name} ({e}). Retry in 60s...")
            time.sleep(60)


def _check_remote_chunk_status(chunk_remote_name, remote_results_path, remote_url):
    cmd = (
        f"if [ -f {remote_results_path}/{chunk_remote_name}/finished.ok ]; then echo OK; "
        f"elif [ -f {remote_results_path}/{chunk_remote_name}/finished.err ]; then echo ERR; "
        f"else echo NONE; fi"
    )
    try:
        out = subprocess.check_output(
            SSH_ENV_PREFIX + ["ssh"] + SSH_MULTIPLEX_ARGS_STRINGIFIED.split() + [remote_url, cmd],
            stderr=subprocess.STDOUT, timeout=20,
        )
        return out.decode().strip().splitlines()[-1].strip()
    except Exception:
        return "NONE"


def _fetch_and_merge_chunk(chunk_remote_name, remote_results_path, remote_url, chunk_dir_local, result_dir,
                            remote_temp_path, keep_remote_output=True):
    """
    Recupera (best-effort: anche se il chunk e' finito in errore/walltime,
    tutto cio' che e' gia' stato completato ha comunque un finished.ok
    per-task) i job gia' completati e li sposta in result_dir/<job_name>.
    Mai perde lavoro gia' fatto, anche se il chunk nel complesso non ha
    finito in tempo.
    """
    local_jobs = os.path.join(chunk_dir_local, "fetched_jobs")
    os.makedirs(local_jobs, exist_ok=True)
    # Due sorgenti, non una. results/<chunk>/jobs e' dove harvest() sposta i job
    # quando lo script riesce a girare (fine normale, errore, SIGTERM da
    # walltime). <temp>/<chunk>/jobs e' dove restano se il job e' stato ucciso
    # di brutto e nessun trap e' partito: i task completati hanno comunque il
    # loro finished.ok, e senza questa seconda scp andrebbero persi e rifatti.
    # Prima l'archivio: harvest() impacchetta i soli post_json, cioe' ~2 KB per
    # simulazione invece dei ~6 MB del MultiCellDS. Un file solo invece di
    # ~25.000, il che conta piu' dei byte: con lo scp per-file il fetch costava
    # 18 volte il calcolo.
    tar_remote = f"{remote_results_path}/{chunk_remote_name}/post_json.tar"
    tar_local = os.path.join(chunk_dir_local, "post_json.tar")
    # Qualche tentativo prima di arrendersi: harvest() scrive il tar PRIMA del
    # marker, ma su filesystem di rete il marker puo' diventare visibile per
    # primo, e uno scp immediato non troverebbe niente. Ricadere subito sul
    # trasferimento per-file costerebbe 18 volte tanto per un ritardo di
    # qualche secondo.
    for tentativo in range(4):
        os.system(f"{SSH_ENV_PREFIX_STR} scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} "
                  f"{remote_url}:{tar_remote} {tar_local} 2>/dev/null")
        if os.path.isfile(tar_local) and os.path.getsize(tar_local) > 0:
            break
        if tentativo < 3:
            time.sleep(5)
    if os.path.isfile(tar_local) and os.path.getsize(tar_local) > 0:
        with tarfile.open(tar_local) as tf:
            # filter="data" e' il default dal 3.14 e silenzia il DeprecationWarning:
            # rifiuta path assoluti e link fuori dalla destinazione. L'archivio lo
            # produciamo noi, ma il default sicuro non costa niente.
            try:
                tf.extractall(local_jobs, filter="data")
            except TypeError:      # Python < 3.12
                tf.extractall(local_jobs)
        os.remove(tar_local)
    else:
        # Nessun archivio: il chunk e' stato ucciso senza che harvest() girasse.
        # Si ricade sul trasferimento per-file, lento ma capace di recuperare da
        # entrambe le posizioni cio' che era stato completato.
        print(f"[local-pool] {chunk_remote_name}: nessun post_json.tar, fallback su scp per-file")
        for remote_jobs in (f"{remote_results_path}/{chunk_remote_name}/jobs",
                            f"{remote_temp_path}/{chunk_remote_name}/jobs"):
            os.system(f"{SSH_ENV_PREFIX_STR} scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} -r "
                      f"{remote_url}:{remote_jobs}/* {local_jobs} 2>/dev/null")

    merged = 0
    if os.path.isdir(local_jobs):
        for job_name in sorted(os.listdir(local_jobs)):
            job_src = os.path.join(local_jobs, job_name)
            if not os.path.exists(os.path.join(job_src, "finished.ok")):
                continue
            job_dst = os.path.join(result_dir, job_name)
            if os.path.exists(job_dst):
                shutil.rmtree(job_dst)
            shutil.move(job_src, job_dst)
            merged += 1
    print(f"[local-pool] chunk {chunk_remote_name}: {merged} job uniti in {result_dir}")

    # Di default il grezzo NON si cancella: resta sull'HPC come fonte, e da li'
    # si reimportera' solo cio' che serve alla fase successiva (i post_json dei
    # 60 modelli selezionati). Cancellare appena scaricato significherebbe aver
    # deciso in anticipo cosa servira', e qualunque cosa non prevista sarebbe
    # persa. Si rimuove comunque la cartella di staging, che e' solo il payload
    # spedito e non contiene risultati.
    cleanup = f"{remote_temp_path}/{chunk_remote_name}"
    if not keep_remote_output:
        cleanup += f" {remote_results_path}/{chunk_remote_name}"
    os.system(
        f"{SSH_ENV_PREFIX_STR} ssh {SSH_MULTIPLEX_ARGS_STRINGIFIED} {remote_url} "
        f"rm -rf {cleanup} 2>/dev/null"
    )


def run_sampling_local_pool(N_CONTEXT, N_SUBJECT, work_path, pool_path, chunk_total,
                             remote_url, remote_temp_path, remote_results_path,
                             pool_script_name, poll_interval_seconds=30, n_replicates=1,
                             extraction_grid_seed=46, subsample_seed=45,
                             subject_start=None, subject_end=None, compute_scores=True,
                             keep_remote_output=True):
    """
    Backend local-pool: invece di un job SLURM per simulazione (run_sampling
    con RemotePhysibossInterface), divide subjects x contexts in
    `chunk_total` fette. Ogni fetta viene sottomessa come UN job SLURM
    (sampling_pool_job.sh) che internamente esegue le sue simulazioni con
    un pool di worker locali (local_pool_chunk_worker.py), su un nodo
    intero -- stesso principio di Morris/Sobol in tubulomodel. Resta
    invocabile da Snakemake esattamente come run_sampling: sottomette via
    ssh/scp riusando la stessa infrastruttura remota gia' configurata
    (remote_url/remote_temp_path/remote_results_path), non lancia sbatch
    direttamente (Snakemake gira su una macchina diversa dall'HPC).

    Resumability: ad ogni giro, i job (subject, context) gia' presenti in
    result_dir vengono esclusi dal payload del chunk -- un chunk
    risottomesso (perche' incompleto per walltime) rifa' SOLO cio' che
    manca davvero, mai da capo.
    """
    output_dir = work_path
    result_dir = os.path.join(work_path, "results")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, N_SUBJECT, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    sim_params = SimulationParameters.get_defaults()
    # Forzato a 1: local_pool_backend.compute_workers() dimensiona il numero
    # di worker assumendo 1 thread OpenMP per simulazione (vedi
    # local_pool_backend.py), per non sovra-sottoscrivere i core del nodo.
    sim_params.num_threads = 1

    # Le work unit di QUESTA invocazione: indici globali, ma solo i subject del
    # range assegnato a questo sito. I chunk sono fette di queste, non della
    # griglia intera, cosi' l'altro sito non ne esegue nessuna in comune.
    lo, hi = resolve_subject_range(len(subjects), subject_start, subject_end)
    work_units = build_work_units(subjects, contexts, n_replicates, (lo, hi))
    if (lo, hi) != (0, len(subjects)):
        print(f"[local-pool] range di subject [{lo}, {hi}) su {len(subjects)}: "
              f"{len(work_units)} work unit di questa invocazione")
    ranges = _chunk_ranges(len(work_units), chunk_total)
    chunks_root = os.path.join(work_path, "chunks")
    os.makedirs(chunks_root, exist_ok=True)

    pending_chunks = set(range(len(ranges)))
    attempt = {c: 0 for c in pending_chunks}
    in_flight = {}  # chunk_id -> chunk_remote_name

    while pending_chunks or in_flight:
        # Submit any pending chunk that still has missing job output.
        for chunk_id in list(pending_chunks):
            pending_jobs = _pending_job_names(work_units[slice(*ranges[chunk_id])], result_dir)
            if not pending_jobs:
                pending_chunks.discard(chunk_id)
                continue
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            _prepare_chunk_payload(chunk_dir_local, pending_jobs, subjects, contexts, pool_path, sim_params)
            # Il range entra nel nome: i chunk di invocazioni diverse finivano
            # nella stessa directory remota (sampling_chunk_0_a0 per tutte), e
            # ora che l'output non si cancella piu' vi si accumulavano -- 644
            # job dir per un chunk da 322, con il tar che impacchettava anche
            # le simulazioni della run precedente.
            chunk_remote_name = f"sampling_s{lo}_{hi}_chunk_{chunk_id}_a{attempt[chunk_id]}"
            print(f"[local-pool] submitting chunk {chunk_id} ({len(pending_jobs)} task) as {chunk_remote_name}")
            slurm_job_id = _submit_chunk(chunk_dir_local, chunk_remote_name, remote_url,
                                          remote_temp_path, pool_script_name)
            in_flight[chunk_id] = {
                "remote_name": chunk_remote_name,
                "slurm_job_id": slurm_job_id,
                "submitted_at": time.time(),
            }
            pending_chunks.discard(chunk_id)

        if not in_flight:
            break

        time.sleep(poll_interval_seconds)
        for chunk_id in list(in_flight.keys()):
            meta = in_flight[chunk_id]
            chunk_remote_name = meta["remote_name"]
            status = _check_remote_chunk_status(chunk_remote_name, remote_results_path, remote_url)

            reason = None
            if status in ("OK", "ERR"):
                reason = f"marker finished.{status.lower()}"
            elif (time.time() - meta["submitted_at"]) > SLURM_GRACE_SECONDS:
                # Nessun marker. Se SLURM non ha piu' il job in coda, e' morto
                # senza che il trap sia riuscito a girare (SIGKILL, nodo caduto,
                # OOM): va raccolto e risottomesso, non atteso all'infinito.
                # _slurm_job_alive puo' tornare None (squeue irraggiungibile):
                # in quel caso non si conclude niente e si riprova al giro dopo.
                alive = _slurm_job_alive(meta["slurm_job_id"], remote_url)
                if alive is False:
                    reason = "sparito da squeue senza marker"
                elif alive is None and (time.time() - meta["submitted_at"]) > SLURM_STALE_SECONDS:
                    reason = "nessun marker e nessuna risposta da squeue"

            if reason is None:
                print(f"[local-pool] chunk {chunk_id} ({chunk_remote_name}) ancora in esecuzione...")
                continue

            print(f"[local-pool] chunk {chunk_id} ({chunk_remote_name}) da recuperare: {reason}")
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            _fetch_and_merge_chunk(chunk_remote_name, remote_results_path, remote_url, chunk_dir_local,
                                    result_dir, remote_temp_path, keep_remote_output)
            del in_flight[chunk_id]
            # Se restano job mancanti in questa fetta, verra' risottomessa
            # al prossimo giro con un nuovo attempt id.
            attempt[chunk_id] += 1
            pending_chunks.add(chunk_id)

    # Gli score aggregano su TUTTI i subject: un'invocazione che ne copre una
    # parte non ha i dati per calcolarli, e un riassunto costruito in silenzio
    # su meta' dei risultati e' peggio di un riassunto assente. Su un run
    # partizionato si calcolano dopo il merge, con --scores-only.
    if not compute_scores:
        print(f"Range di subject [{lo}, {hi}): score NON calcolati. "
              f"Uniti i risultati dei due siti, lanciare con --scores-only.")
        return
    if (lo, hi) != (0, len(subjects)):
        print(f"Computing evaluation scores per i subject [{lo}, {hi}) di questa invocazione. "
              f"Gli aggregati su TUTTI i subject vanno rifatti dopo il merge, con --scores-only.")
    else:
        print("Computing evaluation scores...")
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates,
                                subject_range=(lo, hi))


def write_initial_positions_digest(pool_path, stage_seed, out_path):
    """Digest per modello delle posizioni iniziali derivate.

    Due siti che girano codice o configurazioni diverse derivano posizioni
    diverse per gli stessi modelli, e una volta uniti i risultati la differenza
    non e' piu' visibile: le simulazioni hanno lo stesso nome e sembrano
    confrontabili. Il confronto va fatto PRIMA del merge, ed e' lo stesso
    ragionamento del controllo di equivalenza del converter -- con la differenza
    che qui si confronta cio' che viene DERIVATO, non cio' che un file dichiara.
    """
    subjects = Subjects.get_random_vector(pool_path, stage_seed=stage_seed)
    entries = {}
    for subject in subjects:
        ip = subject.initial_positions
        entries[f"{subject.model.boolean_family}/{subject.model.boolean_model}"] = {
            "type": ip.type,
            "center": [float(ip.center[0]), float(ip.center[1])],
            "density": float(ip.density),
            "cell_type": ip.cell_type,
            "mode": ip.mode,
            "length": float(ip.length),
            "seed": ip.seed,
            "n_cells": len(ip.get_cells()),
        }
    payload = {"stage_seed": stage_seed, "n_models": len(entries), "models": entries}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["digest"] = hashlib.sha256(blob).hexdigest()
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"Digest posizioni iniziali: {len(entries)} modelli, sha256={payload['digest']}")
    print(f"Scritto in {out_path}. Confrontarlo fra i siti PRIMA di unire i risultati.")
    return payload


def compare_initial_positions_digests(path_a, path_b):
    """Confronta due digest e riporta i modelli che divergono. 0 = identici."""
    a, b = json.load(open(path_a)), json.load(open(path_b))
    if a.get("digest") == b.get("digest"):
        print(f"Digest identici ({a.get('digest')}): {a.get('n_models')} modelli.")
        return 0
    ma, mb = a.get("models", {}), b.get("models", {})
    solo_a, solo_b = sorted(set(ma) - set(mb)), sorted(set(mb) - set(ma))
    diversi = sorted(k for k in set(ma) & set(mb) if ma[k] != mb[k])
    print(f"DIGEST DIVERSI: {len(diversi)} modelli con posizione diversa, "
          f"{len(solo_a)} solo in A, {len(solo_b)} solo in B")
    for k in diversi[:10]:
        print(f"  {k}: A={ma[k]} B={mb[k]}")
    for k in (solo_a[:5] + solo_b[:5]):
        print(f"  presente da un lato solo: {k}")
    return len(diversi) + len(solo_a) + len(solo_b)


def check_merged_results(work_path, pool_path, N_SUBJECT, N_CONTEXT, n_replicates,
                          extraction_grid_seed=46, subsample_seed=45):
    """Ogni (subject, contesto, replica) presente esattamente una volta nella
    result_dir unita. Un buco fra due range e' un dato mancante; una
    sovrapposizione e' innocua ma va comunque riportata."""
    result_dir = os.path.join(work_path, "results")
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, N_SUBJECT, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    attese = build_work_units(subjects, contexts, n_replicates)
    nomi_attesi = {_job_name(i, c, r) for (i, c, r) in attese}
    presenti = {d for d in os.listdir(result_dir)
                if simulation_is_present(result_dir, d)} if os.path.isdir(result_dir) else set()

    mancanti, inattesi = sorted(nomi_attesi - presenti), sorted(presenti - nomi_attesi)
    print(f"attese {len(nomi_attesi):,} simulazioni ({len(subjects)} subject x "
          f"{len(contexts)} contesti x {n_replicates} repliche), presenti {len(presenti):,}")
    if mancanti:
        subj_mancanti = sorted({int(n.split("_")[1]) for n in mancanti})
        print(f"MANCANTI: {len(mancanti):,}, su {len(subj_mancanti)} subject "
              f"(es. {mancanti[:3]}; subject {subj_mancanti[:5]})")
    if inattesi:
        print(f"INATTESE: {len(inattesi):,} cartelle non corrispondenti a nessuna work unit "
              f"(es. {inattesi[:3]})")
    if not mancanti and not inattesi:
        print("COMPLETO: ogni work unit presente esattamente una volta.")
    return len(mancanti) + len(inattesi)


def compute_scores_only(N_CONTEXT, N_SUBJECT, work_path, pool_path,
                         extraction_grid_seed=46, subsample_seed=45, n_replicates=1,
                         subject_start=None, subject_end=None):
    """Calcola gli score su una result_dir gia' completa -- il passo finale di un
    run partizionato, dopo che i risultati dei due siti sono stati uniti."""
    output_dir = work_path
    result_dir = os.path.join(work_path, "results")
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, N_SUBJECT, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    lo, hi = resolve_subject_range(len(subjects), subject_start, subject_end)
    missing = [(i, c, r)
               for (i, c, r) in build_work_units(subjects, contexts, n_replicates, (lo, hi))
               if not simulation_is_present(result_dir, _job_name(i, c, r))]
    if missing:
        raise SystemExit(
            f"Risultati incompleti: mancano {len(missing)} simulazioni su "
            f"{(hi - lo) * len(contexts) * n_replicates} nel range [{lo}, {hi}) "
            f"(es. {missing[:3]}). Gli score si calcolano solo sull'insieme completo.")
    print(f"Computing evaluation scores su {hi - lo} subject [{lo}, {hi}) x {len(contexts)} "
          f"contesti x {n_replicates} repliche...")
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates,
                                subject_range=(lo, hi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run sensitivity analysis for PhysiBoSS simulations')
    
    parser.add_argument('N_Context', type=int, help='Number of contexts to sample')
    parser.add_argument('N_Subject', type=int, help='Number of subjects to sample')
    parser.add_argument('pool_path', type=str, help='Path to the pool of boolean models')
    parser.add_argument('work_path', type=str, help='Working directory path for output files')
    parser.add_argument('--use-remote', action='store_true', help='Enable remote execution')
    parser.add_argument('--remote-url', type=str, default=None, 
                        help='Remote URL for job submission (required if --use-remote is set)')
    parser.add_argument('--remote-results-path', type=str, default=None,
                        help='Remote HPC results path (required if --use-remote is set)')
    parser.add_argument('--remote-failed-path', type=str, default=None,
                        help='Remote HPC failed jobs path (required if --use-remote is set)')
    parser.add_argument('--remote-temp-path', type=str, default=None,
                        help='Remote HPC temporary path (required if --use-remote is set)')
    parser.add_argument('--max-jobs-stop', type=int, default=480,
                        help='Maximum number of concurrent remote jobs before stopping (default: 480)')
    parser.add_argument('--max-jobs-resume', type=int, default=210,
                        help='Resume submitting jobs when count drops below this (default: 210)')
    parser.add_argument('--remote-script-name', type=str, default="remote_job.sh",
                        help='Name of the remote script to be used for job submission (default: remote_job.sh)')
    parser.add_argument('--backend', choices=['remote-per-job', 'local-pool'], default='local-pool',
                        help='local-pool (default): pochi job SLURM (--chunk-total), ciascuno esegue le sue '
                             'simulazioni con un pool di worker locali su un nodo intero (stile tubulomodel '
                             'Morris/Sobol). remote-per-job: un job SLURM per simulazione -- selezionabile '
                             'esplicitamente se lo sbatch dedicato per local-pool non e\' ancora pronto sull\'HPC.')
    parser.add_argument('--chunk-total', type=int, default=10,
                        help='Solo --backend local-pool: in quante fette dividere subjects x contexts (default: 10)')
    parser.add_argument('--pool-script-name', type=str, default="sampling_pool_job.sh",
                        help='Solo --backend local-pool: script sbatch remoto per un chunk (default: sampling_pool_job.sh)')
    parser.add_argument('--poll-interval', type=int, default=30,
                        help='Solo --backend local-pool: secondi fra un poll e l\'altro dei chunk in esecuzione (default: 30)')
    parser.add_argument('--sampling-seed', type=int, default=45,
                        help='Seed per la generazione di subjects/contexts (R3.4.a rebuttal, reviewer 3). '
                             'Usato anche per selezionare quali dei 2000 contesti di estrazione compongono '
                             'i 215 del sampling (subsample_pairwise_from_pool).')
    parser.add_argument('--extraction-grid-seed', type=int, default=46,
                        help='Stesso seed di --grid-seed in data_extraction_hpc.py (config.yaml: '
                             'EXTRACTION_GRID_SEED): serve per ricostruire l\'IDENTICA griglia a 2000 contesti '
                             'da cui i 215 del sampling vengono sottocampionati (mai contesti generati ex novo).')
    parser.add_argument('--replicates', type=int, default=3,
                        help='R3.5.a rebuttal (reviewer 3): repliche stocastiche per (subject, context) '
                             '(random_seed diverso, stessa combo), per stimare la variabilita\' dovuta al simulatore (default: 3)')

    parser.add_argument('--subject-start', type=int, default=None,
                        help='Primo subject di questa invocazione (incluso). Serve a dividere il '
                             'filtraggio fra due cluster: entrambi enumerano TUTTI i subject e i '
                             'contesti (numerazione globale, nomi di job che non collidono) e '
                             'ciascuno sottomette solo il proprio range. Non dividere invece la '
                             'cartella del pool: la ripartirebbero entrambi da zero.')
    parser.add_argument('--subject-end', type=int, default=None,
                        help='Ultimo subject di questa invocazione (ESCLUSO). Range mezzo-aperto, '
                             'cosi\' [0,N) e [N,M) sono complementari senza sovrapposizioni.')
    parser.add_argument('--delete-remote-output', action='store_true',
                        help="Cancella l'output grezzo sull'HPC dopo averne scaricato i post_json. "
                             "Di default resta li': e' la fonte da cui si reimportera' solo cio' che "
                             "serve alla fase successiva, e cancellarlo subito vorrebbe dire aver "
                             "gia' deciso cosa servira'.")
    parser.add_argument('--scores-only', action='store_true',
                        help='Non simula niente: calcola gli score di valutazione su una result_dir '
                             'gia\' completa. E\' il passo finale di un run partizionato, dopo aver '
                             'unito i risultati dei due siti.')
    parser.add_argument('--compare-digests', type=str, nargs=2, default=None,
                        metavar=('A', 'B'),
                        help='Confronta due digest di posizioni iniziali e riporta i modelli che '
                             'divergono. Esce non-zero se differiscono.')
    parser.add_argument('--check-merged', action='store_true',
                        help='Verifica che la result_dir unita contenga ogni (subject, contesto, '
                             'replica) esattamente una volta: riporta i buchi lasciati fra due range '
                             'e le cartelle inattese. Esce non-zero se qualcosa non torna.')
    parser.add_argument('--initial-positions-digest', type=str, default=None,
                        help='Scrive il digest per modello delle posizioni iniziali derivate e esce. '
                             'I due siti lo confrontano PRIMA di unire i risultati: se girano codice '
                             'o configurazioni diverse producono posizioni diverse per gli stessi '
                             'modelli, e nel merge la differenza non si vedrebbe.')

    args = parser.parse_args()

    # R3.4.a rebuttal: seed dedicato per questa fase -- non ha effetto se
    # subjects.csv/contexts.pickle esistono gia' (_load_or_generate_subjects_contexts
    # li ricarica da disco senza generare nulla di nuovo).
    random.seed(args.sampling_seed)
    np.random.seed(args.sampling_seed)

    if args.compare_digests:
        sys.exit(1 if compare_initial_positions_digests(*args.compare_digests) else 0)

    if args.initial_positions_digest:
        write_initial_positions_digest(args.pool_path, args.sampling_seed, args.initial_positions_digest)
        sys.exit(0)

    if args.check_merged:
        sys.exit(1 if check_merged_results(args.work_path, args.pool_path, args.N_Subject,
                                            args.N_Context, args.replicates,
                                            args.extraction_grid_seed, args.sampling_seed) else 0)

    if args.scores_only:
        compute_scores_only(args.N_Context, args.N_Subject, args.work_path, args.pool_path,
                            extraction_grid_seed=args.extraction_grid_seed,
                            subsample_seed=args.sampling_seed, n_replicates=args.replicates,
                            subject_start=args.subject_start, subject_end=args.subject_end)
        sys.exit(0)

    if args.backend == 'local-pool':
        if not args.remote_url:
            parser.error("--remote-url is required when --backend local-pool is set")
        if not args.remote_results_path:
            parser.error("--remote-results-path is required when --backend local-pool is set")
        if not args.remote_temp_path:
            parser.error("--remote-temp-path is required when --backend local-pool is set")

        print("==================================================")
        print("Starting sampling (backend=local-pool) with parameters:")
        for arg, value in vars(args).items():
            print(f"  {arg}: {value}")
        print("==================================================")

        run_sampling_local_pool(
            args.N_Context, args.N_Subject, args.work_path, args.pool_path, args.chunk_total,
            remote_url=args.remote_url, remote_temp_path=args.remote_temp_path,
            remote_results_path=args.remote_results_path, pool_script_name=args.pool_script_name,
            poll_interval_seconds=args.poll_interval, n_replicates=args.replicates,
            extraction_grid_seed=args.extraction_grid_seed, subsample_seed=args.sampling_seed,
            subject_start=args.subject_start, subject_end=args.subject_end,
            keep_remote_output=not args.delete_remote_output,
        )
        sys.exit(0)

    # Validate that all remote parameters are provided if use_remote is True
    if args.use_remote:
        if not args.remote_url:
            parser.error("--remote-url is required when --use-remote is set")
        if not args.remote_results_path:
            parser.error("--remote-results-path is required when --use-remote is set")
        if not args.remote_failed_path:
            parser.error("--remote-failed-path is required when --use-remote is set")
        if not args.remote_temp_path:
            parser.error("--remote-temp-path is required when --use-remote is set")
        if not args.remote_script_name:
            parser.error("--remote-script-name is required when --use-remote is set")

    #Initialize the physiboss interface
    if args.use_remote:
        physiboss = RemotePhysibossInterface(
            boolean_model_pool=args.pool_path,
            remote_hpc_results_path=args.remote_results_path,
            remote_hpc_failed_path=args.remote_failed_path,
            hpc_temp_path=args.remote_temp_path,
            hpc_login=args.remote_url,
            hpc_script_name=args.remote_script_name
        )
        max_jobs_stop = args.max_jobs_stop
        max_jobs_resume = args.max_jobs_resume
    else:
        physiboss = LocalPhysibossInterface(args.pool_path, args.work_path + "/results")
        max_jobs_stop = None
        max_jobs_resume = None

    print("==================================================")
    print("Starting sampling with parameters:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("==================================================")

    run_sampling(args.N_Context, args.N_Subject, args.work_path, args.pool_path, physiboss, max_jobs_stop, max_jobs_resume,
                 n_replicates=args.replicates, extraction_grid_seed=args.extraction_grid_seed, subsample_seed=args.sampling_seed)

