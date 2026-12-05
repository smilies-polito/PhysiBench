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
import csv
import re
import concurrent.futures
from simulation_model_protocol import SimulationParameters
import evaluation_functions as ef
from evaluation_functions import AliveCellsFunction, CircularEvaluationFunction, SpatialEvaluationFunctionType, SquaredEvaluationFunction
from initial_positions import (InitialPosition, model_stream, log_coverage_parameters, N_INITIAL_CONDITIONS,
                               get_initial_condition, load_initial_conditions)
from physiboss import ModelParameters, Protocols, RemotePhysiboss, LocalPhysiboss, SSH_MULTIPLEX_ARGS_STRINGIFIED, run_command
from doe_covering_array import numbered_contexts
import local_pool_backend as lpb
import offline_store as ostore
import pool_accounts as pa
import subprocess
import numpy as np
import time
### Produce a pool of << Subject of analysis; Context>, Function Value>
MAX_REMOTE_JOBS_STOPS_AT = 160*3
MAX_REMOTE_JOBS_RESUME_AT = 70*3

# Sampling Subject - Model + Initial condition to be tested
# Change offline-dataset-simulations (design D2): un subject per modello del
# selected_pool, con UNA delle 5 condizioni iniziali condivise. L'assegnazione e'
# bilanciata dentro ogni interfaccia (7 mutanti per condizione su 35), con un
# rimescolamento seedato da (SAMPLING_SEED, interfaccia): non dipende dalle altre
# interfacce ne' dall'ordine di enumerazione. La geometria non e' piu' per
# modello: sta in initial_conditions.json, e il subject porta solo il numero.
SUBJECTS_HEADER = ["index", "family", "model", "interface", "initial_condition"]


@dataclass
class Subjects:
    initial_positions: InitialPosition
    model: ModelParameters
    interface: str = ""
    initial_condition: int = 0

    def csv_row(self, index):
        return [index, self.model.boolean_family, self.model.boolean_model, self.interface, self.initial_condition]


def _v_index(model):
    """V12 -> 12: i mutanti di un'interfaccia in ordine V, numerico."""
    return int(model[1:]) if model[:1] == "V" and model[1:].isdigit() else model


def pool_models(pool_path):
    """(famiglia, modello, interfaccia) per ogni .bnd del pool, famiglie e modelli
    in ordine di nome (la stessa enumerazione di prima: l'indice del subject e'
    la posizione in questo elenco). L'interfaccia viene da pool_index.json."""
    models = []
    families = sorted(x for x in os.listdir(pool_path) if os.path.isdir(os.path.join(pool_path, x)))
    for family in families:
        index_path = os.path.join(pool_path, family, "pool_index.json")
        with open(index_path) as f:
            pool_index = json.load(f)
        for name in sorted(x for x in os.listdir(os.path.join(pool_path, family)) if x.endswith(".bnd")):
            model = name[:-len(".bnd")]
            if model not in pool_index:
                raise SystemExit(f"{index_path}: model {model} has a .bnd file but no entry")
            models.append((family, model, pool_index[model]["interface"]))
    return models


def check_pool_count(pool_path, n_models, mutants_per_interface):
    """Numero di modelli = interfacce x mutanti per interfaccia (design D8): il
    conteggio viene dal pool, non dal config, e si confronta con la selezione."""
    with open(os.path.join(pool_path, "interface_assignment.jsonl")) as f:
        n_interfaces = sum(1 for line in f if line.strip())
    expected = n_interfaces * int(mutants_per_interface)
    if n_models != expected:
        raise SystemExit(
            f"Selected pool {pool_path}: {n_models} models (.bnd files), expected {expected} = "
            f"{n_interfaces} interfaces x {mutants_per_interface} mutants. Fix the pool before sampling.")
    return expected


def assign_initial_conditions(models, sampling_seed, n_conditions=N_INITIAL_CONDITIONS):
    """{(famiglia, modello): condizione 1..n}, bilanciata dentro ogni interfaccia.

    Per interfaccia: mutanti in ordine V, la lista [1]*m + [2]*m + ... + [n]*m
    rimescolata con model_stream(sampling_seed, interfaccia, "initial_condition");
    l'elemento j va al j-esimo mutante. Un numero di mutanti non divisibile per n
    e' un errore: le condizioni non si potrebbero bilanciare."""
    by_interface = {}
    for family, model, interface in models:
        by_interface.setdefault(interface, []).append((family, model))
    assignment = {}
    for interface in sorted(by_interface):
        mutants = sorted(by_interface[interface], key=lambda fm: _v_index(fm[1]))
        if len(mutants) % n_conditions:
            raise SystemExit(f"Interface {interface}: {len(mutants)} mutants, not divisible by "
                             f"{n_conditions} initial conditions; the assignment cannot be balanced.")
        labels = [k for k in range(1, n_conditions + 1) for _ in range(len(mutants) // n_conditions)]
        model_stream(sampling_seed, interface, "initial_condition").shuffle(labels)
        for key, k in zip(mutants, labels):
            assignment[key] = k
    return assignment


def build_subjects(pool_path, sampling_seed, conditions, mutants_per_interface):
    """Un subject per modello del pool, con la sua condizione e la sua InitialPosition
    presa da initial_conditions.json (mai estratta qui)."""
    log_coverage_parameters()
    models = pool_models(pool_path)
    check_pool_count(pool_path, len(models), mutants_per_interface)
    assignment = assign_initial_conditions(models, sampling_seed)
    return [Subjects(initial_positions=get_initial_condition(conditions, assignment[(family, model)]),
                     model=ModelParameters(boolean_family=family, boolean_model=model),
                     interface=interface, initial_condition=assignment[(family, model)])
            for family, model, interface in models]


def write_subjects_csv(path, subjects):
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUBJECTS_HEADER)
        for i, subject in enumerate(subjects):
            writer.writerow(subject.csv_row(i))
    os.replace(tmp, path)


def read_subjects_csv(path):
    """Le righe di subjects.csv come dict. Un file senza l'intestazione nuova (il
    formato vecchio, con la geometria per modello) e' un errore."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != SUBJECTS_HEADER:
            raise SystemExit(f"{path}: header {header}, expected {SUBJECTS_HEADER}. It is the old format "
                             f"or another file; it is not read.")
        return [dict(zip(SUBJECTS_HEADER, row)) for row in reader if row]


# Sampling Context - Protocol to be tested with the Subject
@dataclass
class Context:
    #protocol.initial position is ignored and replaced by the one in the Subject
    protocol: Protocols

    number: int = 0   # numero del contesto nella numerazione unica (index c -> c + 1)

    @staticmethod
    def get_covering_vector(N, extraction_grid_seed, subsample_seed, extraction_grid_size=2000):
        """I contesti 1..N della numerazione unica (doe_covering_array.numbered_contexts,
        change offline-dataset-simulations, design D3): l'indice c dell'offline e' il
        contesto numero c + 1, lo stesso per conversione ed estrazione. Frazioni, come
        i 48 protocolli online (absolute=False): i minuti li calcola stimulation_minutes."""
        numbered = numbered_contexts(extraction_grid_seed, subsample_seed, n_offline=N,
                                     grid_size=extraction_grid_size)
        return [Context(protocol=Protocols(treatment_duration=c["td"], treatment_period=c["tp"],
                                           xmin=c["xmin"], xmax=c["xmax"], ymin=c["ymin"], ymax=c["ymax"],
                                           initial_positions=None, absolute=False),
                        number=c["number"])
                for c in numbered[:N]]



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

@dataclass
class PoolSpec:
    """Cio' che serve, oltre al pool, per costruire i subject (prima era il solo
    N_SUBJECT del config): il file delle condizioni iniziali e i mutanti per
    interfaccia (config MUTATION.N), con cui si controlla il numero di modelli."""
    initial_conditions_path: str
    mutants_per_interface: int


def _contexts_rows(contexts):
    return [(c.number, c.protocol.treatment_period, c.protocol.treatment_duration, c.protocol.xmin,
             c.protocol.xmax, c.protocol.ymin, c.protocol.ymax) for c in contexts]


def _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT, extraction_grid_seed, subsample_seed):
    """
    Subjects e contesti del sampling, condivisi da tutti i backend.

    Si ricostruiscono sempre dal pool, dalle condizioni rilasciate e dai seed
    (costa poco ed e' deterministico). Se subjects.csv/contexts.pickle esistono
    gia' (ripresa) devono coincidere con la ricostruzione: un piano registrato
    diverso dal pool attuale ferma il run invece di essere rigenerato in silenzio,
    perche' cambierebbe l'assegnazione delle condizioni a meta' campagna.
    """
    subjects_file = os.path.join(work_path, "subjects.csv")
    contexts_file = os.path.join(work_path, "contexts.pickle")
    conditions = load_initial_conditions(spec.initial_conditions_path)
    subjects = build_subjects(pool_path, subsample_seed, conditions, spec.mutants_per_interface)
    contexts = Context.get_covering_vector(N_CONTEXT, extraction_grid_seed, subsample_seed)

    if os.path.exists(subjects_file):
        recorded = read_subjects_csv(subjects_file)
        expected = [dict(zip(SUBJECTS_HEADER, map(str, sub.csv_row(i)))) for i, sub in enumerate(subjects)]
        if recorded != expected:
            diff = next((i for i, (a, b) in enumerate(zip(recorded, expected)) if a != b),
                        min(len(recorded), len(expected)))
            raise SystemExit(
                f"{subjects_file} does not match the current pool and seeds: {len(recorded)} recorded "
                f"subjects, {len(expected)} expected; first difference at index {diff} "
                f"(recorded {recorded[diff] if diff < len(recorded) else None}, expected "
                f"{expected[diff] if diff < len(expected) else None}). Not regenerated.")
    if os.path.exists(contexts_file):
        with open(contexts_file, "rb") as f:
            recorded_contexts = pickle.load(f)
        if _contexts_rows(recorded_contexts) != _contexts_rows(contexts):
            raise SystemExit(f"{contexts_file} does not match the shared context numbering "
                             f"(contexts 1-{N_CONTEXT}). Not regenerated.")

    if not os.path.exists(subjects_file):
        write_subjects_csv(subjects_file, subjects)
    if not os.path.exists(contexts_file):
        tmp_ctx = f"{contexts_file}.tmp"
        with open(tmp_ctx, "wb") as f:
            pickle.dump(contexts, f)
        os.replace(tmp_ctx, contexts_file)
    return subjects, contexts


def run_sampling(N_CONTEXT, spec, work_path, pool_path, physiboss, max_jobs_stop=None, max_jobs_resume=None,
                  n_replicates=1, *, extraction_grid_seed, subsample_seed, max_live_cells=None):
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

    # Load or generate subjects and contexts (stessa funzione del backend local-pool)
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    num_sent = len(os.listdir(result_dir))
    results = physiboss.get_job_list()
    num_received = len(results)
    print(f"Sampling: {len(subjects)} subjects x {len(contexts)} contexts; {num_received} results already present.")


    simulationParameters = offline_sim_params(max_live_cells)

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
    # Gli score leggono dallo store (change offline-compact-chunk-storage): i risultati
    # recuperati in results/ ci entrano qui, una volta sola.
    store = result_store(result_dir)
    name = ostore.free_name(store.store_dir, "remote_backend")
    if ostore.store_from_dir(result_dir, store.store_dir, name, skip=store.where):
        store.add_published(name)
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
    # Indice dell'ultimo frame dalle impostazioni (max_time / intervallo di salvataggio,
    # 2160 / 60 = 36), non dalla prima simulazione letta: quella potrebbe essersi fermata
    # al tetto e avere un numero diverso di frame (D5b).
    _defaults = SimulationParameters.get_defaults()
    expected_last_index = int(round(_defaults.max_time / _defaults.save_interval))
    n_fn = len(evaluation_functions)
    last_index = expected_last_index

    def _complete(i):
        step_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}.csv")
        step_rep_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}_replicates.csv")
        if os.path.isfile(step_csv) and os.path.isfile(step_rep_csv):
            with open(step_csv, "r") as f_check:
                return sum(1 for _ in f_check) == len(contexts) + 1
        return False

    # Change offline-compact-chunk-storage (D6): le simulazioni si leggono dallo store
    # in un solo passaggio, invece di aprire un file per simulazione.
    todo = [i for i in range(lo, hi) if not _complete(i)]
    wanted = {_job_name(i, c, r) for i in todo for c in range(len(contexts)) for r in range(n_replicates)}
    require_migrated(result_dir, wanted)
    store = result_store(result_dir)
    computed = {}
    for job, record in store.iter_records(wanted):
        if stopped_at_cell_cap(result_dir, job) or not record["frames"]:
            # Fermata al tetto: il suo ultimo frame non e' la fine del tempo
            # simulato. Valore mancante, contato in cell_cap_report.csv (D5b).
            computed[job] = [np.nan] * n_fn
            continue
        try:
            computed[job] = ef.evaluate_frame(*last_frame_from_store(record))
        except Exception:
            computed[job] = [np.nan] * n_fn

    for i in todo:
        scores = [[None] * n_replicates for _ in range(len(contexts))]
        n_present = 0
        for context_index in range(len(contexts)):
            for replicate_idx in range(n_replicates):
                job_dir_name = _job_name(i, context_index, replicate_idx)
                if job_dir_name not in computed:
                    print(f"Skipping subject {i}, context {context_index}, "
                          f"replicate {replicate_idx}: nessun cell_data.")
                    scores[context_index][replicate_idx] = [np.nan] * n_fn
                    continue
                n_present += 1
                scores[context_index][replicate_idx] = computed[job_dir_name]

        if n_present == 0:
            print(f"Subject {i}: nessuna simulazione disponibile, salto.")
            continue

        step_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}.csv")
        step_rep_csv = os.path.join(output_dir, f"{i}_evaluation_step_{last_index}_replicates.csv")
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
#
# Change offline-compact-chunk-storage: i risultati non stanno piu' in
# results/<job>/post_json/ (una cartella e quattro file per simulazione, ~50.000
# file per chunk sul disco NFS) ma in store/, un file compatto e un indice per
# tentativo di chunk (offline_store.py). result_dir resta il nome con cui le
# funzioni si passano il posto dei risultati: lo store e' la cartella store/
# accanto a results/. Una simulazione e' fatta quando e' in un indice (D5).

_STORES = {}


def result_store(result_dir):
    """Lo store dei risultati (work_path/store), caricato una volta per processo."""
    key = os.path.abspath(result_dir)
    if key not in _STORES:
        _STORES[key] = ostore.OfflineStore(os.path.join(os.path.dirname(key), "store"))
    return _STORES[key]


_LEGACY = {}


def legacy_results(result_dir):
    """Simulazioni ancora nel formato vecchio, una cartella per simulazione in results/,
    finche' la migrazione non e' finita (D5, decisione dell'utente del 2026-12-04). Il
    vecchio client ci spostava solo job con finished.ok, con un rename atomico: una
    cartella li' e' una simulazione finita. Letta una volta per processo con un solo
    os.scandir; dopo il cambio non ci entra piu' niente."""
    key = os.path.abspath(result_dir)
    if key not in _LEGACY:
        names = frozenset()
        if os.path.isdir(key):
            t0 = time.time()
            with os.scandir(key) as it:
                names = frozenset(e.name for e in it)
            print(f"[store] results/ (formato vecchio, da migrare): {len(names):,} simulazioni "
                  f"contate come fatte ({time.time() - t0:.0f} s)", flush=True)
        _LEGACY[key] = names
    return _LEGACY[key]


def simulation_is_present(result_dir, job_name):
    """Una simulazione conta come fatta quando e' nell'indice di un tentativo salvato
    (D5), o finche' la migrazione non e' finita quando ha ancora la sua cartella in
    results/. Lo stesso criterio decide cosa risottomettere, quindi cambia in un punto solo."""
    return result_store(result_dir).has(job_name) or job_name in legacy_results(result_dir)


def require_migrated(result_dir, job_names):
    """Score e cell_cap_report leggono solo lo store: se una simulazione fatta e' ancora
    solo in results/ si fermano, invece di scrivere valori mancanti (D5). Rilegge gli
    indici, perche' la migrazione li pubblica mentre il client gira."""
    key = os.path.abspath(result_dir)
    _STORES[key] = store = ostore.OfflineStore(os.path.join(os.path.dirname(key), "store"))
    legacy = legacy_results(result_dir)
    left = sorted(j for j in job_names if j in legacy and not store.has(j))
    if left:
        raise SystemExit(f"{len(left):,} simulazioni sono ancora solo in results/ (es. {left[0]}): "
                         f"finire la migrazione (migrate_results_to_store.py) prima di score e cell_cap_report.")


def stopped_at_cell_cap(result_dir, job_name):
    """True se la simulazione si e' fermata al tetto di cellule: campo stop del suo
    run_info, copiato nell'indice (change offline-dataset-failures-cell-cap D4)."""
    return result_store(result_dir).stop(job_name) == "cell_cap"


def write_cell_cap_report(subjects, work_units, result_dir, path):
    """cell_cap_report.csv (D6): per modello, simulazioni completate e quante si sono
    fermate al tetto di cellule. Ricostruito dagli indici a ogni fine run, cosi' e' giusto
    anche dopo una ripresa. Lo legge il filtro: un modello che tocca il tetto sempre."""
    require_migrated(result_dir, [_job_name(i, c, r) for (i, c, r) in work_units])
    counts = {}
    for (i, c, r) in work_units:
        job = _job_name(i, c, r)
        if not simulation_is_present(result_dir, job):
            continue
        done, capped = counts.get(i, (0, 0))
        counts[i] = (done + 1, capped + int(stopped_at_cell_cap(result_dir, job)))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "family", "model", "completed", "cell_cap"])
        for i in sorted(counts):
            m = subjects[i].model
            w.writerow([i, m.boolean_family, m.boolean_model, counts[i][0], counts[i][1]])
    os.replace(tmp, path)
    n_capped = sum(v[1] for v in counts.values())
    print(f"cell_cap_report: {n_capped} simulazioni fermate al tetto su {sum(v[0] for v in counts.values())}, "
          f"{sum(1 for v in counts.values() if v[1])} modelli ({path})")


def last_frame_from_store(record):
    """(x, y, fase) dell'ultimo frame di una riga dello store, posizioni a 0,01 um."""
    cell_data = ostore.decode_cell_data({"frames": record["frames"][-1:]})
    fr = next(iter(cell_data.values()))
    return fr["x_position"], fr["y_position"], fr["current_phase"]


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


def _slurm_time(value):
    """Limite SLURM "HH:MM:SS" (argparse type), al massimo 24:00:00."""
    m = re.fullmatch(r"(\d{1,2}):([0-5]\d):([0-5]\d)", str(value).strip())
    if not m or not (0 < int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) <= 24 * 3600):
        raise argparse.ArgumentTypeError(f"time limit must be \"HH:MM:SS\", > 0 and <= 24:00:00, got {value!r}")
    return str(value).strip()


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


def _fetch_and_merge_chunk(chunk_remote_name, account, chunk_dir_local, result_dir,
                            expected_job_names=None, records_dir=None):
    """
    Recupera (best-effort: anche se il chunk e' finito in errore/walltime,
    tutto cio' che e' gia' stato completato ha comunque un finished.ok
    per-task) i job gia' completati e li salva nello store, un file compatto e
    un indice per tentativo (change offline-compact-chunk-storage, D7).
    Mai perde lavoro gia' fatto, anche se il chunk nel complesso non ha
    finito in tempo. account: il pool_accounts.PoolAccount su cui il tentativo
    e' stato sottomesso (change two-hpc-accounts-offline): tutto passa da li'.
    """
    store = result_store(result_dir)
    local_jobs = os.path.join(chunk_dir_local, "fetched_jobs")
    local_tar = os.path.join(chunk_dir_local, "post_json.tar")
    os.makedirs(local_jobs, exist_ok=True)
    # Due sorgenti, non una. results/<chunk>/jobs e' dove harvest() sposta i job
    # quando lo script riesce a girare (fine normale, errore, SIGTERM da
    # walltime). jobs/<chunk>/jobs e' dove restano se il job e' stato ucciso
    # di brutto e nessun trap e' partito: i task completati hanno comunque il
    # loro finished.ok, e senza questa seconda scp andrebbero persi e rifatti.
    # Prima l'archivio: harvest() impacchetta i soli post_json, cioe' ~2 KB per
    # simulazione invece dei ~6 MB del MultiCellDS. Un file solo invece di
    # ~25.000, il che conta piu' dei byte: con lo scp per-file il fetch costava
    # 18 volte il calcolo.
    # Qualche tentativo prima di arrendersi (download_chunk_tar): harvest() scrive
    # il tar PRIMA del marker, ma su filesystem di rete il marker puo' diventare
    # visibile per primo. Helper condiviso con l'estrazione (design D7).
    # L'archivio non si scompatta piu': si legge in streaming e diventa uno store
    # (change offline-compact-chunk-storage). Scompattarlo creava ~50.000 file per
    # chunk sul disco NFS, e con il disco conteso un chunk restava fermo oltre un'ora.
    tar_ok = lpb.download_chunk_tar(lambda remote, local: account.scp_from(remote, local),
                                    f"{account.results}/{chunk_remote_name}/post_json.tar",
                                    local_tar, local_jobs, extract=False)
    store_name = ostore.free_name(store.store_dir, chunk_remote_name)
    # Mai un job che e' ancora in results/: quelli li salva solo la migrazione, cosi' i due
    # non scrivono mai la stessa simulazione in due indici (D5, D8).
    skip = set(store.where) | legacy_results(result_dir)
    if tar_ok:
        published = ostore.store_from_tar(local_tar, store.store_dir, store_name, local_jobs,
                                          skip=skip)
        os.remove(local_tar)
    else:
        # Nessun archivio: il chunk e' stato ucciso senza che harvest() girasse.
        # Si ricade sul trasferimento per-file, lento ma capace di recuperare da
        # entrambe le posizioni cio' che era stato completato.
        print(f"[local-pool] {chunk_remote_name}: nessun post_json.tar, fallback su scp per-file")
        for remote_jobs in (f"{account.results}/{chunk_remote_name}/jobs",
                            f"{account.jobs}/{chunk_remote_name}/jobs"):
            account.scp_from(f"{remote_jobs}/*", local_jobs, recursive=True)
        # Anche i marker .err e i log delle fallite (D1): senza, una simulazione
        # fallita in un chunk ucciso sembrerebbe solo "non partita".
        os.makedirs(os.path.join(local_jobs, "markers"), exist_ok=True)
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/markers/*.err",
                         os.path.join(local_jobs, "markers") + "/")
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/failed_logs", local_jobs + "/", recursive=True)
        published = ostore.store_from_dir(local_jobs, store.store_dir, store_name, skip=skip)
    if published:
        store.add_published(store_name)
    merged = len(published)
    print(f"[local-pool] chunk {chunk_remote_name} ({account.name}): {merged} job salvati" +
          (f" in {os.path.join(store.store_dir, store_name + ostore.STORE_SUFFIX)}" if merged else ""))
    lpb.keep_chunk_records(local_jobs, records_dir or os.path.join(os.path.dirname(result_dir), "chunk_logs",
                                                               chunk_remote_name))

    # Il grezzo non lascia mai il nodo (design D7): sull'HPC restano solo le
    # cartelle del chunk, con payload e tar. Si cancellano quando l'HPC non ha piu'
    # nessun cell_data che manchi in locale (change pre-offline-fixes, D3-D5).
    expected = list(expected_job_names or [])
    missing = [j for j in expected if not simulation_is_present(result_dir, j)]
    removable, why = lpb.remote_dirs_removable(tar_ok, missing, lambda: account.list_cell_jobs(chunk_remote_name))
    if not removable:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: output remoto NON cancellato.")
        return merged
    if missing:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: output remoto cancellato.")
    account.remove(chunk_remote_name)
    return merged


def offline_sim_params(max_live_cells):
    """SimulationParameters dell'offline: tetto sulle sole cellule vive, al valore del
    config (change offline-dataset-failures-cell-cap). L'estrazione usa gli stessi
    (data_extraction_hpc.extraction_sim_params): lo richiede il test di riuso."""
    sim_params = SimulationParameters.get_defaults()
    if max_live_cells is None:
        raise SystemExit("max_live_cells mancante: --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)")
    sim_params.cell_cap_live_only = True
    sim_params.max_live_cells = int(max_live_cells)
    return sim_params


def run_sampling_local_pool(N_CONTEXT, spec, work_path, pool_path, chunk_total,
                             accounts, pool_script_name, poll_interval_seconds=30, n_replicates=1,
                             *, extraction_grid_seed, subsample_seed,
                             subject_start=None, subject_end=None, compute_scores=True,
                             test_subjects=None, test_n_contexts=None, max_live_cells=None,
                             preflight=True, poll_hook=None,
                             time_limit=None, time_limit_slow=None, slow_families=(),
                             signal_margin=None):
    """
    Backend local-pool: invece di un job SLURM per simulazione (run_sampling
    con RemotePhysibossInterface), divide subjects x contexts in
    `chunk_total` fette. Ogni fetta viene sottomessa come UN job SLURM
    (sampling_pool_job.sh) che internamente esegue le sue simulazioni con
    un pool di worker locali (local_pool_chunk_worker.py), su un nodo
    intero -- stesso principio di Morris/Sobol in tubulomodel. Resta
    invocabile da Snakemake esattamente come run_sampling: sottomette via
    ssh/scp, non lancia sbatch direttamente (Snakemake gira su una macchina
    diversa dall'HPC).

    Account (change two-hpc-accounts-offline): `accounts` e' la lista di
    pool_accounts.PoolAccount del blocco OFFLINE_HPC, default per primo. Ogni
    tentativo va sull'account con piu' posti liberi (tetto meno tentativi aperti)
    e resta li' finche' non e' raccolto; il tentativo dopo riparte dal client.
    Ogni sottomissione lascia chunk_logs/<tentativo>/submitted.json: un client
    riavviato riprende i tentativi ancora aperti invece di rifarli.

    Resumability: ad ogni giro, i job (subject, context) gia' presenti in
    result_dir vengono esclusi dal payload del chunk -- un chunk
    risottomesso (perche' incompleto per walltime) rifa' SOLO cio' che
    manca davvero, mai da capo. Esclusi anche quelli di un tentativo in volo.

    poll_hook: solo test, chiamata a ogni giro con (records_root, accounts).

    Limite SLURM per chunk (decisione dell'utente del 2026-12-03): time_limit_slow se il
    chunk contiene almeno un modello di slow_families, altrimenti time_limit; None lascia
    il #SBATCH --time dello script. Un chunk tagliato dal limite raccoglie cio' che ha
    finito e viene risottomesso solo per il resto (le simulazioni interrotte non contano
    come fallite).

    signal_margin (secondi, change offline-gastric-time-limit): preavviso del walltime
    passato a sbatch (--signal=B:TERM@<s>), perche' la raccolta finale di un chunk intero
    finisca prima del limite; None lascia quello dello script.
    """
    output_dir = work_path
    # results/ non si crea piu': i risultati vanno nello store accanto (change
    # offline-compact-chunk-storage). Il nome resta il riferimento per result_store().
    result_dir = os.path.join(work_path, "results")
    os.makedirs(output_dir, exist_ok=True)

    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    sim_params = offline_sim_params(max_live_cells)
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
    if test_subjects is not None or test_n_contexts is not None:
        # SOLO TEST (task 8.1): pochi subject e i primi contesti, con gli indici
        # globali di sempre (nomi dei job e conversione restano quelli veri).
        keep_s = set(test_subjects) if test_subjects is not None else None
        keep_c = test_n_contexts if test_n_contexts is not None else len(contexts)
        work_units = [u for u in work_units if (keep_s is None or u[0] in keep_s) and u[1] < keep_c]
        print(f"[local-pool] TEST: subject {sorted(keep_s) if keep_s else 'tutti'}, contesti 1-{keep_c}: "
              f"{len(work_units)} work unit")
    ranges = _chunk_ranges(len(work_units), chunk_total)
    chunks_root = os.path.join(work_path, "chunks")
    os.makedirs(chunks_root, exist_ok=True)
    # Record dei chunk sul client (run.json, failed_logs/, markers/*.err): da qui si
    # contano i fallimenti di ogni simulazione (change offline-dataset-failures-cell-cap, D2),
    # e i tentativi in volo (submitted.json, change two-hpc-accounts-offline, D3).
    records_root = os.path.join(work_path, "chunk_logs")

    # Prima di qualunque sottomissione: record aperti solo su account configurati,
    # poi lo stesso contenuto su ogni account (D5).
    pa.check_open_accounts(records_root, accounts)
    if preflight:
        pa.preflight_pool_accounts(accounts, pool_script_name)
    by_name = {a.name: a for a in accounts}

    # Il range entra nel nome: i chunk di invocazioni diverse finivano nella stessa
    # directory remota (sampling_chunk_0_a0 per tutte).
    plan_prefix = f"sampling_s{lo}_{hi}_chunk_"
    in_flight = {}   # tentativo -> record (account, job_id, job_names, chunk_id, ...)
    for rec in pa.open_submissions(records_root, lambda r: r.get("prefix", "").startswith(plan_prefix)):
        in_flight[rec["attempt"]] = rec
        print(f"[local-pool] ripreso {rec['attempt']} (account {rec['account']}, job {rec.get('job_id')}, "
              f"{len(rec['job_names'])} task) da un'esecuzione precedente")
    pending_chunks = set(range(len(ranges)))
    if not any(a.cap for a in accounts):
        raise RuntimeError("OFFLINE_HPC: every account has max_chunks 0, nothing can be submitted")

    def submit_pending():
        """Riempie i posti liberi con i chunk che hanno ancora simulazioni mancanti. Lo stato
        (abbandonate, chunk e job in volo, tentativi aperti per account) si ricalcola dai
        record a ogni chiamata. Si chiama a inizio giro e subito dopo ogni chunk raccolto,
        cosi' il posto liberato non resta vuoto durante gli scarichi successivi (change
        offline-refill-after-each-fetch)."""
        # Submit any pending chunk that still has missing job output.
        abandoned = lpb.abandoned_simulations(records_root)
        busy = {rec["chunk_id"] for rec in in_flight.values()}
        flying = {j for rec in in_flight.values() for j in rec["job_names"]}
        counts = pa.open_counts(records_root)
        for chunk_id in sorted(pending_chunks):
            if chunk_id in busy:
                continue          # un tentativo di questo chunk e' ancora in volo
            pending_jobs = [p for p in _pending_job_names(work_units[slice(*ranges[chunk_id])], result_dir)
                            if p[0] not in abandoned and p[0] not in flying]
            if not pending_jobs:
                pending_chunks.discard(chunk_id)
                continue
            account = pa.choose_account(accounts, counts)
            if account is None:
                break             # nessun posto libero: si riprova dopo la prossima raccolta
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            _prepare_chunk_payload(chunk_dir_local, pending_jobs, subjects, contexts, pool_path, sim_params)
            # Tentativo dal contatore su disco: mai lo stesso nome dopo un riavvio.
            prefix = f"{plan_prefix}{chunk_id}"
            chunk_remote_name = f"{prefix}_a{lpb.claim_chunk_attempt(records_root, prefix)}"
            print(f"[local-pool] submitting chunk {chunk_id} ({len(pending_jobs)} task) as {chunk_remote_name} "
                  f"on {account.name}")
            slow = bool(slow_families) and any(
                subjects[i].model.boolean_family in slow_families for (_, i, _, _) in pending_jobs)
            chunk_time_limit = time_limit_slow if slow else time_limit
            account.ship(chunk_dir_local, chunk_remote_name)
            slurm_job_id = account.submit(pool_script_name, chunk_remote_name, time_limit=chunk_time_limit,
                                          signal_margin=signal_margin)
            print(f"[local-pool] {chunk_remote_name}: limite {chunk_time_limit or 'dello script'}"
                  f"{' (modelli lenti)' if slow else ''}"
                  f"{f', preavviso {signal_margin} s' if signal_margin else ''}")
            in_flight[chunk_remote_name] = pa.write_submission(records_root, chunk_remote_name, {
                "stage": "offline", "prefix": prefix, "chunk_id": chunk_id, "account": account.name,
                "job_id": slurm_job_id, "job_names": [job_name for (job_name, _, _, _) in pending_jobs],
                "time_limit": chunk_time_limit, "signal_margin": signal_margin,
                "submitted_at": time.time()})
            counts[account.name] = counts.get(account.name, 0) + 1
            pending_chunks.discard(chunk_id)

    while pending_chunks or in_flight:
        submit_pending()

        if poll_hook is not None:
            poll_hook(records_root, accounts)
        if not in_flight:
            if not pending_chunks:
                break
            # Posti tutti presi da tentativi di altre invocazioni (altri range): si aspetta.
            time.sleep(poll_interval_seconds)
            continue

        time.sleep(poll_interval_seconds)
        for chunk_remote_name in sorted(in_flight):
            meta = in_flight[chunk_remote_name]
            account = by_name[meta["account"]]
            status = account.status(chunk_remote_name)

            reason = None
            if status in ("OK", "ERR"):
                reason = f"marker finished.{status.lower()}"
            elif (time.time() - meta["submitted_at"]) > SLURM_GRACE_SECONDS:
                # Nessun marker. Se SLURM non ha piu' il job in coda, e' morto
                # senza che il trap sia riuscito a girare (SIGKILL, nodo caduto,
                # OOM): va raccolto e risottomesso, non atteso all'infinito.
                # alive puo' tornare None (squeue irraggiungibile):
                # in quel caso non si conclude niente e si riprova al giro dopo.
                alive = account.alive(meta.get("job_id"))
                if alive is False:
                    reason = "sparito da squeue senza marker"
                elif alive is None and (time.time() - meta["submitted_at"]) > SLURM_STALE_SECONDS:
                    reason = "nessun marker e nessuna risposta da squeue"

            if reason is None:
                print(f"[local-pool] {chunk_remote_name} ({account.name}) ancora in esecuzione...")
                continue

            print(f"[local-pool] {chunk_remote_name} ({account.name}) da recuperare: {reason}")
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{meta['chunk_id']}")
            _fetch_and_merge_chunk(chunk_remote_name, account, chunk_dir_local, result_dir,
                                    expected_job_names=meta["job_names"],
                                    records_dir=os.path.join(records_root, chunk_remote_name))
            pa.close_submission(records_root, chunk_remote_name, reason)
            del in_flight[chunk_remote_name]
            # Se restano job mancanti in questa fetta, verra' risottomessa
            # al prossimo giro con un nuovo attempt id (anche su un altro account).
            if meta["chunk_id"] < len(ranges):
                pending_chunks.add(meta["chunk_id"])
            # Il posto appena liberato si riempie prima dello scarico successivo (D1).
            submit_pending()

    # Simulazioni abbandonate (D3): fallite in MAX_CHUNK_FAILURES chunk. Il resto e'
    # completo; si scrive l'elenco e ci si ferma senza score e senza marker di
    # completamento: gli score aggregano su tutte le simulazioni.
    pending_left = [p[0] for p in _pending_job_names(work_units, result_dir)]
    abandoned = lpb.abandoned_simulations(records_root)
    gave_up = [j for j in pending_left if j in abandoned]
    csv_path = os.path.join(work_path, "abandoned_simulations.csv")
    if gave_up:
        lpb.write_abandoned_csv(csv_path, [(f"{subjects[int(j.split('_')[1])].model.boolean_family}/"
                                             f"{subjects[int(j.split('_')[1])].model.boolean_model}", j,
                                            abandoned[j]["attempts"], abandoned[j]["reason"])
                                           for j in gave_up])
        print(f"ERRORE: {len(gave_up)} simulazioni abbandonate dopo {lpb.MAX_CHUNK_FAILURES} chunk falliti "
              f"(elenco in {csv_path}):")
        for j in gave_up[:50]:
            print(f"  {j}: {abandoned[j]['reason']}")
        return {"complete": False, "abandoned": gave_up}
    if os.path.exists(csv_path):
        os.remove(csv_path)      # elenco di una run precedente, ormai superato
    if pending_left:
        # Non dovrebbe succedere (il ciclo finisce solo senza pending): meglio dirlo.
        print(f"ERRORE: {len(pending_left)} simulazioni ancora senza risultato (es. {pending_left[:3]})")
        return {"complete": False, "abandoned": []}

    # Gli score aggregano su TUTTI i subject: un'invocazione che ne copre una
    # parte non ha i dati per calcolarli, e un riassunto costruito in silenzio
    # su meta' dei risultati e' peggio di un riassunto assente. Su un run
    # partizionato si calcolano dopo il merge, con --scores-only.
    if test_subjects is not None or test_n_contexts is not None:
        test_contexts = contexts[:test_n_contexts] if test_n_contexts is not None else contexts
        for i in sorted(test_subjects) if test_subjects is not None else range(lo, hi):
            _compute_evaluation_scores(subjects, test_contexts, output_dir, result_dir, n_replicates,
                                        subject_range=(i, i + 1))
        print("TEST: score calcolati solo sui subject e i contesti del test.")
        write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
        return {"complete": True, "abandoned": [], "full": True, "n_simulations": len(work_units)}
    if not compute_scores:
        print(f"Range di subject [{lo}, {hi}): score NON calcolati. "
              f"Uniti i risultati dei due siti, lanciare con --scores-only.")
        write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
        return {"complete": True, "abandoned": [], "full": False, "n_simulations": len(work_units)}
    if (lo, hi) != (0, len(subjects)):
        print(f"Computing evaluation scores per i subject [{lo}, {hi}) di questa invocazione. "
              f"Gli aggregati su TUTTI i subject vanno rifatti dopo il merge, con --scores-only.")
    else:
        print("Computing evaluation scores...")
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates,
                                subject_range=(lo, hi))
    write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
    return {"complete": True, "abandoned": [], "full": (lo, hi) == (0, len(subjects)),
            "n_simulations": len(work_units)}


def write_initial_positions_digest(pool_path, stage_seed, spec, out_path):
    """Digest per modello della popolazione iniziale assegnata.

    Due siti che girano codice, pool o condizioni diverse assegnano popolazioni
    diverse agli stessi modelli, e una volta uniti i risultati la differenza non
    e' piu' visibile: le simulazioni hanno lo stesso nome e sembrano
    confrontabili. Il confronto va fatto PRIMA del merge. Per ogni modello: la
    condizione assegnata, la sua ricetta e il numero di cellule che ne risulta.
    """
    conditions = load_initial_conditions(spec.initial_conditions_path)
    subjects = build_subjects(pool_path, stage_seed, conditions, spec.mutants_per_interface)
    entries = {}
    for subject in subjects:
        ip = subject.initial_positions
        entries[f"{subject.model.boolean_family}/{subject.model.boolean_model}"] = {
            "initial_condition": subject.initial_condition,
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


def check_merged_results(work_path, pool_path, spec, N_CONTEXT, n_replicates,
                          extraction_grid_seed, subsample_seed):
    """Ogni (subject, contesto, replica) presente esattamente una volta nella
    result_dir unita. Un buco fra due range e' un dato mancante; una
    sovrapposizione e' innocua ma va comunque riportata."""
    result_dir = os.path.join(work_path, "results")
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    attese = build_work_units(subjects, contexts, n_replicates)
    nomi_attesi = {_job_name(i, c, r) for (i, c, r) in attese}
    presenti = set(result_store(result_dir).where) | legacy_results(result_dir)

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


def compute_scores_only(N_CONTEXT, spec, work_path, pool_path,
                         extraction_grid_seed, subsample_seed, n_replicates=1,
                         subject_start=None, subject_end=None):
    """Calcola gli score su una result_dir gia' completa -- il passo finale di un
    run partizionato, dopo che i risultati dei due siti sono stati uniti."""
    output_dir = work_path
    result_dir = os.path.join(work_path, "results")
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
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
    write_cell_cap_report(subjects, build_work_units(subjects, contexts, n_replicates, (lo, hi)), result_dir,
                          os.path.join(work_path, "cell_cap_report.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run sensitivity analysis for PhysiBoSS simulations')
    
    parser.add_argument('N_Context', type=int, help='Number of contexts to sample')
    parser.add_argument('pool_path', type=str, help='Path to the pool of boolean models')
    parser.add_argument('work_path', type=str, help='Working directory path for output files')
    parser.add_argument('--initial-conditions', type=str, required=True,
                        help="initial_conditions.json (rule initial_conditions): le 5 condizioni "
                             "iniziali condivise; ogni subject usa quella assegnata.")
    parser.add_argument('--mutants-per-interface', type=int, required=True,
                        help="config MUTATION.N: il numero di modelli atteso e' interfacce x questo "
                             "valore, confrontato con i .bnd del pool.")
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
    parser.add_argument('--accounts', type=str, default=None,
                        help='Solo --backend local-pool (obbligatorio): JSON del blocco OFFLINE_HPC del config '
                             'piu\' remote_url dell\'account di default (change two-hpc-accounts-offline). '
                             'Ogni account usa <remote_base>/jobs, /results e /logs.')
    parser.add_argument('--time-limit', type=_slurm_time, default=None,
                        help='Solo --backend local-pool: limite SLURM ("HH:MM:SS") dei chunk senza modelli '
                             'lenti. Assente: quello dello script (#SBATCH --time).')
    parser.add_argument('--time-limit-slow', type=_slurm_time, default=None,
                        help='Solo --backend local-pool: limite SLURM ("HH:MM:SS") dei chunk con almeno un '
                             'modello di --slow-families.')
    parser.add_argument('--slow-families', type=str, default="",
                        help='Solo --backend local-pool: famiglie lente, separate da virgola '
                             '(es. prostate_cancer,macrophage).')
    parser.add_argument('--signal-margin', type=int, default=None,
                        help='Solo --backend local-pool: preavviso del walltime in secondi, passato a sbatch '
                             'come --signal=B:TERM@<s>. Assente: quello dello script.')
    parser.add_argument('--no-preflight', action='store_true',
                        help='SOLO TEST: salta il controllo all\'avvio degli account')
    parser.add_argument('--poll-interval', type=int, default=30,
                        help='Solo --backend local-pool: secondi fra un poll e l\'altro dei chunk in esecuzione (default: 30)')
    parser.add_argument('--test-subjects', type=str, default=None,
                        help='SOLO TEST (task 8.1): indici di subject separati da virgola. Spento di default.')
    parser.add_argument('--test-contexts', type=int, default=None,
                        help='SOLO TEST (task 8.1): simula solo i primi K contesti. Spento di default.')
    parser.add_argument('--sampling-seed', type=int, required=True,
                        help='Seed per la generazione di subjects/contexts (R3.4.a rebuttal, reviewer 3). '
                             'Usato anche per selezionare quali dei 2000 contesti di estrazione compongono '
                             'i 215 del sampling (numerazione unica, doe_covering_array.numbered_contexts) '
                             'e per l\'assegnazione delle condizioni iniziali (per interfaccia).')
    parser.add_argument('--extraction-grid-seed', type=int, required=True,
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
    parser.add_argument('--max-live-cells', type=int, required=True,
                        help="Tetto di cellule VIVE (OFFLINE_EXTRACTION_MAX_LIVE_CELLS, 20000): "
                             "change offline-dataset-failures-cell-cap")
    parser.add_argument('--done-file', type=str, default=None,
                        help="Marker di completamento (unico output Snakemake della regola sampling, "
                             "change offline-dataset-failures-cell-cap D7): scritto per ultimo, solo "
                             "con tutte le simulazioni del piano presenti, mai su un range parziale")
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

    spec = PoolSpec(initial_conditions_path=args.initial_conditions,
                    mutants_per_interface=args.mutants_per_interface)

    if args.initial_positions_digest:
        write_initial_positions_digest(args.pool_path, args.sampling_seed, spec, args.initial_positions_digest)
        sys.exit(0)

    if args.check_merged:
        sys.exit(1 if check_merged_results(args.work_path, args.pool_path, spec,
                                            args.N_Context, args.replicates,
                                            args.extraction_grid_seed, args.sampling_seed) else 0)

    if args.scores_only:
        compute_scores_only(args.N_Context, spec, args.work_path, args.pool_path,
                            extraction_grid_seed=args.extraction_grid_seed,
                            subsample_seed=args.sampling_seed, n_replicates=args.replicates,
                            subject_start=args.subject_start, subject_end=args.subject_end)
        if args.done_file and args.subject_start is None and args.subject_end is None:
            lpb.write_done_file(args.done_file, {"stage": "sampling", "via": "scores-only",
                                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        sys.exit(0)

    if args.backend == 'local-pool':
        if not args.accounts:
            parser.error("--accounts (the OFFLINE_HPC block of config.yaml, as JSON) is required "
                         "when --backend local-pool is set")
        try:
            accounts = pa.parse_accounts(args.accounts, "OFFLINE_HPC")
        except ValueError as e:
            parser.error(str(e))

        print("==================================================")
        print("Starting sampling (backend=local-pool) with parameters:")
        for arg, value in vars(args).items():
            print(f"  {arg}: {value}")
        print("==================================================")

        status = run_sampling_local_pool(
            args.N_Context, spec, args.work_path, args.pool_path, args.chunk_total,
            accounts=accounts, pool_script_name=args.pool_script_name, preflight=not args.no_preflight,
            poll_interval_seconds=args.poll_interval, n_replicates=args.replicates,
            extraction_grid_seed=args.extraction_grid_seed, subsample_seed=args.sampling_seed,
            subject_start=args.subject_start, subject_end=args.subject_end,
            test_subjects=(None if not args.test_subjects else [int(x) for x in args.test_subjects.split(",")]),
            test_n_contexts=args.test_contexts, max_live_cells=args.max_live_cells,
            time_limit=args.time_limit, time_limit_slow=args.time_limit_slow or args.time_limit,
            slow_families=tuple(f.strip() for f in args.slow_families.split(",") if f.strip()),
            signal_margin=args.signal_margin,
        )
        if not status["complete"]:
            sys.exit(1)      # abbandonate: elenco gia' scritto, nessun marker
        if args.done_file and status.get("full"):
            lpb.write_done_file(args.done_file, {"stage": "sampling", "n_simulations": status["n_simulations"],
                                                 "test": bool(args.test_subjects or args.test_contexts),
                                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")})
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

    run_sampling(args.N_Context, spec, args.work_path, args.pool_path, physiboss, max_jobs_stop, max_jobs_resume,
                 n_replicates=args.replicates, extraction_grid_seed=args.extraction_grid_seed, subsample_seed=args.sampling_seed,
                 max_live_cells=args.max_live_cells)
    # Backend storici (un job per simulazione / locale): niente conteggio dei fallimenti;
    # il marker si scrive come prima valeva l'uscita a 0 della regola.
    if args.done_file:
        lpb.write_done_file(args.done_file, {"stage": "sampling", "backend": args.backend,
                                             "time": time.strftime("%Y-%m-%d %H:%M:%S")})

