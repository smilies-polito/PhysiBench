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
# Change offline-dataset-simulations (design D2): one subject per model of the
# selected_pool, with ONE of the 5 shared initial conditions. The assignment is
# balanced within each interface (7 mutants per condition out of 35), with a
# shuffle seeded by (SAMPLING_SEED, interface): it does not depend on the other
# interfaces nor on the enumeration order. The geometry is no longer per
# model: it is in initial_conditions.json, and the subject carries only the number.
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
    """V12 -> 12: the mutants of an interface in V order, numeric."""
    return int(model[1:]) if model[:1] == "V" and model[1:].isdigit() else model


def pool_models(pool_path):
    """(family, model, interface) for each .bnd of the pool, families and models
    in name order (the same enumeration as before: the subject index is
    the position in this list). The interface comes from pool_index.json."""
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
    """Number of models = interfaces x mutants per interface (design D8): the
    count comes from the pool, not from the config, and is compared with the selection."""
    with open(os.path.join(pool_path, "interface_assignment.jsonl")) as f:
        n_interfaces = sum(1 for line in f if line.strip())
    expected = n_interfaces * int(mutants_per_interface)
    if n_models != expected:
        raise SystemExit(
            f"Selected pool {pool_path}: {n_models} models (.bnd files), expected {expected} = "
            f"{n_interfaces} interfaces x {mutants_per_interface} mutants. Fix the pool before sampling.")
    return expected


def assign_initial_conditions(models, sampling_seed, n_conditions=N_INITIAL_CONDITIONS):
    """{(family, model): condition 1..n}, balanced within each interface.

    Per interface: mutants in V order, the list [1]*m + [2]*m + ... + [n]*m
    shuffled with model_stream(sampling_seed, interface, "initial_condition");
    element j goes to the j-th mutant. A number of mutants not divisible by n
    is an error: the conditions could not be balanced."""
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
    """One subject per model of the pool, with its condition and its InitialPosition
    taken from initial_conditions.json (never extracted here)."""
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
    """The rows of subjects.csv as dicts. A file without the new header (the
    old format, with the geometry per model) is an error."""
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

    number: int = 0   # context number in the single numbering (index c -> c + 1)

    @staticmethod
    def get_covering_vector(N, extraction_grid_seed, subsample_seed, extraction_grid_size=2000):
        """Contexts 1..N of the single numbering (doe_covering_array.numbered_contexts,
        change offline-dataset-simulations, design D3): the offline index c is
        context number c + 1, the same for conversion and extraction. Fractions, like
        the 48 online protocols (absolute=False): stimulation_minutes computes the minutes."""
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
    Local execution (no HPC/SSH), IN PARALLEL on a pool of workers
    (single node, tubulomodel/local-pool style but native -- no
    container required) -- DEFAULT behaviour, not an option.
    Before, each run_job() blocked until the single simulation finished
    (one at a time); now run_job() submits to an internal ThreadPoolExecutor
    and returns immediately -- the rest of the logic in run_sampling()
    (throttling, resume via get_job_list(), final wait) was NOT
    touched: it works unchanged because get_job_list() still
    reflects only the jobs REALLY completed (the folder
    results_path/job_name appears only at the end of the simulation, via atomic
    rename -- never halfway).
    """
    def __init__(self, pool_path, results_path, workers=None):
        self.pool_path = pool_path
        self.results_path = results_path
        self.workers = lpb.compute_workers(omp_threads=1, workers_arg=workers)
        self.project_bin = os.path.abspath(os.path.join(LocalPhysiboss.PHYSICELL_PATH, LocalPhysiboss.BIN_NAME))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.workers)
        self._futures = []
        print(f"[LocalPhysibossInterface] local parallel execution, {self.workers} workers "
              f"(compute_workers, 1 OpenMP thread/simulation)")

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
            # The job counts as "completed" (for get_job_list()/the count
            # in run_sampling) only after the final folder appears --
            # success or failure, always: run_sampling expects a
            # completion for each submitted job, otherwise the final
            # wait loop (while num_sent != num_received) hangs.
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
    """What is needed, besides the pool, to build the subjects (before it was only the
    N_SUBJECT of the config): the initial conditions file and the mutants per
    interface (config MUTATION.N), used to check the number of models."""
    initial_conditions_path: str
    mutants_per_interface: int


def _contexts_rows(contexts):
    return [(c.number, c.protocol.treatment_period, c.protocol.treatment_duration, c.protocol.xmin,
             c.protocol.xmax, c.protocol.ymin, c.protocol.ymax) for c in contexts]


def _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT, extraction_grid_seed, subsample_seed):
    """
    Subjects and contexts of the sampling, shared by all backends.

    They are always rebuilt from the pool, the released conditions and the seeds
    (cheap and deterministic). If subjects.csv/contexts.pickle already exist
    (resume) they must match the reconstruction: a recorded plan that differs
    from the current pool stops the run instead of being silently regenerated,
    because it would change the assignment of the conditions halfway through the campaign.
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

    n_replicates (R3.5.a rebuttal, reviewer 3): stochastic replicates per
    (subject, context) -- same setup, different random_seed (0..n_replicates-1)
    -- to estimate the variability due to the simulator.

    extraction_grid_seed/subsample_seed: see Context.get_covering_vector --
    the contexts are a subsample of the same 2000-point grid used
    by the extraction (same seed -> same starting array).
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

    # Load or generate subjects and contexts (same function as the local-pool backend)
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
    # The scores read from the store (change offline-compact-chunk-storage): the results
    # retrieved into results/ enter it here, only once.
    store = result_store(result_dir)
    name = ostore.free_name(store.store_dir, "remote_backend")
    if ostore.store_from_dir(result_dir, store.store_dir, name, skip=store.where):
        store.add_published(name)
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates)


def _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates=1,
                                subject_range=None):
    """
    Extracted from run_sampling (it was inline there) so that it is also shared by
    run_sampling_local_pool: both backends, once result_dir
    contains all the simulation outputs (regardless of how
    they got there), compute the scores in the same way.

    n_replicates (R3.5.a rebuttal, reviewer 3): {i}_evaluation_step_{step}.csv
    keeps ONE row per context (mean over the n_replicates replicates), so as not to
    break existing consumers (e.g. resource_characterization.py, which
    interprets each row as "one observed context" to compute
    mean/std/cv across contexts). The raw per-replicate values -- needed to
    estimate the variability due to the simulator, distinct from the variability
    across contexts -- go into a SEPARATE file,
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

    # Loop over SUBJECTS and not over steps: each simulation is loaded only
    # once and evaluated on all steps, instead of being reopened 11
    # times. On the 1,368,690 jobs of the full sampling the difference is between
    # ~1.4 and ~15 million gzip decompressions. The files produced, and the resume
    # criterion that skips them if already complete, stay identical to before.
    # The CSVs are per subject, so computing a subset produces
    # exactly the same files that a full run would produce for those
    # subjects: the indices stay global. It is used to evaluate one's own half
    # in a partitioned run, and to be able to test on just two models.
    #
    # ONLY the final frame is evaluated, which is the only one anyone reads: both the
    # offline filtering (sensitivity_analysis.ipynb) and the selection of the 60
    # use it. Before, 11 were computed -- the first ten frames plus
    # the last -- and ten ended up on disk without being opened by anyone,
    # 42,000 extra files over the whole sampling.
    #
    # The file takes the PhysiCell frame index (output00000036 -> 36),
    # not a separate counter: with max_time 2160 and save_interval 60 there are 37
    # frames, so 36. If the settings changed, the name would change, and
    # the consumers take the highest index present anyway.
    lo, hi = (0, len(subjects)) if subject_range is None else subject_range
    # Index of the last frame from the settings (max_time / save interval,
    # 2160 / 60 = 36), not from the first simulation read: that one might have stopped
    # at the cap and have a different number of frames (D5b).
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

    # Change offline-compact-chunk-storage (D6): the simulations are read from the store
    # in a single pass, instead of opening one file per simulation.
    todo = [i for i in range(lo, hi) if not _complete(i)]
    wanted = {_job_name(i, c, r) for i in todo for c in range(len(contexts)) for r in range(n_replicates)}
    require_migrated(result_dir, wanted)
    store = result_store(result_dir)
    computed = {}
    for job, record in store.iter_records(wanted):
        if stopped_at_cell_cap(result_dir, job) or not record["frames"]:
            # Stopped at the cap: its last frame is not the end of the simulated
            # time. Missing value, counted in cell_cap_report.csv (D5b).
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
                          f"replicate {replicate_idx}: no cell_data.")
                    scores[context_index][replicate_idx] = [np.nan] * n_fn
                    continue
                n_present += 1
                scores[context_index][replicate_idx] = computed[job_dir_name]

        if n_present == 0:
            print(f"Subject {i}: no simulation available, skipping.")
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
    Copy into staging_dir ONLY the .bnd/.cfg files of the models actually
    used by these subjects (deduplicated), preserving the layout
    {family}/{model}.bnd|.cfg expected by physiboss.prepare_isolated_job.
    Avoids shipping the whole pool with every chunk.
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


# ssh/scp are compiled against the SYSTEM OpenSSL. Inside the container
# LD_LIBRARY_PATH points to the conda libraries (needed for libstdc++ for
# numpy/scipy), and those binaries end up loading a libcrypto of a different minor
# version: OpenSSH notices, prints "OpenSSL version mismatch"
# and calls fatal(). The driver only saw failed scp/ssh and retried in vain
# every 60 s, without submitting anything.
#
# "env -u LD_LIBRARY_PATH" is therefore prepended to every invocation: the
# parent process keeps its libraries already loaded, the ssh/scp children start clean.
SSH_ENV_PREFIX = ["env", "-u", "LD_LIBRARY_PATH"]
SSH_ENV_PREFIX_STR = "env -u LD_LIBRARY_PATH"


# ==================== ACCESS TO THE RESULTS OF A SIMULATION ====================
# The filtering reads the json.gz produced by postprocess on the node, not the raw
# MultiCellDS: same content for the nine functions (verified, the
# difference is exactly 0), but 2 KB against ~6 MB. On 1,368,690 simulations
# that is ~4 GB instead of 9.3 TB to bring back from the HPC.
#
# The .mat files stay on the HPC: they are needed only if one day one wanted to release more
# than the four fields the dataset exposes (x, y, z, phase out of 87 available).
#
# Change offline-compact-chunk-storage: the results are no longer in
# results/<job>/post_json/ (one folder and four files per simulation, ~50,000
# files per chunk on the NFS disk) but in store/, one compact file and one index per
# chunk attempt (offline_store.py). result_dir remains the name with which the
# functions pass around the place of the results: the store is the store/ folder
# next to results/. A simulation is done when it is in an index (D5).

_STORES = {}


def result_store(result_dir):
    """The results store (work_path/store), loaded once per process."""
    key = os.path.abspath(result_dir)
    if key not in _STORES:
        _STORES[key] = ostore.OfflineStore(os.path.join(os.path.dirname(key), "store"))
    return _STORES[key]


_LEGACY = {}


def legacy_results(result_dir):
    """Simulations still in the old format, one folder per simulation in results/,
    until the migration is finished (D5, user decision of 2026-12-04). The
    old client moved only jobs with finished.ok there, with an atomic rename: a
    folder there is a finished simulation. Read once per process with a single
    os.scandir; after the change nothing enters it any more."""
    key = os.path.abspath(result_dir)
    if key not in _LEGACY:
        names = frozenset()
        if os.path.isdir(key):
            t0 = time.time()
            with os.scandir(key) as it:
                names = frozenset(e.name for e in it)
            print(f"[store] results/ (old format, to be migrated): {len(names):,} simulations "
                  f"counted as done ({time.time() - t0:.0f} s)", flush=True)
        _LEGACY[key] = names
    return _LEGACY[key]


def simulation_is_present(result_dir, job_name):
    """A simulation counts as done when it is in the index of a saved attempt
    (D5), or, until the migration is finished, when it still has its folder in
    results/. The same criterion decides what to resubmit, so it changes in one place only."""
    return result_store(result_dir).has(job_name) or job_name in legacy_results(result_dir)


def require_migrated(result_dir, job_names):
    """Scores and cell_cap_report read only the store: if a finished simulation is still
    only in results/ they stop, instead of writing missing values (D5). It rereads the
    indexes, because the migration publishes them while the client is running."""
    key = os.path.abspath(result_dir)
    _STORES[key] = store = ostore.OfflineStore(os.path.join(os.path.dirname(key), "store"))
    legacy = legacy_results(result_dir)
    left = sorted(j for j in job_names if j in legacy and not store.has(j))
    if left:
        raise SystemExit(f"{len(left):,} simulations are still only in results/ (e.g. {left[0]}): "
                         f"finish the migration (migrate_results_to_store.py) before score and cell_cap_report.")


def stopped_at_cell_cap(result_dir, job_name):
    """True if the simulation stopped at the cell cap: stop field of its
    run_info, copied into the index (change offline-dataset-failures-cell-cap D4)."""
    return result_store(result_dir).stop(job_name) == "cell_cap"


def write_cell_cap_report(subjects, work_units, result_dir, path):
    """cell_cap_report.csv (D6): per model, completed simulations and how many stopped
    at the cell cap. Rebuilt from the indexes at the end of every run, so it is correct
    also after a resume. The filter reads it: a model that always hits the cap."""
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
    print(f"cell_cap_report: {n_capped} simulations stopped at the cap out of {sum(v[0] for v in counts.values())}, "
          f"{sum(1 for v in counts.values() if v[1])} models ({path})")


def last_frame_from_store(record):
    """(x, y, phase) of the last frame of a store row, positions at 0.01 um."""
    cell_data = ostore.decode_cell_data({"frames": record["frames"][-1:]})
    fr = next(iter(cell_data.values()))
    return fr["x_position"], fr["y_position"], fr["current_phase"]


def _job_name(i, context_index, replicate_idx):
    return f"subject_{i}_context_{context_index}_rep_{replicate_idx}"


def build_work_units(subjects, contexts, n_replicates, subject_range=None):
    """(subject, context, replicate) to run, with indices ALWAYS global.

    subject_range restricts WHICH units this invocation runs, not how
    they are numbered: subjects and contexts stay the whole enumeration, the same
    on every site. So subject_1500_context_3_rep_1 means the same thing
    everywhere, the results of two complementary ranges are merged by union
    without renumbering anything, and no job name can collide.

    Splitting the pool folder instead would make both sides restart from
    zero: same indices, different models.
    """
    lo, hi = (0, len(subjects)) if subject_range is None else subject_range
    return [
        (i, context_index, replicate_idx)
        for i in range(lo, hi)
        for context_index in range(len(contexts))
        for replicate_idx in range(n_replicates)
    ]


def resolve_subject_range(n_subjects, subject_start=None, subject_end=None):
    """Half-open range [start, end) over the subjects, validated against the whole set."""
    lo = 0 if subject_start is None else int(subject_start)
    hi = n_subjects if subject_end is None else int(subject_end)
    if not (0 <= lo < hi <= n_subjects):
        raise SystemExit(
            f"Invalid subject range: [{lo}, {hi}) out of {n_subjects} subjects. "
            f"Expected 0 <= start < end <= {n_subjects}.")
    return lo, hi


def _pending_job_names(work_units, result_dir):
    """Among the work units assigned to this invocation, those still without output."""
    pending = []
    for (i, context_index, replicate_idx) in work_units:
        job_name = _job_name(i, context_index, replicate_idx)
        if not simulation_is_present(result_dir, job_name):
            pending.append((job_name, i, context_index, replicate_idx))
    return pending


def _slurm_time(value):
    """SLURM limit "HH:MM:SS" (argparse type), at most 24:00:00."""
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
        # protocol=4 and not the default: the payload is written by the driver's
        # python and read back by the node's SYSTEM python3, which may be older.
        # Protocol 4 is readable by any Python 3.4+.
        pickle.dump(tasks, f, protocol=4)


# A chunk killed hard (SIGKILL, node crash, OOM) writes no
# marker: the trap of sampling_pool_job.sh does not run. Without this check the
# poll would stay on "still running" forever. squeue is the truth:
# if the job is no longer in the queue and no marker has appeared, it is dead.
SLURM_GRACE_SECONDS = 180    # squeue may not see it right after sbatch
SLURM_STALE_SECONDS = 90000  # squeue silent for this long: recover anyway


def _parse_slurm_job_id(sbatch_output):
    m = re.search(r"Submitted batch job (\d+)", sbatch_output)
    return m.group(1) if m else None


def _slurm_job_alive(job_id, remote_url):
    """True if queued/running, False if gone, None if squeue does not answer.

    None is not False: an ssh that timed out is not a dead job, and
    resubmitting a chunk that is still alive would double the work.

    The list of one's own jobs is requested (squeue -u "$USER") and not the single id:
    `squeue -j <id>` exits with code 1 both for a finished job and for a
    momentary Slurm error, and the two cases cannot be told apart (measured on Legion on
    2026-11-10). False only if squeue exits with 0 and the id is not in the list;
    any error (code != 0, timeout, exception) gives None.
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
    Retrieve (best-effort: even if the chunk ended in error/walltime,
    everything already completed still has a per-task
    finished.ok) the jobs already completed and save them in the store, one compact file and
    one index per attempt (change offline-compact-chunk-storage, D7).
    It never loses work already done, even if the chunk as a whole did not
    finish in time. account: the pool_accounts.PoolAccount on which the attempt
    was submitted (change two-hpc-accounts-offline): everything goes through it.
    """
    store = result_store(result_dir)
    local_jobs = os.path.join(chunk_dir_local, "fetched_jobs")
    local_tar = os.path.join(chunk_dir_local, "post_json.tar")
    os.makedirs(local_jobs, exist_ok=True)
    # Two sources, not one. results/<chunk>/jobs is where harvest() moves the jobs
    # when the script manages to run (normal end, error, SIGTERM from
    # walltime). jobs/<chunk>/jobs is where they stay if the job was killed
    # hard and no trap ran: the completed tasks still have their
    # finished.ok, and without this second scp they would be lost and redone.
    # The archive first: harvest() packs only the post_json, that is ~2 KB per
    # simulation instead of the ~6 MB of the MultiCellDS. One file instead of
    # ~25,000, which matters more than the bytes: with per-file scp the fetch cost
    # 18 times the computation.
    # A few attempts before giving up (download_chunk_tar): harvest() writes the
    # tar BEFORE the marker, but on a network filesystem the marker can become
    # visible first. Helper shared with the extraction (design D7).
    # The archive is no longer unpacked: it is read in streaming and becomes a store
    # (change offline-compact-chunk-storage). Unpacking it created ~50,000 files per
    # chunk on the NFS disk, and with the disk under contention a chunk stayed stuck for over an hour.
    tar_ok = lpb.download_chunk_tar(lambda remote, local: account.scp_from(remote, local),
                                    f"{account.results}/{chunk_remote_name}/post_json.tar",
                                    local_tar, local_jobs, extract=False)
    store_name = ostore.free_name(store.store_dir, chunk_remote_name)
    # Never a job that is still in results/: only the migration saves those, so the two
    # never write the same simulation into two indexes (D5, D8).
    skip = set(store.where) | legacy_results(result_dir)
    if tar_ok:
        published = ostore.store_from_tar(local_tar, store.store_dir, store_name, local_jobs,
                                          skip=skip)
        os.remove(local_tar)
    else:
        # No archive: the chunk was killed without harvest() running.
        # Fall back on the per-file transfer, slow but able to recover from
        # both locations what had been completed.
        print(f"[local-pool] {chunk_remote_name}: no post_json.tar, falling back to per-file scp")
        for remote_jobs in (f"{account.results}/{chunk_remote_name}/jobs",
                            f"{account.jobs}/{chunk_remote_name}/jobs"):
            account.scp_from(f"{remote_jobs}/*", local_jobs, recursive=True)
        # Also the .err markers and the logs of the failed ones (D1): without them, a simulation
        # failed in a killed chunk would look merely "not started".
        os.makedirs(os.path.join(local_jobs, "markers"), exist_ok=True)
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/markers/*.err",
                         os.path.join(local_jobs, "markers") + "/")
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/failed_logs", local_jobs + "/", recursive=True)
        published = ostore.store_from_dir(local_jobs, store.store_dir, store_name, skip=skip)
    if published:
        store.add_published(store_name)
    merged = len(published)
    print(f"[local-pool] chunk {chunk_remote_name} ({account.name}): {merged} jobs saved" +
          (f" in {os.path.join(store.store_dir, store_name + ostore.STORE_SUFFIX)}" if merged else ""))
    lpb.keep_chunk_records(local_jobs, records_dir or os.path.join(os.path.dirname(result_dir), "chunk_logs",
                                                               chunk_remote_name))

    # The raw data never leaves the node (design D7): on the HPC only the
    # chunk folders remain, with payload and tar. They are deleted when the HPC has no more
    # cell_data that is missing locally (change pre-offline-fixes, D3-D5).
    expected = list(expected_job_names or [])
    missing = [j for j in expected if not simulation_is_present(result_dir, j)]
    removable, why = lpb.remote_dirs_removable(tar_ok, missing, lambda: account.list_cell_jobs(chunk_remote_name))
    if not removable:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: remote output NOT deleted.")
        return merged
    if missing:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: remote output deleted.")
    account.remove(chunk_remote_name)
    return merged


def offline_sim_params(max_live_cells):
    """SimulationParameters of the offline: cap on live cells only, at the value of the
    config (change offline-dataset-failures-cell-cap). The extraction uses the same ones
    (data_extraction_hpc.extraction_sim_params): the reuse test requires it."""
    sim_params = SimulationParameters.get_defaults()
    if max_live_cells is None:
        raise SystemExit("max_live_cells missing: --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)")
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
    local-pool backend: instead of one SLURM job per simulation (run_sampling
    with RemotePhysibossInterface), it splits subjects x contexts into
    `chunk_total` slices. Each slice is submitted as ONE SLURM job
    (sampling_pool_job.sh) that internally runs its simulations with
    a pool of local workers (local_pool_chunk_worker.py), on a whole
    node -- same principle as Morris/Sobol in tubulomodel. It can still be
    invoked from Snakemake exactly like run_sampling: it submits via
    ssh/scp, it does not launch sbatch directly (Snakemake runs on a machine
    different from the HPC).

    Accounts (change two-hpc-accounts-offline): `accounts` is the list of
    pool_accounts.PoolAccount of the OFFLINE_HPC block, default first. Each
    attempt goes to the account with the most free slots (cap minus open attempts)
    and stays there until it is collected; the next attempt restarts from the client.
    Each submission leaves chunk_logs/<attempt>/submitted.json: a restarted
    client resumes the attempts still open instead of redoing them.

    Resumability: at every round, the jobs (subject, context) already present in
    result_dir are excluded from the chunk payload -- a resubmitted
    chunk (because incomplete due to walltime) redoes ONLY what
    is really missing, never from scratch. Those of an in-flight attempt are also excluded.

    poll_hook: test only, called at every round with (records_root, accounts).

    SLURM limit per chunk (user decision of 2026-12-03): time_limit_slow if the
    chunk contains at least one model of slow_families, otherwise time_limit; None leaves
    the #SBATCH --time of the script. A chunk cut by the limit collects what it has
    finished and is resubmitted only for the rest (interrupted simulations do not count
    as failed).

    signal_margin (seconds, change offline-gastric-time-limit): walltime warning
    passed to sbatch (--signal=B:TERM@<s>), so that the final collection of a whole chunk
    ends before the limit; None leaves that of the script.
    """
    output_dir = work_path
    # results/ is no longer created: the results go into the store next to it (change
    # offline-compact-chunk-storage). The name remains the reference for result_store().
    result_dir = os.path.join(work_path, "results")
    os.makedirs(output_dir, exist_ok=True)

    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    sim_params = offline_sim_params(max_live_cells)
    # Forced to 1: local_pool_backend.compute_workers() sizes the number
    # of workers assuming 1 OpenMP thread per simulation (see
    # local_pool_backend.py), so as not to oversubscribe the node cores.
    sim_params.num_threads = 1

    # The work units of THIS invocation: global indices, but only the subjects of the
    # range assigned to this site. The chunks are slices of these, not of the
    # whole grid, so the other site runs none of them in common.
    lo, hi = resolve_subject_range(len(subjects), subject_start, subject_end)
    work_units = build_work_units(subjects, contexts, n_replicates, (lo, hi))
    if (lo, hi) != (0, len(subjects)):
        print(f"[local-pool] subject range [{lo}, {hi}) out of {len(subjects)}: "
              f"{len(work_units)} work units of this invocation")
    if test_subjects is not None or test_n_contexts is not None:
        # TEST ONLY (task 8.1): few subjects and the first contexts, with the usual
        # global indices (job names and conversion stay the real ones).
        keep_s = set(test_subjects) if test_subjects is not None else None
        keep_c = test_n_contexts if test_n_contexts is not None else len(contexts)
        work_units = [u for u in work_units if (keep_s is None or u[0] in keep_s) and u[1] < keep_c]
        print(f"[local-pool] TEST: subjects {sorted(keep_s) if keep_s else 'all'}, contexts 1-{keep_c}: "
              f"{len(work_units)} work units")
    ranges = _chunk_ranges(len(work_units), chunk_total)
    chunks_root = os.path.join(work_path, "chunks")
    os.makedirs(chunks_root, exist_ok=True)
    # Chunk records on the client (run.json, failed_logs/, markers/*.err): from here the
    # failures of each simulation are counted (change offline-dataset-failures-cell-cap, D2),
    # and so are the in-flight attempts (submitted.json, change two-hpc-accounts-offline, D3).
    records_root = os.path.join(work_path, "chunk_logs")

    # Before any submission: records open only on configured accounts,
    # then the same content on every account (D5).
    pa.check_open_accounts(records_root, accounts)
    if preflight:
        pa.preflight_pool_accounts(accounts, pool_script_name)
    by_name = {a.name: a for a in accounts}

    # The range goes into the name: the chunks of different invocations ended up in the same
    # remote directory (sampling_chunk_0_a0 for all of them).
    plan_prefix = f"sampling_s{lo}_{hi}_chunk_"
    in_flight = {}   # attempt -> record (account, job_id, job_names, chunk_id, ...)
    for rec in pa.open_submissions(records_root, lambda r: r.get("prefix", "").startswith(plan_prefix)):
        in_flight[rec["attempt"]] = rec
        print(f"[local-pool] resumed {rec['attempt']} (account {rec['account']}, job {rec.get('job_id')}, "
              f"{len(rec['job_names'])} tasks) from a previous run")
    pending_chunks = set(range(len(ranges)))
    if not any(a.cap for a in accounts):
        raise RuntimeError("OFFLINE_HPC: every account has max_chunks 0, nothing can be submitted")

    def submit_pending():
        """Fill the free slots with the chunks that still have missing simulations. The state
        (abandoned, in-flight chunks and jobs, open attempts per account) is recomputed from the
        records at every call. It is called at the start of a round and right after each chunk
        collected, so the freed slot does not stay empty during the following downloads (change
        offline-refill-after-each-fetch)."""
        # Submit any pending chunk that still has missing job output.
        abandoned = lpb.abandoned_simulations(records_root)
        busy = {rec["chunk_id"] for rec in in_flight.values()}
        flying = {j for rec in in_flight.values() for j in rec["job_names"]}
        counts = pa.open_counts(records_root)
        for chunk_id in sorted(pending_chunks):
            if chunk_id in busy:
                continue          # an attempt of this chunk is still in flight
            pending_jobs = [p for p in _pending_job_names(work_units[slice(*ranges[chunk_id])], result_dir)
                            if p[0] not in abandoned and p[0] not in flying]
            if not pending_jobs:
                pending_chunks.discard(chunk_id)
                continue
            account = pa.choose_account(accounts, counts)
            if account is None:
                break             # no free slot: retry after the next collection
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            _prepare_chunk_payload(chunk_dir_local, pending_jobs, subjects, contexts, pool_path, sim_params)
            # Attempt from the on-disk counter: never the same name after a restart.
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
            print(f"[local-pool] {chunk_remote_name}: limit {chunk_time_limit or 'of the script'}"
                  f"{' (slow models)' if slow else ''}"
                  f"{f', warning {signal_margin} s' if signal_margin else ''}")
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
            # All slots taken by attempts of other invocations (other ranges): wait.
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
                # No marker. If SLURM no longer has the job in the queue, it died
                # without the trap managing to run (SIGKILL, node down,
                # OOM): it must be collected and resubmitted, not waited for forever.
                # alive can return None (squeue unreachable):
                # in that case nothing is concluded and it is retried at the next round.
                alive = account.alive(meta.get("job_id"))
                if alive is False:
                    reason = "sparito da squeue senza marker"
                elif alive is None and (time.time() - meta["submitted_at"]) > SLURM_STALE_SECONDS:
                    reason = "nessun marker e nessuna risposta da squeue"

            if reason is None:
                print(f"[local-pool] {chunk_remote_name} ({account.name}) still running...")
                continue

            print(f"[local-pool] {chunk_remote_name} ({account.name}) to be collected: {reason}")
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{meta['chunk_id']}")
            _fetch_and_merge_chunk(chunk_remote_name, account, chunk_dir_local, result_dir,
                                    expected_job_names=meta["job_names"],
                                    records_dir=os.path.join(records_root, chunk_remote_name))
            pa.close_submission(records_root, chunk_remote_name, reason)
            del in_flight[chunk_remote_name]
            # If jobs are still missing in this slice, it will be resubmitted
            # at the next round with a new attempt id (also on another account).
            if meta["chunk_id"] < len(ranges):
                pending_chunks.add(meta["chunk_id"])
            # The slot just freed is filled before the next download (D1).
            submit_pending()

    # Abandoned simulations (D3): failed in MAX_CHUNK_FAILURES chunks. The rest is
    # complete; the list is written and it stops without scores and without a completion
    # marker: the scores aggregate over all the simulations.
    pending_left = [p[0] for p in _pending_job_names(work_units, result_dir)]
    abandoned = lpb.abandoned_simulations(records_root)
    gave_up = [j for j in pending_left if j in abandoned]
    csv_path = os.path.join(work_path, "abandoned_simulations.csv")
    if gave_up:
        lpb.write_abandoned_csv(csv_path, [(f"{subjects[int(j.split('_')[1])].model.boolean_family}/"
                                             f"{subjects[int(j.split('_')[1])].model.boolean_model}", j,
                                            abandoned[j]["attempts"], abandoned[j]["reason"])
                                           for j in gave_up])
        print(f"ERROR: {len(gave_up)} simulations abandoned after {lpb.MAX_CHUNK_FAILURES} failed chunks "
              f"(list in {csv_path}):")
        for j in gave_up[:50]:
            print(f"  {j}: {abandoned[j]['reason']}")
        return {"complete": False, "abandoned": gave_up}
    if os.path.exists(csv_path):
        os.remove(csv_path)      # list from a previous run, now outdated
    if pending_left:
        # Should not happen (the loop ends only with nothing pending): better to say so.
        print(f"ERROR: {len(pending_left)} simulations still without result (e.g. {pending_left[:3]})")
        return {"complete": False, "abandoned": []}

    # The scores aggregate over ALL the subjects: an invocation that covers only
    # part of them does not have the data to compute them, and a summary silently built
    # on half of the results is worse than a missing summary. On a
    # partitioned run they are computed after the merge, with --scores-only.
    if test_subjects is not None or test_n_contexts is not None:
        test_contexts = contexts[:test_n_contexts] if test_n_contexts is not None else contexts
        for i in sorted(test_subjects) if test_subjects is not None else range(lo, hi):
            _compute_evaluation_scores(subjects, test_contexts, output_dir, result_dir, n_replicates,
                                        subject_range=(i, i + 1))
        print("TEST: scores computed only on the test subjects and contexts.")
        write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
        return {"complete": True, "abandoned": [], "full": True, "n_simulations": len(work_units)}
    if not compute_scores:
        print(f"Subject range [{lo}, {hi}): scores NOT computed. "
              f"Once the results of the two sites are merged, run with --scores-only.")
        write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
        return {"complete": True, "abandoned": [], "full": False, "n_simulations": len(work_units)}
    if (lo, hi) != (0, len(subjects)):
        print(f"Computing evaluation scores for subjects [{lo}, {hi}) of this invocation. "
              f"The aggregates over ALL the subjects must be redone after the merge, with --scores-only.")
    else:
        print("Computing evaluation scores...")
    _compute_evaluation_scores(subjects, contexts, output_dir, result_dir, n_replicates,
                                subject_range=(lo, hi))
    write_cell_cap_report(subjects, work_units, result_dir, os.path.join(work_path, "cell_cap_report.csv"))
    return {"complete": True, "abandoned": [], "full": (lo, hi) == (0, len(subjects)),
            "n_simulations": len(work_units)}


def write_initial_positions_digest(pool_path, stage_seed, spec, out_path):
    """Per-model digest of the assigned initial population.

    Two sites that run different code, pool or conditions assign different
    populations to the same models, and once the results are merged the difference is
    no longer visible: the simulations have the same name and look
    comparable. The comparison must be done BEFORE the merge. For each model: the
    assigned condition, its recipe and the resulting number of cells.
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
    print(f"Initial positions digest: {len(entries)} models, sha256={payload['digest']}")
    print(f"Written to {out_path}. Compare it between the sites BEFORE merging the results.")
    return payload


def compare_initial_positions_digests(path_a, path_b):
    """Compare two digests and report the models that diverge. 0 = identical."""
    a, b = json.load(open(path_a)), json.load(open(path_b))
    if a.get("digest") == b.get("digest"):
        print(f"Identical digests ({a.get('digest')}): {a.get('n_models')} models.")
        return 0
    ma, mb = a.get("models", {}), b.get("models", {})
    solo_a, solo_b = sorted(set(ma) - set(mb)), sorted(set(mb) - set(ma))
    diversi = sorted(k for k in set(ma) & set(mb) if ma[k] != mb[k])
    print(f"DIFFERENT DIGESTS: {len(diversi)} models with different position, "
          f"{len(solo_a)} only in A, {len(solo_b)} only in B")
    for k in diversi[:10]:
        print(f"  {k}: A={ma[k]} B={mb[k]}")
    for k in (solo_a[:5] + solo_b[:5]):
        print(f"  present on one side only: {k}")
    return len(diversi) + len(solo_a) + len(solo_b)


def check_merged_results(work_path, pool_path, spec, N_CONTEXT, n_replicates,
                          extraction_grid_seed, subsample_seed):
    """Every (subject, context, replicate) present exactly once in the merged
    result_dir. A gap between two ranges is missing data; an
    overlap is harmless but must still be reported."""
    result_dir = os.path.join(work_path, "results")
    subjects, contexts = _load_or_generate_subjects_contexts(work_path, pool_path, spec, N_CONTEXT,
                                                               extraction_grid_seed, subsample_seed)
    attese = build_work_units(subjects, contexts, n_replicates)
    nomi_attesi = {_job_name(i, c, r) for (i, c, r) in attese}
    presenti = set(result_store(result_dir).where) | legacy_results(result_dir)

    mancanti, inattesi = sorted(nomi_attesi - presenti), sorted(presenti - nomi_attesi)
    print(f"expected {len(nomi_attesi):,} simulations ({len(subjects)} subjects x "
          f"{len(contexts)} contexts x {n_replicates} replicates), present {len(presenti):,}")
    if mancanti:
        subj_mancanti = sorted({int(n.split("_")[1]) for n in mancanti})
        print(f"MISSING: {len(mancanti):,}, over {len(subj_mancanti)} subjects "
              f"(e.g. {mancanti[:3]}; subjects {subj_mancanti[:5]})")
    if inattesi:
        print(f"UNEXPECTED: {len(inattesi):,} folders matching no work unit "
              f"(e.g. {inattesi[:3]})")
    if not mancanti and not inattesi:
        print("COMPLETE: every work unit present exactly once.")
    return len(mancanti) + len(inattesi)


def compute_scores_only(N_CONTEXT, spec, work_path, pool_path,
                         extraction_grid_seed, subsample_seed, n_replicates=1,
                         subject_start=None, subject_end=None):
    """Compute the scores on an already complete result_dir -- the final step of a
    partitioned run, after the results of the two sites have been merged."""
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
            f"Incomplete results: {len(missing)} simulations missing out of "
            f"{(hi - lo) * len(contexts) * n_replicates} in the range [{lo}, {hi}) "
            f"(e.g. {missing[:3]}). The scores are computed only on the complete set.")
    print(f"Computing evaluation scores on {hi - lo} subjects [{lo}, {hi}) x {len(contexts)} "
          f"contexts x {n_replicates} replicates...")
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
                        help="initial_conditions.json (rule initial_conditions): the 5 shared initial "
                             "conditions; each subject uses the one assigned to it.")
    parser.add_argument('--mutants-per-interface', type=int, required=True,
                        help="config MUTATION.N: the expected number of models is interfaces x this "
                             "value, compared with the .bnd files of the pool.")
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
                        help='local-pool (default): few SLURM jobs (--chunk-total), each one runs its '
                             'simulations with a pool of local workers on a whole node (tubulomodel '
                             'Morris/Sobol style). remote-per-job: one SLURM job per simulation -- selectable '
                             'explicitly if the dedicated sbatch for local-pool is not yet ready on the HPC.')
    parser.add_argument('--chunk-total', type=int, default=10,
                        help='Only --backend local-pool: into how many slices to split subjects x contexts (default: 10)')
    parser.add_argument('--pool-script-name', type=str, default="sampling_pool_job.sh",
                        help='Only --backend local-pool: remote sbatch script for a chunk (default: sampling_pool_job.sh)')
    parser.add_argument('--accounts', type=str, default=None,
                        help='Only --backend local-pool (required): JSON of the OFFLINE_HPC block of the config '
                             'plus remote_url of the default account (change two-hpc-accounts-offline). '
                             'Each account uses <remote_base>/jobs, /results and /logs.')
    parser.add_argument('--time-limit', type=_slurm_time, default=None,
                        help='Only --backend local-pool: SLURM limit ("HH:MM:SS") of the chunks without slow '
                             'models. Absent: that of the script (#SBATCH --time).')
    parser.add_argument('--time-limit-slow', type=_slurm_time, default=None,
                        help='Only --backend local-pool: SLURM limit ("HH:MM:SS") of the chunks with at least one '
                             'model of --slow-families.')
    parser.add_argument('--slow-families', type=str, default="",
                        help='Only --backend local-pool: slow families, comma-separated '
                             '(e.g. prostate_cancer,macrophage).')
    parser.add_argument('--signal-margin', type=int, default=None,
                        help='Only --backend local-pool: walltime warning in seconds, passed to sbatch '
                             'as --signal=B:TERM@<s>. Absent: that of the script.')
    parser.add_argument('--no-preflight', action='store_true',
                        help='TEST ONLY: skip the startup check of the accounts')
    parser.add_argument('--poll-interval', type=int, default=30,
                        help='Only --backend local-pool: seconds between one poll and the next of the running chunks (default: 30)')
    parser.add_argument('--test-subjects', type=str, default=None,
                        help='TEST ONLY (task 8.1): comma-separated subject indices. Off by default.')
    parser.add_argument('--test-contexts', type=int, default=None,
                        help='TEST ONLY (task 8.1): simulate only the first K contexts. Off by default.')
    parser.add_argument('--sampling-seed', type=int, required=True,
                        help='Seed for the generation of subjects/contexts (R3.4.a rebuttal, reviewer 3). '
                             'Also used to select which of the 2000 extraction contexts make up '
                             'the 215 of the sampling (single numbering, doe_covering_array.numbered_contexts) '
                             'and for the assignment of the initial conditions (per interface).')
    parser.add_argument('--extraction-grid-seed', type=int, required=True,
                        help='Same seed as --grid-seed in data_extraction_hpc.py (config.yaml: '
                             'EXTRACTION_GRID_SEED): needed to rebuild the IDENTICAL 2000-context grid '
                             'from which the 215 of the sampling are subsampled (never newly generated contexts).')
    parser.add_argument('--replicates', type=int, default=3,
                        help='R3.5.a rebuttal (reviewer 3): stochastic replicates per (subject, context) '
                             '(different random_seed, same combo), to estimate the variability due to the simulator (default: 3)')

    parser.add_argument('--subject-start', type=int, default=None,
                        help='First subject of this invocation (included). Used to split the '
                             'filtering between two clusters: both enumerate ALL the subjects and '
                             'contexts (global numbering, job names that do not collide) and '
                             'each submits only its own range. Do not split the '
                             'pool folder instead: both would restart from zero.')
    parser.add_argument('--subject-end', type=int, default=None,
                        help='Last subject of this invocation (EXCLUDED). Half-open range, '
                             'so [0,N) and [N,M) are complementary without overlaps.')
    parser.add_argument('--max-live-cells', type=int, required=True,
                        help="Cap on LIVE cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS, 20000): "
                             "change offline-dataset-failures-cell-cap")
    parser.add_argument('--done-file', type=str, default=None,
                        help="Completion marker (only Snakemake output of the sampling rule, "
                             "change offline-dataset-failures-cell-cap D7): written last, only "
                             "with all the simulations of the plan present, never on a partial range")
    parser.add_argument('--scores-only', action='store_true',
                        help='Does not simulate anything: computes the evaluation scores on an already '
                             'complete result_dir. It is the final step of a partitioned run, after '
                             'merging the results of the two sites.')
    parser.add_argument('--compare-digests', type=str, nargs=2, default=None,
                        metavar=('A', 'B'),
                        help='Compare two digests of initial positions and report the models that '
                             'diverge. Exits non-zero if they differ.')
    parser.add_argument('--check-merged', action='store_true',
                        help='Check that the merged result_dir contains every (subject, context, '
                             'replicate) exactly once: report the gaps left between two ranges '
                             'and the unexpected folders. Exits non-zero if something is wrong.')
    parser.add_argument('--initial-positions-digest', type=str, default=None,
                        help='Write the per-model digest of the derived initial positions and exit. '
                             'The two sites compare it BEFORE merging the results: if they run different code '
                             'or configurations they produce different positions for the same '
                             'models, and in the merge the difference would not be seen.')

    args = parser.parse_args()

    # R3.4.a rebuttal: dedicated seed for this phase -- it has no effect if
    # subjects.csv/contexts.pickle already exist (_load_or_generate_subjects_contexts
    # reloads them from disk without generating anything new).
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
            sys.exit(1)      # abandoned: list already written, no marker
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
    # Legacy backends (one job per simulation / local): no failure count;
    # the marker is written as before, when the rule's exit code 0 was enough.
    if args.done_file:
        lpb.write_done_file(args.done_file, {"stage": "sampling", "backend": args.backend,
                                             "time": time.strftime("%Y-%m-%d %H:%M:%S")})

