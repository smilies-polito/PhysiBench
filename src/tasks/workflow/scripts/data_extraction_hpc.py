# simulations/data_extraction_hpc.py


import argparse
import os
import sys
import pickle
import shutil
import time
import subprocess
import json
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

from data_extraction_physiboss import Physiboss, ModelParameters, Protocols
from initial_positions import InitialPosition, log_coverage_parameters, load_initial_conditions, get_initial_condition, N_INITIAL_CONDITIONS
from doe_covering_array import numbered_contexts
import local_pool_backend as lpb
import pool_accounts as pa
import dataset_times
import offline_store as ostore

# ==================== CONFIG HPC (GLOBAL VARIABLES FROM CLI) ====================
remote_user = None
remote_host = None
remote_base = None
remote_results_path = None
run_script = None

# ==================== SCHEDULING (GLOBAL VARIABLES FROM CLI) ====================
GRID_SIZE       = None
# R3.5.a rebuttal (reviewer 3): a SINGLE seed shared by all models,
# no longer a different one per model -- the reviewer explicitly asks for
# "a shared core set of contexts applied to all 60 models" to have
# paired model-to-model comparisons on the same context, not a different
# (although valid) covering array for each.
GRID_SEED       = None
# R3.5.a rebuttal (reviewer 3): number of stochastic replicates per context,
# to estimate the variability due to the simulator (PhysiCell is deterministic
# with the same random_seed -- see _apply_xml_settings in data_extraction_physiboss.py).
# The total number of simulations per model is 5 conditions x N_CONTEXTS x N_REPLICATES
# (change offline-dataset-simulations).
N_REPLICATES    = None
MAX_CONCURRENT  = None
SAVE_TIME       = None
MAX_RETRIES     = None
STALE_MINUTES   = None
base_mount_path = None
# Released folder of the model files (<root>/<family>/<version>.bnd|.cfg). The working
# files go to base_mount_path (change dataset-release-export, D4); None: base_mount_path.
model_files_root = None
times_dir = None


def _model_files_root():
    return model_files_root or base_mount_path
# Simulations abandoned in this invocation, over all models: (model, job,
# failed chunks, reason). Change offline-dataset-failures-cell-cap, D3.
ABANDONED: List[Tuple[str, str, int, str]] = []
MAX_LIVE_CELLS: Optional[int] = None   # --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)
# Change offline-dataset-simulations: allowed blocks of contexts (design D4) and
# single numbering (design D3). GRID_SIZE stays 2000 to build the grid;
# only the first N_CONTEXTS are planned.
ALLOWED_NUMBER_OF_CONTEXTS = (500, 1000, 1500, 2000)
CONTEXT_BLOCK   = 500               # contexts per chunk (change dataset-campaign-continuous-queue, D2)
N_CONTEXTS      = None
SUBSAMPLE_SEED  = None
N_OFFLINE       = None
CONTEXT_NUMBERS: List[int] = []     # the planned numbers: 1..N_CONTEXTS (or, in tests only, a list)


# ==================== LISTA MODELLI E CONDIZIONI INIZIALI ====================
# The models to simulate are the ones selected in model_selection.json (written by the
# selection in the notebook: reference_model, variant_ID, model_ID). The initial
# populations are the 5 shared conditions of initial_conditions.json, by number:
# no more position per model and no fallback without a seed.
CONDITIONS: Dict[int, InitialPosition] = {}
MODELS: List[Tuple[str, str, Optional[str]]] = []

def parse_model_key(model_key: str) -> Tuple[str, str, Optional[str]]:
    parts = model_key.split("_")
    if len(parts) < 2:
        raise ValueError(f"Invalid model key format: {model_key}")
    if parts[-1].startswith("V"):
        return "_".join(parts[:-1]), parts[-1], None
    if len(parts) < 3 or not parts[-2].startswith("V"):
        raise ValueError(f"Invalid model key format: {model_key}")
    return "_".join(parts[:-2]), parts[-2], parts[-1]


def load_selected_models(selection_path: str) -> List[Tuple[str, str, Optional[str]]]:
    """(reference_model, variant_ID, model_ID) of the selected models, in the order
    of the file. The same list is read by the conversion and the manifest."""
    with open(selection_path, "r") as f:
        records = json.load(f)
    models = [(r["reference_model"], r["variant_ID"], None if r.get("model_ID") is None else str(r["model_ID"]))
              for r in records]
    if len(set(models)) != len(models):
        raise ValueError(f"{selection_path}: duplicated models")
    return models


def load_models_and_conditions(pool_directory, selection_path, conditions_path):
    global CONDITIONS, MODELS
    CONDITIONS = load_initial_conditions(conditions_path)
    MODELS = load_selected_models(selection_path)
    for family, version, _ in MODELS:
        original_path = os.path.join(pool_directory, family)
        destination_dir = os.path.join(_model_files_root(), family)
        os.makedirs(destination_dir, exist_ok=True)
        import filecmp
        for ext in ("bnd", "cfg"):
            src = os.path.join(original_path, f"{version}.{ext}")
            dst = os.path.join(destination_dir, f"{version}.{ext}")
            # Only if it is missing or different: a second run does not touch the dataset.
            if not (os.path.isfile(dst) and filecmp.cmp(src, dst, shallow=False)):
                print(f"Copying {src} to {dst}")
                shutil.copyfile(src, dst)


def validate_number_of_contexts(n: int) -> int:
    if int(n) not in ALLOWED_NUMBER_OF_CONTEXTS:
        raise SystemExit(f"extraction_number_of_contexts is {n}; allowed values: "
                         f"{', '.join(map(str, ALLOWED_NUMBER_OF_CONTEXTS))}. Nothing simulated.")
    return int(n)

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "ConnectTimeout=10",
    # Optional but recommended: multiplexing to reduce handshakes
    # "-o", "ControlMaster=auto",
    # "-o", "ControlPersist=60s",
    # "-o", "ControlPath=~/.ssh/ctl-%r@%h:%p",
]

# ==================== SIM PARAMS ====================
# The simulation parameters shared with the other phases have NO default here:
# they are copied from SimulationParameters.get_defaults() by extraction_sim_params()
# (change diffusion-dt-1-threshold-20, spec network-update-regime). Before, this
# dataclass kept its own copy, which stayed at dt_diffusion 0.256 and
# intracellular_dt/scaling 10/10 while the other phases had moved to 120/1
# (decision of 2026-09-15): the extraction ran in a different regime.
SHARED_SIM_FIELDS = ("max_time", "domain_size", "dt_diffusion", "dt_mechanics", "dt_phenotype",
                     "diffusion_coefficient", "speed", "intracellular_dt", "scaling")


# SimParams lives in data_extraction_physiboss.py, which uses only the standard library:
# the worker on the node runs with the system python3 (without numpy) and to
# unpickle the payload it must import the module of the class. Here it used to import
# doe_covering_array, i.e. numpy: verified, the unpickle failed without numpy.
from data_extraction_physiboss import SimParams


def extraction_sim_params(save_time, max_live_cells=None):
    """SimParams of the extraction: the shared fields from SimulationParameters.get_defaults().

    The import is in here, not at the top of the module: this function runs only on the
    client; an instance unpickled on the node already carries its values."""
    from simulation_model_protocol import SimulationParameters
    d = SimulationParameters.get_defaults()
    # SimParams comes from data_extraction_physiboss, so the pickle registers it
    # with that module even when this file runs as __main__.
    # Cap on live cells only, at the config value, as in the offline (change
    # offline-dataset-failures-cell-cap): same XML, the reuse test requires it.
    if max_live_cells is None:
        raise SystemExit("max_live_cells missing: --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)")
    return SimParams(**{f: getattr(d, f) for f in SHARED_SIM_FIELDS}, save_time=save_time,
                     cell_cap_live_only=True, max_live_cells=int(max_live_cells))


# ==================== GRID ====================
# The grid rows have period and duration as FRACTIONS, like the 48 online
# protocols (change unify-context-ranges); the minutes for the simulator come from
# _row_minutes / simulation_model_protocol.stimulation_minutes.
# The contexts come from the single numbering, doe_covering_array.numbered_contexts
# (shared with offline_sampling.py): 1-215 are the offline contexts, 216-2000 the
# other grid rows. The first N_CONTEXTS are planned (blocks of 500).

# ==================== HPC STATUS HELPERS ====================
# ssh/scp are compiled against the SYSTEM OpenSSL. Inside the container
# LD_LIBRARY_PATH points to the conda libraries (needed by libstdc++ for
# numpy/scipy), and those binaries end up loading a libcrypto of a different minor
# version: OpenSSH notices, prints "OpenSSL version mismatch"
# and calls fatal(). The driver only saw failed scp/ssh and retried in vain
# every 60 s, without submitting anything.
#
# So "env -u LD_LIBRARY_PATH" is prepended to every invocation: the parent
# process keeps its already loaded libraries, the ssh/scp children start clean.
SSH_ENV_PREFIX = ["env", "-u", "LD_LIBRARY_PATH"]
SSH_ENV_PREFIX_STR = "env -u LD_LIBRARY_PATH"

def check_remote_status(job_name: str) -> str:
    """
    Returns:
      - "OK"   if results/<job>/finished.ok exists
      - "ERR"  if results/<job>/finished.err exists
      - "NONE" otherwise, or on transient SSH failures/timeouts (so the loop can retry)
    """
    cmd = [
        *SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
        (
            f"if [ -f {remote_results_path}/{job_name}/finished.ok ]; then echo OK; "
            f"elif [ -f {remote_results_path}/{job_name}/finished.err ]; then echo ERR; "
            f"else echo NONE; fi"
        ),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=20)
        last = out.decode().strip().splitlines()[-1].strip()
        return last
    except subprocess.TimeoutExpired:
        # Transient: treat as NONE so the outer loop retries later
        return "NONE"
    except subprocess.CalledProcessError:
        # e.g., "Connection closed by host" or nonzero exit -> transient
        return "NONE"
    except Exception:
        # Any other unexpected issue: don't crash the orchestrator
        return "NONE"

# -------------------- CPU TIME HELPERS (no sacct) --------------------
def _times_csv_path(base_model_dir: str) -> str:
    """
    Build the per-model CSV path: <times_dir>/data_extraction_hpc_time_<MODEL>.csv
    MODEL is inferred from base_model_dir basename (e.g., 'macrophage_V2').
    """
    return dataset_times.times_csv_path(times_dir, os.path.basename(base_model_dir.rstrip("/")))

# Writing of the times shared with the conversion (dataset_times.py, change
# pre-offline-fixes D6-D7): same columns, no sim_id written twice.
def _parse_cpu_time_csv(csv_path: str) -> Dict[str, Optional[str]]:
    return dataset_times.parse_cpu_time_csv(csv_path)


def _update_total_row(times_csv: str) -> None:
    dataset_times.update_total_row(times_csv)

# ==================== FETCH (JSON + TEMPI) ====================
def dataset_file_stem(condition: int, context_id: int, replicate: int) -> str:
    """Name of the files of a simulation: condition, context, replicate (design D4)."""
    return f"{condition}_{context_id}_{replicate}"


# ==================== STORE DEL MODELLO ====================
# Change extraction-compact-storage: the simulations of a model live in
# <model>/data/store/, one compact file and one index per chunk attempt, with
# the same module as the offline and the key sim_id = <condition>_<context>_<replicate>
# (D1, D2). No more cell_data/, input_parameters/, run_info/ per simulation:
# they are written only at the release export (export_dataset_files.py, D8).
_MODEL_STORES: Dict[str, "ostore.OfflineStore"] = {}
_STAGED: Dict[str, Dict[str, str]] = {}
STAGING_MAP = "sim_ids.tsv"


def model_store_dir(base_model_dir: str) -> str:
    return ostore.dataset_store_dir(base_model_dir)


def model_store(base_model_dir: str) -> "ostore.OfflineStore":
    """The model store (indexes read once per process, then updated at every
    attempt saved with add_published)."""
    key = os.path.abspath(base_model_dir)
    if key not in _MODEL_STORES:
        _MODEL_STORES[key] = ostore.OfflineStore(model_store_dir(key), key="sim_id")
    return _MODEL_STORES[key]


def staging_dir(base_model_dir: str) -> str:
    """remote-per-job backend only (D6): the jobs downloaded one by one wait here, one
    folder per job, and at the end of the model they enter the store in a single file."""
    return os.path.join(base_model_dir, "data", "staging")


def _staged(base_model_dir: str) -> Dict[str, str]:
    """{sim_id: job} of the jobs waiting in the staging (read once, then updated)."""
    key = os.path.abspath(base_model_dir)
    if key not in _STAGED:
        out = {}
        path = os.path.join(staging_dir(key), STAGING_MAP)
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    job, stem = line.split()
                    if os.path.isfile(os.path.join(staging_dir(key), job, "finished.ok")):
                        out[stem] = job
        _STAGED[key] = out
    return _STAGED[key]


def flush_staging(base_model_dir: str) -> int:
    """Moves the staging jobs into the store (D6) and empties the staging. Returns how many."""
    staged = _staged(base_model_dir)
    if not staged:
        return 0
    store = model_store(base_model_dir)
    name = ostore.free_name(store.store_dir, "remote_backend")
    published = ostore.store_from_dir(staging_dir(base_model_dir), store.store_dir, name,
                                      skip=set(store.where), sim_ids={j: k for k, j in staged.items()})
    if published:
        store.add_published(name)
    shutil.rmtree(staging_dir(base_model_dir), ignore_errors=True)
    _STAGED[os.path.abspath(base_model_dir)] = {}
    return len(published)


def check_if_featched(condition: int, context_id: int, replicate: int, base_model_dir: str) -> bool:
    """True if this (condition, context, replicate) is already in the dataset: in the index
    of the model store (D4), or waiting in the staging of the per-job backend (D6).

    It covers both the simulations produced by a previous run of this phase, and
    those reused from the filtering and converted by convert_sampling_to_dataset.py:
    they have the same sim_id, so the extraction skips the already
    covered contexts by itself without keeping a separate list.
    """
    stem = dataset_file_stem(condition, context_id, replicate)
    return model_store(base_model_dir).has(stem) or stem in _staged(base_model_dir)


def _append_times_rows(base_model_dir: str, cpu_texts: Dict[str, Tuple[str, List[str]]]) -> None:
    """Time rows, as before, from the text of the CPU_time_*.csv. cpu_texts:
    {job: (sim_id, [texts])}."""
    dataset_times.append_times_rows(_times_csv_path(base_model_dir), [
        {"job_name": job, "sim_id": stem, **dataset_times.parse_cpu_time_text(text)}
        for job, (stem, texts) in sorted(cpu_texts.items()) for text in texts])

def fetch_jsons(job_name: str, sim_id: Tuple[int, int, int], base_model_dir: str) -> None:
    """
    Download ONLY postprocessed JSONs (and CPU time CSV), then clean remote.
    The post_json goes into the model staging and, at the end of the model, into the store with
    sim_id = (condition, context_id, replicate) (change extraction-compact-storage, D6).
    The CPU times go into the model CSV.
    """

    # Remote and local temp
    remote_post = f"{remote_results_path}/{job_name}/post_json"
    local_tmp   = os.path.join(base_model_dir, "tmp", job_name, "post_json")
    os.makedirs(local_tmp, exist_ok=True)

    # Ensure remote dir exists (avoid scp failure).
    # On transient SSH failures, wait 60s and retry until success.
    while True:
        try:
            subprocess.run([
                *SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
                f"test -d {remote_post} || mkdir -p {remote_post}"
            ], check=True)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"⚠️ ssh failed while preparing {job_name} ({e}). Retry in 60s...")
            time.sleep(60)

    # Copy everything present in post_json.
    # On transient SCP failures, wait 60s and retry until success.
    while True:
        try:
            subprocess.run([
                "scp", "-r",
                f"{remote_user}@{remote_host}:{remote_post}/*",
                local_tmp
            ], check=True)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"⚠️ scp failed while fetching {job_name} ({e}). Retry in 60s...")
            time.sleep(60)

    _process_local_post_json(local_tmp, job_name, sim_id, base_model_dir)

    # Clean local temp (entire job tmp)
    subprocess.run(["rm", "-rf", os.path.join(base_model_dir, "tmp", job_name)], check=False)

    # Clean remote job dir to free space.
    # On transient SSH failures, wait 60s and retry until success.
    while True:
        try:
            subprocess.run([
                *SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
                f"rm -rf {remote_results_path}/{job_name}"
            ], check=True)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"⚠️ ssh failed while cleaning remote dir for {job_name} ({e}). Retry in 60s...")
            time.sleep(60)


def _process_local_post_json(local_post_json_dir: str, job_name: str, sim_id: Tuple[int, int, int], base_model_dir: str) -> None:
    """
    remote-per-job backend only (fetch_jsons): puts the downloaded post_json of a job
    into the model staging and records its CPU times. At the end of the model
    flush_staging() moves it into the store (change extraction-compact-storage, D6).
    The local-pool backend does not go through here: it reads the chunk tar directly
    into the store (_fetch_and_merge_extraction_chunk).
    """
    stem = dataset_file_stem(*sim_id)
    if not os.path.isfile(os.path.join(local_post_json_dir, ostore.cell_data_name(job_name))):
        return   # failed: nothing to save
    dst = os.path.join(staging_dir(base_model_dir), job_name)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    shutil.move(local_post_json_dir, os.path.join(dst, "post_json"))
    open(os.path.join(dst, "finished.ok"), "w").close()
    with open(os.path.join(staging_dir(base_model_dir), STAGING_MAP), "a") as f:
        f.write(f"{job_name}\t{stem}\n")
    _staged(base_model_dir)[stem] = job_name
    post = os.path.join(dst, "post_json")
    texts = []
    for fname in sorted(os.listdir(post)):
        if fname.startswith("CPU_time_") and fname.endswith(".csv"):
            with open(os.path.join(post, fname), encoding="utf-8", newline="") as f:
                texts.append(f.read())
    _append_times_rows(base_model_dir, {job_name: (stem, texts)})

# ==================== WORK UNITS ====================
# A simulation is addressed by (condition, context, replicate), design D4:
# condition 1..5, context from the single numbering (1..N_CONTEXTS), replicate
# 1..N_REPLICATES. The condition comes first: it is the division upstream of the context.
WORK_UNITS: List[Tuple[int, int, int, Tuple[float, float, float, float, float, float]]] = []
_FIELDS = ("tp", "td", "xmin", "xmax", "ymin", "ymax")


def planned_contexts(grid_seed: int, subsample_seed: int, n_offline: int, grid_size: int,
                     context_numbers: List[int]):
    """{number: combo} of the planned contexts, from the single numbering."""
    numbered = {c["number"]: tuple(c[f] for f in _FIELDS)
                for c in numbered_contexts(grid_seed, subsample_seed, n_offline=n_offline, grid_size=grid_size)}
    return {n: numbered[n] for n in context_numbers}


def build_work_units(contexts_by_number, n_replicates, n_conditions: int = N_INITIAL_CONDITIONS):
    """(condition, context_id, replicate, combo) for every simulation, all 1-based."""
    return [
        (k, context_id, r + 1, combo)
        for k in range(1, n_conditions + 1)
        for context_id, combo in contexts_by_number.items()
        for r in range(n_replicates)
    ]


def _row_minutes(tp: float, td: float, sim_params: SimParams) -> Tuple[float, float]:
    """(period, duration) in minutes of a grid row, which has the fractions of the 48
    online protocols (change unify-context-ranges): same rule, stimulation_minutes.
    Imported in here for the same reason as extraction_sim_params: it runs only on the client."""
    from simulation_model_protocol import stimulation_minutes
    return stimulation_minutes(tp, td, sim_params.max_time)


# ==================== SUBMIT ====================
def submit_one(condition: int,
               context_id: int,
               combo: Tuple[float, float, float, float, float, float],
               replicate: int,
               sim_params: SimParams,
               model: ModelParameters,
               model_id: Optional[str],
               base_model_dir: str) -> Tuple[str, int]:
    tp, td, xmin, xmax, ymin, ymax = combo
    init_pos = get_initial_condition(CONDITIONS, condition)
    period_min, duration_min = _row_minutes(tp, td, sim_params)

    protocol = Protocols(
        treatment_duration=duration_min,
        treatment_period=period_min,
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
        initial_positions=init_pos
    )
    model_tag = f"{model.boolean_family}_{model.boolean_model}" if model_id is None else f"{model.boolean_family}_{model.boolean_model}_{model_id}"
    job_name  = _extraction_job_name(model_tag, condition, context_id, combo, replicate)
    # random_seed 0-based: it is the PhysiCell seed, not the released replicate
    # number. The three replicates of a context stay seed 0, 1, 2 as in the
    # filtering, so the reused runs and the new ones are comparable.
    Physiboss.run_remote_wt_settings(model, protocol, job_name, sim_params,
                                     remote_user, remote_host, remote_base, run_script, base_mount_path,
                                     random_seed=replicate - 1)
    return (job_name, (condition, context_id, replicate))

# ==================== RUN (DYNAMIC QUEUE + FAULT TOLERANCE) ====================
def run_for_one_model(boolean_family: str, boolean_model: str, model_id: Optional[str] = None) -> None:
    print(f"\n=== MODEL: {boolean_family}/{boolean_model} ===")
    model = ModelParameters(boolean_family=boolean_family, boolean_model=boolean_model)

    model_tag = f"{boolean_family}_{boolean_model}" if model_id is None else f"{boolean_family}_{boolean_model}_{model_id}"
    base_model_dir = os.path.join(base_mount_path, model_tag)
    data_dir = os.path.join(base_model_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    # Jobs left in the staging by an interrupted run: into the store before restarting.
    flush_staging(base_model_dir)

    global WORK_UNITS
    WORK_UNITS = build_work_units(planned_contexts(GRID_SEED, SUBSAMPLE_SEED, N_OFFLINE, GRID_SIZE, CONTEXT_NUMBERS),
                                  N_REPLICATES)
    sim_params = extraction_sim_params(SAVE_TIME, MAX_LIVE_CELLS)

    submitted = 0
    completed = 0
    total     = len(WORK_UNITS)

    # in_flight: job_name -> {sim_id, retries, submitted_at}
    in_flight: Dict[str, Dict] = {}

    def maybe_submit():
        nonlocal submitted
        nonlocal completed
        while submitted < total and len(in_flight) < MAX_CONCURRENT:
            # Verify the data isn't already there
            condition, context_id, replicate, combo = WORK_UNITS[submitted]
            exists = check_if_featched(condition, context_id, replicate, base_model_dir)
            if exists:
                #print(f"{base_model_dir}-{submitted}: Skipping - exists already.")
                submitted += 1
                completed += 1
                continue

            job_name, sim_id = submit_one(condition, context_id, combo, replicate, sim_params, model, model_id, base_model_dir)
            in_flight[job_name] = {
                "sim_id": sim_id,
                "retries": 0,
                "submitted_at": time.time(),
            }
            submitted += 1
            print(f"➡️ submit {job_name} | running:{len(in_flight)}/{MAX_CONCURRENT} | left:{total-submitted}")
    # First wave
    maybe_submit()

    while completed < total:
        progressed = False

        if len(in_flight.keys()) == 0:
            maybe_submit()
            continue

        for job_name in list(in_flight.keys()):
            status = check_remote_status(job_name)
            meta   = in_flight[job_name]
            sim_id = meta["sim_id"]

            if status == "OK":
                fetch_jsons(job_name, sim_id, base_model_dir)
                del in_flight[job_name]
                completed += 1
                progressed = True
                print(f"✅ done {job_name} | running:{len(in_flight)}/{MAX_CONCURRENT} | completed:{completed}/{total}")
                maybe_submit()

            elif status == "ERR":
                if meta["retries"] < MAX_RETRIES:
                    # Remote cleanup and retry
                    subprocess.run([
                        *SSH_ENV_PREFIX, "ssh", f"{remote_user}@{remote_host}",
                        f"rm -rf {remote_results_path}/{job_name}"
                    ], check=False)
                    cond, ctx_id, rep = sim_id
                    combo_retry = next(c for k, cid, r, c in WORK_UNITS if (k, cid, r) == sim_id)
                    new_job_name, _ = submit_one(cond, ctx_id, combo_retry, rep, sim_params, model, model_id, base_model_dir)
                    del in_flight[job_name]
                    in_flight[new_job_name] = {**meta, "retries": meta["retries"] + 1, "submitted_at": time.time()}
                    print(f"🔁 retry {job_name} -> {new_job_name} (attempt {meta['retries']+1}/{MAX_RETRIES})")
                    progressed = True
                else:
                    # Hard fail: fetch whatever is there (usually nothing) and free slot
                    fetch_jsons(job_name, sim_id, base_model_dir)
                    del in_flight[job_name]
                    completed += 1
                    print(f"❌ failed {job_name} (no more retries) | completed:{completed}/{total}")
                    progressed = True
                    maybe_submit()

            else:  # "NONE"
                if (time.time() - meta["submitted_at"]) > (STALE_MINUTES * 60):
                    if meta["retries"] < MAX_RETRIES:
                        cond, ctx_id, rep = sim_id
                        combo_stale = next(c for k, cid, r, c in WORK_UNITS if (k, cid, r) == sim_id)
                        new_job_name, _ = submit_one(cond, ctx_id, combo_stale, rep, sim_params, model, model_id, base_model_dir)
                        del in_flight[job_name]
                        in_flight[new_job_name] = {**meta, "retries": meta["retries"] + 1, "submitted_at": time.time()}
                        print(f"🕒 stale → retry {job_name} -> {new_job_name} (attempt {meta['retries']+1}/{MAX_RETRIES})")
                        progressed = True
                    else:
                        # Give up; don't fetch to avoid deleting potentially useful debug residue
                        del in_flight[job_name]
                        completed += 1
                        print(f"⚠️ stale drop {job_name} | completed:{completed}/{total}")
                        progressed = True
                        maybe_submit()

        if not progressed:
            print(f"⏳ running:{len(in_flight)}/{MAX_CONCURRENT} | queued:{total-submitted}")
            time.sleep(15)

    # End of model: the jobs downloaded one by one enter the store (D6).
    n_staged = flush_staging(base_model_dir)
    print(f"store: {n_staged} simulations saved in {model_store_dir(base_model_dir)}")
    # After finishing this model: recompute TOTAL row in the per-model CSV
    _update_total_row(_times_csv_path(base_model_dir))

    print(f"🎉 Completed {boolean_family}/{boolean_model}. Data in: {data_dir}")

def main():
    for fam, mod, model_id in reversed(MODELS):
        run_for_one_model(fam, mod, model_id)


# ==================== BACKEND local-pool (chunked SLURM + local pool) ====================

def _extraction_job_name(model_tag: str, condition: int, context_id: int, combo, replicate: int) -> str:
    """The job carries condition, context and replicate, not a flat index (same scheme in both backends)."""
    tp, td = combo[0], combo[1]
    return f"{model_tag}_sim_{condition}_{context_id}_{replicate}_TP{tp}_TD{td}"


def _stage_extraction_model_pool(model: ModelParameters, staging_dir: str) -> None:
    """Copies ONLY the .bnd/.cfg of the model of this run into staging_dir (layout {family}/{version}.bnd|.cfg), to ship with every chunk."""
    family, version = model.boolean_family, model.boolean_model
    os.makedirs(os.path.join(staging_dir, family), exist_ok=True)
    for ext in ("bnd", "cfg"):
        src = os.path.join(_model_files_root(), family, f"{version}.{ext}")
        dst = os.path.join(staging_dir, family, f"{version}.{ext}")
        shutil.copyfile(src, dst)


@dataclass
class ExtractionChunk:
    """A chunk of the dataset: one model and one block of contexts (change
    dataset-campaign-continuous-queue, D1-D3). units: [(condition, context, replicate, combo)]."""
    family: str
    version: str
    model_id: Optional[str]
    label: str          # from the block ("c501_1000"), not from an index: it does not depend on N_CONTEXTS
    units: list

    @property
    def model_tag(self) -> str:
        return _model_tag(self.family, self.version, self.model_id)

    @property
    def prefix(self) -> str:
        return f"{self.model_tag}_extract_{self.label}"


def _model_tag(family: str, version: str, model_id: Optional[str]) -> str:
    return f"{family}_{version}" if model_id is None else f"{family}_{version}_{model_id}"


def build_chunks(models, contexts_by_number, n_replicates: int,
                 n_conditions: int = N_INITIAL_CONDITIONS) -> List[ExtractionChunk]:
    """The single queue (D2, D4): first block 1-500 of all models, in the order of
    model_selection.json, then 501-1000 and so on. No random draw."""
    blocks: Dict[int, dict] = {}
    for number, combo in contexts_by_number.items():
        blocks.setdefault((number - 1) // CONTEXT_BLOCK, {})[number] = combo
    chunks = []
    for b in sorted(blocks):
        units = build_work_units(blocks[b], n_replicates, n_conditions)
        label = f"c{b * CONTEXT_BLOCK + 1}_{(b + 1) * CONTEXT_BLOCK}"
        chunks += [ExtractionChunk(fam, mod, model_id, label, units) for fam, mod, model_id in models]
    return chunks


def _pending_units(chunk: ExtractionChunk, base_model_dir: str, excluded=()) -> Dict[str, tuple]:
    """{job: unit} of the chunk still without a result, minus the jobs in excluded (abandoned
    D2, in flight): extending the block from 500 to 1000 plans only the new contexts."""
    out = {}
    for unit in chunk.units:
        condition, context_id, replicate, combo = unit
        if check_if_featched(condition, context_id, replicate, base_model_dir):
            continue
        job = _extraction_job_name(chunk.model_tag, condition, context_id, combo, replicate)
        if job not in excluded:
            out[job] = unit
    return out


def _records_root() -> str:
    """Chunk records on the client (run.json, failed_logs/, markers/*.err), from which the
    failures of each simulation are counted (D2). The job names carry the model."""
    return os.path.join(times_dir, "chunk_logs")


def _prepare_extraction_chunk_payload(chunk_dir_local: str, pending: Dict[str, tuple],
                                       model: ModelParameters, sim_params: SimParams) -> None:
    os.makedirs(chunk_dir_local, exist_ok=True)
    model_pool_dir = os.path.join(chunk_dir_local, "model_pool")
    if os.path.exists(model_pool_dir):
        shutil.rmtree(model_pool_dir)
    _stage_extraction_model_pool(model, model_pool_dir)

    tasks = []
    for job_name, (condition, context_id, replicate, combo) in pending.items():
        replicate_idx = replicate - 1   # PhysiCell seed, 0-based
        tp, td, xmin, xmax, ymin, ymax = combo
        init_pos = get_initial_condition(CONDITIONS, condition)
        period_min, duration_min = _row_minutes(tp, td, sim_params)
        protocol = Protocols(
            treatment_duration=duration_min, treatment_period=period_min,
            xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
            initial_positions=init_pos,
        )
        # job_name comes from (condition, context, replicate), like job_index in the record: it is the
        # only key that links the jobs/<job_name> folder on the HPC to its simulation.
        tasks.append((job_name, model, protocol, sim_params, replicate_idx))

    with open(os.path.join(chunk_dir_local, "tasks.pickle"), "wb") as f:
        # protocol=4 and not the default: the payload is written by the python of the
        # driver and read back by the SYSTEM python3 of the node, which may be
        # older. Protocol 4 is readable by any Python 3.4+.
        pickle.dump(tasks, f, protocol=4)


# A chunk killed hard (SIGKILL, node crash, OOM) writes no
# marker: the trap of extraction_pool_job.sh does not run. Without this check the
# poll would stay on "still running" forever. squeue is the truth:
# if the job is no longer in the queue and no marker appeared, it is dead.
SLURM_GRACE_SECONDS = 180   # squeue may not see it right after sbatch


def _parse_slurm_job_id(sbatch_output: str) -> Optional[str]:
    m = re.search(r"Submitted batch job (\d+)", sbatch_output)
    return m.group(1) if m else None


# HPC accounts of the local-pool (change two-hpc-accounts-offline): list of
# pool_accounts.PoolAccount of the EXTRACTION_HPC block, default first. It is
# set by prepare_accounts() (main, reuse_test.py) before the first model.
ACCOUNTS: Optional[list] = None
POOL_SCRIPT: Optional[str] = None


def prepare_accounts(accounts, pool_script_name: str, preflight: bool = True) -> None:
    """Local-pool accounts for this invocation: open records only on configured
    accounts, then the startup check of every account (D3, D5). Only once,
    before any submission."""
    global ACCOUNTS, POOL_SCRIPT
    ACCOUNTS = pa.parse_accounts(accounts, "EXTRACTION_HPC") if not isinstance(accounts, list) else accounts
    POOL_SCRIPT = pool_script_name
    pa.check_open_accounts(_records_root(), ACCOUNTS)
    if preflight:
        pa.preflight_pool_accounts(ACCOUNTS, POOL_SCRIPT)


def _fetch_and_merge_extraction_chunk(chunk_remote_name: str, account, chunk_dir_local: str, base_model_dir: str,
                                       sim_id_by_job_name: Dict[str, Tuple[int, int, int]]) -> None:
    """
    Fetches a chunk like the offline and the online selection (change
    offline-dataset-simulations, design D7): ONE tar with post_json/ (file per
    simulation and times), markers, logs of the failed ones and run.json. The tar is not
    unpacked: it is read in streaming into the model store, one file and one index
    per attempt (change extraction-compact-storage, D3), and the CPU times go into the
    model CSV as before. run.json and the logs in times/chunk_logs/<chunk>. Then locally
    everything else of the chunk is deleted (payload and downloaded files): in the
    model folder only the data remain. On the HPC the chunk folders are
    deleted when they no longer hold any cell_data that is missing locally (change
    pre-offline-fixes). account: the PoolAccount on which the attempt was submitted.
    """
    store = model_store(base_model_dir)
    local_jobs = os.path.join(chunk_dir_local, "fetched_jobs")
    local_tar = os.path.join(chunk_dir_local, "post_json.tar")
    os.makedirs(local_jobs, exist_ok=True)
    sim_ids = {job: dataset_file_stem(*sid) for job, sid in sim_id_by_job_name.items()}
    cpu_texts: Dict[str, Tuple[str, List[str]]] = {}

    def on_record(job, cell_data, files):
        cpu_texts[job] = (sim_ids[job], [t for n, t in sorted(files.items())
                                         if n.startswith("CPU_time_") and n.endswith(".csv")])

    tar_ok = lpb.download_chunk_tar(lambda remote, local: account.scp_from(remote, local),
                                    f"{account.results}/{chunk_remote_name}/post_json.tar",
                                    local_tar, local_jobs, extract=False)
    name = ostore.free_name(store.store_dir, chunk_remote_name)
    if tar_ok:
        published = ostore.store_from_tar(local_tar, store.store_dir, name, local_jobs,
                                          skip=set(store.where), sim_ids=sim_ids, on_record=on_record)
        os.remove(local_tar)
    else:
        # No tar (job killed before harvest): the completed jobs are anyway
        # in one of the two remote folders, and they contain only the files to keep.
        print(f"[local-pool] {chunk_remote_name}: no post_json.tar, per-file scp")
        for remote_jobs in (f"{account.results}/{chunk_remote_name}/jobs",
                            f"{account.jobs}/{chunk_remote_name}/jobs"):
            account.scp_from(f"{remote_jobs}/*", local_jobs, recursive=True)
        # Also the .err markers and the logs of the failed ones (D1): without them, a failed
        # simulation in a killed chunk would look only like "not started".
        os.makedirs(os.path.join(local_jobs, "markers"), exist_ok=True)
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/markers/*.err",
                         os.path.join(local_jobs, "markers") + "/")
        account.scp_from(f"{account.jobs}/{chunk_remote_name}/failed_logs", local_jobs + "/", recursive=True)
        published = ostore.store_from_dir(local_jobs, store.store_dir, name, skip=set(store.where),
                                          sim_ids=sim_ids, on_record=on_record)
    if published:
        store.add_published(name)
    done = set(published)
    _append_times_rows(base_model_dir, {j: v for j, v in cpu_texts.items() if v[0] in done})
    print(f"[local-pool] chunk {chunk_remote_name} ({account.name}): {len(published)} simulations saved in "
          f"{model_store_dir(base_model_dir)}")

    lpb.keep_chunk_records(local_jobs, os.path.join(_records_root(), chunk_remote_name))
    shutil.rmtree(chunk_dir_local, ignore_errors=True)

    # Remote folders: removed when the HPC no longer holds any cell_data that is missing
    # locally (change pre-offline-fixes, D3-D5; same rule as the offline).
    missing = [job for job, sim_id in sim_id_by_job_name.items()
               if not check_if_featched(*sim_id, base_model_dir)]
    removable, why = lpb.remote_dirs_removable(tar_ok, missing, lambda: account.list_cell_jobs(chunk_remote_name))
    if not removable:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: remote folders NOT deleted.")
        return
    if missing:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: remote folders deleted.")
    account.remove(chunk_remote_name)


def run_chunks_local_pool(chunks: List[ExtractionChunk], poll_interval_seconds: int, poll_hook=None,
                          time_limit=None, time_limit_slow=None, slow_families=(), signal_margin=None) -> bool:
    """A single queue over all models (change dataset-campaign-continuous-queue), with the
    same behaviour as the latest version of the offline. True if there was work to do.

    - Order: that of chunks. A free slot always goes to the first chunk with missing
      simulations and no attempt in flight, even if the earlier blocks are not finished.
    - The slots are filled at the start of the round and right after every chunk collected.
    - Accounts (change two-hpc-accounts-offline): ACCOUNTS (prepare_accounts). Every attempt
      goes to the account with the most free slots and stays there until it is collected.
    - At startup ALL the open attempts in times/chunk_logs are resumed, even of blocks or
      models outside the plan (return to 500 contexts): they are collected and not put back in the queue.
    - SLURM limit: time_limit_slow for the families in slow_families, time_limit for the others;
      signal_margin = walltime warning in seconds. None leaves the values of the script.
    poll_hook: tests only, (records_root, accounts) at every round."""
    if ACCOUNTS is None:
        raise RuntimeError("local-pool extraction without accounts: call prepare_accounts() first")
    sim_params = extraction_sim_params(SAVE_TIME, MAX_LIVE_CELLS)
    # Forced to 1: local_pool_backend.compute_workers() sizes the workers
    # assuming 1 OpenMP thread per simulation (see local_pool_backend.py).
    sim_params.num_threads = 1

    def model_dir(model_tag):
        return os.path.join(base_mount_path, model_tag)

    records_root = _records_root()
    by_name = {a.name: a for a in ACCOUNTS}
    by_prefix = {c.prefix: c for c in chunks}
    if len(by_prefix) != len(chunks):
        raise ValueError("duplicated chunks in the extraction plan")
    in_flight: Dict[str, dict] = {}   # attempt -> record
    for rec in pa.open_submissions(records_root):
        in_flight[rec["attempt"]] = rec
        print(f"[local-pool] resumed {rec['attempt']} (account {rec['account']}, job {rec.get('job_id')}, "
              f"{len(rec['job_names'])} sim) from a previous run"
              f"{'' if rec['prefix'] in by_prefix else ', outside the plan: collect only'}")

    abandoned = lpb.abandoned_simulations(records_root)
    # Only the chunks with something to do are queued: a complete model is not touched (not even the
    # totals row of the times). The order is that of chunks.
    waiting = {c.prefix for c in chunks if _pending_units(c, model_dir(c.model_tag), abandoned)}
    print(f"[local-pool] {len(chunks)} chunks in the plan, {len(waiting)} with simulations to do, "
          f"{len(in_flight)} attempts in flight", flush=True)
    worked = bool(waiting or in_flight)
    if worked and not any(a.cap for a in ACCOUNTS):
        raise RuntimeError("EXTRACTION_HPC: every account has max_chunks 0, nothing can be submitted")
    open_models = {by_prefix[p].model_tag for p in waiting} | {r["model"] for r in in_flight.values()}

    def submit_waiting():
        """Fills the free slots from the start of the queue. The state (abandoned, in flight,
        open attempts per account) is recomputed from the records at every call."""
        abandoned = lpb.abandoned_simulations(records_root)
        busy = {rec["prefix"] for rec in in_flight.values()}
        excluded = set(abandoned).union(*(rec["job_names"] for rec in in_flight.values()))
        counts = pa.open_counts(records_root)
        for chunk in chunks:
            if chunk.prefix not in waiting or chunk.prefix in busy:
                continue
            account = pa.choose_account(ACCOUNTS, counts)
            if account is None:
                break             # no free slot: retry after the next collection
            base_model_dir = model_dir(chunk.model_tag)
            pending = _pending_units(chunk, base_model_dir, excluded)
            if not pending:
                waiting.discard(chunk.prefix)
                continue
            os.makedirs(os.path.join(base_model_dir, "data"), exist_ok=True)
            chunk_dir_local = os.path.join(base_model_dir, "chunks", chunk.label)
            _prepare_extraction_chunk_payload(
                chunk_dir_local, pending,
                ModelParameters(boolean_family=chunk.family, boolean_model=chunk.version), sim_params)
            # Attempt from the counter on disk: never the same name after a restart.
            chunk_remote_name = f"{chunk.prefix}_a{lpb.claim_chunk_attempt(records_root, chunk.prefix)}"
            limit = time_limit_slow if chunk.family in slow_families else time_limit
            print(f"➡️ submitting {chunk_remote_name} ({len(pending)} sim) on {account.name}, "
                  f"limit {limit or 'of the script'}")
            account.ship(chunk_dir_local, chunk_remote_name)
            slurm_job_id = account.submit(POOL_SCRIPT, chunk_remote_name, time_limit=limit,
                                          signal_margin=signal_margin)
            # job_index in the record: a restarted client finds the (condition, context,
            # replicate) of every job in flight.
            in_flight[chunk_remote_name] = pa.write_submission(records_root, chunk_remote_name, {
                "stage": "extraction", "model": chunk.model_tag, "prefix": chunk.prefix, "label": chunk.label,
                "account": account.name, "job_id": slurm_job_id, "job_names": sorted(pending),
                "job_index": {j: list(u[:3]) for j, u in pending.items()},
                "time_limit": limit, "signal_margin": signal_margin, "submitted_at": time.time()})
            counts[account.name] = counts.get(account.name, 0) + 1
            waiting.discard(chunk.prefix)

    def close_finished_models():
        """Totals row of the times when a model has nothing left in the queue or in flight (D7)."""
        still = {by_prefix[p].model_tag for p in waiting} | {r["model"] for r in in_flight.values()}
        for model_tag in sorted(open_models - still):
            open_models.discard(model_tag)
            _update_total_row(_times_csv_path(model_dir(model_tag)))
            try:
                os.rmdir(os.path.join(model_dir(model_tag), "chunks"))   # only the data remain in the model
            except OSError:
                pass
            print(f"🎉 {model_tag}: nothing left in the queue. Data in: {os.path.join(model_dir(model_tag), 'data')}")

    while waiting or in_flight:
        submit_waiting()
        close_finished_models()

        if poll_hook is not None:
            poll_hook(records_root, ACCOUNTS)
        if not in_flight:
            if not waiting:
                break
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
                # OOM): it must be collected and resubmitted, not awaited forever.
                # alive may return None (squeue unreachable):
                # in that case nothing is concluded and it is retried at the next round.
                alive = account.alive(meta.get("job_id"))
                if alive is False:
                    reason = "sparito da squeue senza marker"
                elif alive is None and (time.time() - meta["submitted_at"]) > STALE_MINUTES * 60:
                    reason = f"nessun marker e nessuna risposta da squeue da {STALE_MINUTES} minuti"

            if reason is None:
                print(f"⏳ {chunk_remote_name} ({account.name}) still running...")
                continue

            print(f"📥 {chunk_remote_name} ({account.name}) to fetch: {reason}")
            t0 = time.time()
            base_model_dir = model_dir(meta["model"])
            _fetch_and_merge_extraction_chunk(
                chunk_remote_name, account, os.path.join(base_model_dir, "chunks", meta["label"]), base_model_dir,
                {j: tuple(v) for j, v in meta["job_index"].items()})
            pa.close_submission(records_root, chunk_remote_name, reason)
            del in_flight[chunk_remote_name]
            print(f"[local-pool] {chunk_remote_name}: collected in {time.time() - t0:.0f} s", flush=True)
            # Back in the queue, at its place in the order: submit_waiting recomputes what is missing
            # and resubmits only that, or removes it if nothing is missing.
            if meta["prefix"] in by_prefix:
                waiting.add(meta["prefix"])
            # The slot just freed is filled before the next download.
            submit_waiting()

    # The abandoned ones (D3 of offline-dataset-failures-cell-cap): list and error at the end of the invocation.
    close_finished_models()
    abandoned = lpb.abandoned_simulations(records_root)
    for chunk in chunks if abandoned else ():
        for job in _pending_units(chunk, model_dir(chunk.model_tag)):
            if job in abandoned:
                ABANDONED.append((chunk.model_tag, job, abandoned[job]["attempts"], abandoned[job]["reason"]))
    return worked


def run_for_one_model_local_pool(boolean_family: str, boolean_model: str, model_id: Optional[str],
                                  poll_interval_seconds: int, work_units, label: str) -> bool:
    """Only for reuse_test.py: a few chosen units of one model, in a single chunk, on the
    same path as the campaign (payload, worker, postprocess, merge)."""
    return run_chunks_local_pool(
        [ExtractionChunk(boolean_family, boolean_model, model_id, label, list(work_units))], poll_interval_seconds)


def main_local_pool(poll_interval_seconds: int, **limits) -> bool:
    """True if at least one model had simulations to do."""
    contexts = planned_contexts(GRID_SEED, SUBSAMPLE_SEED, N_OFFLINE, GRID_SIZE, CONTEXT_NUMBERS)
    return run_chunks_local_pool(build_chunks(MODELS, contexts, N_REPLICATES), poll_interval_seconds, **limits)


def _slurm_time(value: str) -> str:
    """SLURM limit "HH:MM:SS" (argparse type), at most 24:00:00; as in the offline."""
    m = re.fullmatch(r"(\d{1,2}):([0-5]\d):([0-5]\d)", str(value).strip())
    if not m or not (0 < int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) <= 24 * 3600):
        raise argparse.ArgumentTypeError(f"time limit must be \"HH:MM:SS\", > 0 and <= 24:00:00, got {value!r}")
    return str(value).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data extraction HPC")
    parser.add_argument("--remote-user", default="rsmeriglio", help="HPC username")
    parser.add_argument("--remote-host", default="hpc-legionlogin.polito.it", help="HPC hostname")
    parser.add_argument("--remote-base", default="", help="HPC base dir (default: /home/USER/masera/meta_model_rick)")
    parser.add_argument("--remote-results", default="", help="HPC results dir (default: REMOTE_BASE/results)")
    parser.add_argument("--run-script", default="", help="HPC run script path (default: REMOTE_BASE/run_job.sh)")
    parser.add_argument("--grid-size", type=int, default=2000,
                        help="Grid rows (2000): needed to build the single numbering, "
                             "not to decide how many contexts to simulate (--number-of-contexts)")
    parser.add_argument("--number-of-contexts", type=int, required=True,
                        help="extraction_number_of_contexts: block of contexts of the dataset, one of "
                             "500, 1000, 1500, 2000 (the first N of the single numbering)")
    parser.add_argument("--subsample-seed", type=int, required=True,
                        help="SAMPLING_SEED: needed to rebuild the single numbering (contexts 1-215 = offline)")
    parser.add_argument("--n-offline", type=int, required=True,
                        help="sampling_number_of_contexts (215): how many contexts the numbering puts first")
    parser.add_argument("--initial-conditions", required=True,
                        help="initial_conditions.json: the 5 shared initial conditions")
    parser.add_argument("--selected-models", required=True,
                        help="model_selection.json: the models selected for the dataset "
                             "(reference_model, variant_ID, model_ID)")
    parser.add_argument("--test-contexts", default=None,
                        help="TEST ONLY (task 8.1): comma-separated context numbers instead of "
                             "1..N. Off by default.")
    parser.add_argument("--grid-seed", type=int, required=True,
                        help="SINGLE seed shared by all models for the covering array (R3.5.a rebuttal, reviewer 3): "
                             "same value for every model, so the contexts are identical on all 60 (paired comparisons)")
    parser.add_argument("--replicates", type=int, default=3,
                        help="R3.5.a rebuttal (reviewer 3): stochastic replicates per context (different random_seed, "
                             "same combo), to estimate the variability due to the simulator. It does not change the number "
                             "of distinct contexts: the total per model is 5 conditions x number-of-contexts x replicates.")
    parser.add_argument("--max-concurrent", type=int, default=100, help="Max parallel jobs")
    parser.add_argument("--save-time", type=int, default=60, help="Save interval (min) written in XML")
    parser.add_argument("--max-live-cells", type=int, required=True,
                        help="Cap on LIVE cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS, 20000): "
                             "change offline-dataset-failures-cell-cap")
    parser.add_argument("--max-retries", type=int, default=1, help="Max retries for failed job")
    parser.add_argument("--stale-minutes", type=int, default=1500, help="Minutes without marker -> stale")
    parser.add_argument("--base-mount-path", default="/mnt", help="Local mount path for results")
    parser.add_argument("--input-pool", help="Where to find boolean models")
    parser.add_argument("--model-files-root", default=None,
                        help="Released dataset folder that receives <family>/<version>.bnd|.cfg "
                             "(default: --base-mount-path)")
    parser.add_argument("--times-dir", help="Directory to store times")
    parser.add_argument("--backend", choices=["remote-per-job", "local-pool"], default="local-pool",
                        help="local-pool (default): one SLURM job per model and block of 500 contexts, each runs its "
                             "simulations with a pool of local workers on a whole node (tubulomodel "
                             "Morris/Sobol style). remote-per-job: one SLURM job per simulation -- selectable "
                             "explicitly if the dedicated sbatch for local-pool is not yet ready on the HPC.")
    parser.add_argument("--time-limit", type=_slurm_time, default=None,
                        help="--backend local-pool only: SLURM limit (HH:MM:SS) of the chunks. Absent: that of the script")
    parser.add_argument("--time-limit-slow", type=_slurm_time, default=None,
                        help="--backend local-pool only: SLURM limit of the chunks of the families in --slow-families")
    parser.add_argument("--slow-families", default="",
                        help="--backend local-pool only: slow families, comma-separated")
    parser.add_argument("--signal-margin", type=int, default=None,
                        help="--backend local-pool only: walltime warning in seconds (sbatch --signal=B:TERM@<s>)")
    parser.add_argument("--pool-script-name", default="extraction_pool_job.sh",
                        help="--backend local-pool only: remote sbatch script for a chunk")
    parser.add_argument("--accounts", default=None,
                        help="--backend local-pool only (mandatory): JSON of the EXTRACTION_HPC block of the "
                             "config plus remote_url of the default account (change two-hpc-accounts-offline). "
                             "Each account uses <remote_base>/jobs, /results and /logs.")
    parser.add_argument("--no-preflight", action="store_true",
                        help="TEST ONLY: skips the startup check of the accounts")
    parser.add_argument("--poll-interval", type=int, default=30,
                        help="--backend local-pool only: seconds between one poll and the next of the running chunks")
    parser.add_argument("--done-file", default=None,
                        help="Completion marker (the only Snakemake output of the rule, change "
                             "offline-dataset-failures-cell-cap D7): written last, only if no "
                             "missing or abandoned simulation remains")

    args = parser.parse_args()
    if args.backend == "local-pool":
        if not args.accounts:
            parser.error("--accounts (the EXTRACTION_HPC block of config.yaml, as JSON) is required "
                         "when --backend local-pool is set")
        try:
            pa.parse_accounts(args.accounts, "EXTRACTION_HPC")
        except ValueError as e:
            parser.error(str(e))

    # Apply arguments to global configs
    remote_user = args.remote_user
    remote_host = args.remote_host
    remote_base = args.remote_base or f"/home/{remote_user}/masera/meta_model_rick"
    remote_results_path = args.remote_results or f"{remote_base}/results"
    run_script = args.run_script or f"{remote_base}/run_job.sh"

    GRID_SIZE = args.grid_size
    GRID_SEED = args.grid_seed
    N_REPLICATES = args.replicates
    MAX_CONCURRENT = args.max_concurrent
    SAVE_TIME = args.save_time
    MAX_LIVE_CELLS = args.max_live_cells
    MAX_RETRIES = args.max_retries
    STALE_MINUTES = args.stale_minutes
    base_mount_path = args.base_mount_path
    model_files_root = args.model_files_root
    N_CONTEXTS = validate_number_of_contexts(args.number_of_contexts)
    SUBSAMPLE_SEED = args.subsample_seed
    N_OFFLINE = args.n_offline
    CONTEXT_NUMBERS = (list(range(1, N_CONTEXTS + 1)) if args.test_contexts is None
                       else [int(x) for x in args.test_contexts.split(",")])
    times_dir = args.times_dir

    input_directory = args.input_pool
    
    print(
        "Running data extraction from input directory: ", input_directory,
        "\nStoring results in: ", base_mount_path
    )

    print(f"""
    === CONFIGURATION ===
    remote_user: {remote_user}
    remote_host: {remote_host}
    remote_base: {remote_base}
    remote_results_path: {remote_results_path}
    run_script: {run_script}

    GRID_SIZE: {GRID_SIZE} (numbering) | planned contexts: {len(CONTEXT_NUMBERS)} (N_CONTEXTS {N_CONTEXTS}{", TEST " + args.test_contexts if args.test_contexts else ""})
    N_REPLICATES: {N_REPLICATES} (total simulations/model: {N_INITIAL_CONDITIONS} x {len(CONTEXT_NUMBERS)} x {N_REPLICATES} = {N_INITIAL_CONDITIONS * len(CONTEXT_NUMBERS) * N_REPLICATES})
    MAX_CONCURRENT: {MAX_CONCURRENT}
    SAVE_TIME: {SAVE_TIME}
    MAX_RETRIES: {MAX_RETRIES}
    STALE_MINUTES: {STALE_MINUTES}

    base_mount_path: {base_mount_path}
    initial_conditions: {args.initial_conditions}
    selected_models: {args.selected_models}
    times_dir: {times_dir}
    input_directory: {input_directory}
    ======================

    Starting in 60 seconds
""")

    time.sleep(60)
    log_coverage_parameters()
    load_models_and_conditions(input_directory, args.selected_models, args.initial_conditions)

    # We keep a small global wall/CPU time for the orchestrator itself (not used in per-model CSVs)
    start = time.time()
    worked = True
    if args.backend == "local-pool":
        prepare_accounts(args.accounts, args.pool_script_name, preflight=not args.no_preflight)
        worked = main_local_pool(args.poll_interval, time_limit=args.time_limit,
                                 time_limit_slow=args.time_limit_slow or args.time_limit,
                                 slow_families=tuple(f.strip() for f in args.slow_families.split(",") if f.strip()),
                                 signal_margin=args.signal_margin)
    else:
        main()
    total = time.time() - start

    # Orchestrator timings (optional; not requested in per-model CSVs)
    print(f"\n=== ALL DONE in {total} seconds ===")
    if worked:   # a launch with nothing to do does not overwrite the time of the real launch
        os.makedirs(times_dir, exist_ok=True)
        with open(os.path.join(times_dir, "data_extraction_effective_time.txt"), "w", encoding="utf-8") as f:
            f.write(f"Total wall time: {total:.2f} seconds\n")

    # End (D3, D7): with abandoned simulations, list and error, no marker.
    abandoned_csv = os.path.join(times_dir, "abandoned_simulations.csv")
    if ABANDONED:
        lpb.write_abandoned_csv(abandoned_csv, ABANDONED)
        print(f"ERROR: {len(ABANDONED)} simulations abandoned after {lpb.MAX_CHUNK_FAILURES} failed chunks "
              f"(list in {abandoned_csv}):")
        for model_tag, job, n, reason in ABANDONED[:50]:
            print(f"  {job}: {reason}")
        sys.exit(1)
    if os.path.exists(abandoned_csv):
        os.remove(abandoned_csv)     # list of a previous run, now outdated
    if args.done_file:
        lpb.write_done_file(args.done_file, {"stage": "extraction", "n_contexts": len(CONTEXT_NUMBERS),
                                             "models": len(MODELS), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
