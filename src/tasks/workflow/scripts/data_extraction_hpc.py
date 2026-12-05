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
# R3.5.a rebuttal (reviewer 3): un UNICO seed condiviso da tutti i modelli,
# non piu' uno diverso per modello -- il reviewer chiede esplicitamente
# "a shared core set of contexts applied to all 60 models" per avere
# confronti modello-modello appaiati sullo stesso contesto, non un covering
# array diverso (seppur valido) per ciascuno.
GRID_SEED       = None
# R3.5.a rebuttal (reviewer 3): numero di repliche stocastiche per contesto,
# per stimare la variabilita' dovuta al simulatore (PhysiCell e' deterministico
# a parita' di random_seed -- vedi _apply_xml_settings in data_extraction_physiboss.py).
# Il totale di simulazioni per modello e' 5 condizioni x N_CONTEXTS x N_REPLICATES
# (change offline-dataset-simulations).
N_REPLICATES    = None
MAX_CONCURRENT  = None
SAVE_TIME       = None
MAX_RETRIES     = None
STALE_MINUTES   = None
base_mount_path = None
times_dir = None
# Simulazioni abbandonate in questa invocazione, su tutti i modelli: (modello, job,
# chunk falliti, motivo). Change offline-dataset-failures-cell-cap, D3.
ABANDONED: List[Tuple[str, str, int, str]] = []
MAX_LIVE_CELLS: Optional[int] = None   # --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)
# Change offline-dataset-simulations: blocchi di contesti ammessi (design D4) e
# numerazione unica (design D3). GRID_SIZE resta 2000 per costruire la griglia;
# se ne pianificano solo i primi N_CONTEXTS.
ALLOWED_NUMBER_OF_CONTEXTS = (500, 1000, 1500, 2000)
N_CONTEXTS      = None
SUBSAMPLE_SEED  = None
N_OFFLINE       = None
CONTEXT_NUMBERS: List[int] = []     # i numeri pianificati: 1..N_CONTEXTS (o, solo nei test, una lista)


# ==================== LISTA MODELLI E CONDIZIONI INIZIALI ====================
# I modelli da simulare sono i selezionati di model_selection.json (scritto dalla
# selezione nel notebook: reference_model, variant_ID, model_ID). Le popolazioni
# iniziali sono le 5 condizioni condivise di initial_conditions.json, per numero:
# niente piu' posizione per modello e niente ripiego senza seed.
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
    """(reference_model, variant_ID, model_ID) dei modelli selezionati, nell'ordine
    del file. La stessa lista la leggono conversione e manifest."""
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
        destination_dir = os.path.join(base_mount_path, family)
        os.makedirs(destination_dir, exist_ok=True)
        import filecmp
        for ext in ("bnd", "cfg"):
            src = os.path.join(original_path, f"{version}.{ext}")
            dst = os.path.join(destination_dir, f"{version}.{ext}")
            # Solo se manca o e' diverso: una seconda esecuzione non tocca il dataset.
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
    # Facoltativo ma consigliato: multiplex per ridurre handshake
    # "-o", "ControlMaster=auto",
    # "-o", "ControlPersist=60s",
    # "-o", "ControlPath=~/.ssh/ctl-%r@%h:%p",
]

# ==================== SIM PARAMS ====================
# I parametri di simulazione condivisi con le altre fasi NON hanno default qui:
# vengono copiati da SimulationParameters.get_defaults() da extraction_sim_params()
# (change diffusion-dt-1-threshold-20, spec network-update-regime). Prima questa
# dataclass ne teneva una copia sua, rimasta a dt_diffusion 0.256 e
# intracellular_dt/scaling 10/10 mentre le altre fasi erano passate a 120/1
# (decisione del 2026-09-15): l'estrazione girava in un regime diverso.
SHARED_SIM_FIELDS = ("max_time", "domain_size", "dt_diffusion", "dt_mechanics", "dt_phenotype",
                     "diffusion_coefficient", "speed", "intracellular_dt", "scaling")


# SimParams sta in data_extraction_physiboss.py, che usa solo la libreria standard:
# il worker sul nodo gira con il python3 di sistema (senza numpy) e per fare
# l'unpickle del payload deve importare il modulo della classe. Qui importava
# doe_covering_array, cioe' numpy: verificato, l'unpickle falliva senza numpy.
from data_extraction_physiboss import SimParams


def extraction_sim_params(save_time, max_live_cells=None):
    """SimParams dell'estrazione: i campi condivisi da SimulationParameters.get_defaults().

    L'import e' qui dentro, non in cima al modulo: questa funzione gira solo sul
    client; un'istanza unpickled sul nodo porta gia' i suoi valori."""
    from simulation_model_protocol import SimulationParameters
    d = SimulationParameters.get_defaults()
    # SimParams viene da data_extraction_physiboss, quindi il pickle la registra
    # con quel modulo anche quando questo file gira come __main__.
    # Tetto sulle sole vive al valore del config, come l'offline (change
    # offline-dataset-failures-cell-cap): stesso XML, lo richiede il test di riuso.
    if max_live_cells is None:
        raise SystemExit("max_live_cells mancante: --max-live-cells (OFFLINE_EXTRACTION_MAX_LIVE_CELLS)")
    return SimParams(**{f: getattr(d, f) for f in SHARED_SIM_FIELDS}, save_time=save_time,
                     cell_cap_live_only=True, max_live_cells=int(max_live_cells))


# ==================== GRID ====================
# Le righe della griglia hanno periodo e durata come FRAZIONI, come i 48 protocolli
# online (change unify-context-ranges); i minuti per il simulatore vengono da
# _row_minutes / simulation_model_protocol.stimulation_minutes.
# I contesti vengono dalla numerazione unica, doe_covering_array.numbered_contexts
# (condivisa con offline_sampling.py): 1-215 i contesti dell'offline, 216-2000 le
# altre righe della griglia. Si pianificano i primi N_CONTEXTS (blocchi da 500).

# ==================== HPC STATUS HELPERS ====================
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

# Scrittura dei tempi condivisa con la conversione (dataset_times.py, change
# pre-offline-fixes D6-D7): stesse colonne, nessun sim_id scritto due volte.
def _parse_cpu_time_csv(csv_path: str) -> Dict[str, Optional[str]]:
    return dataset_times.parse_cpu_time_csv(csv_path)


def _append_times_row(times_csv: str, row: Dict[str, Optional[str]]) -> None:
    dataset_times.append_times_row(times_csv, row)


def _update_total_row(times_csv: str) -> None:
    dataset_times.update_total_row(times_csv)

# ==================== FETCH (JSON + TEMPI) ====================
def dataset_file_stem(condition: int, context_id: int, replicate: int) -> str:
    """Nome dei file di una simulazione: condizione, contesto, replica (design D4)."""
    return f"{condition}_{context_id}_{replicate}"


# ==================== STORE DEL MODELLO ====================
# Change extraction-compact-storage: le simulazioni di un modello stanno in
# <modello>/data/store/, un file compatto e un indice per tentativo di chunk, con
# lo stesso modulo dell'offline e la chiave sim_id = <condizione>_<contesto>_<replica>
# (D1, D2). Niente piu' cell_data/, input_parameters/, run_info/ per simulazione:
# si scrivono solo all'export della release (export_dataset_files.py, D8).
_MODEL_STORES: Dict[str, "ostore.OfflineStore"] = {}
_STAGED: Dict[str, Dict[str, str]] = {}
STAGING_MAP = "sim_ids.tsv"


def model_store_dir(base_model_dir: str) -> str:
    return ostore.dataset_store_dir(base_model_dir)


def model_store(base_model_dir: str) -> "ostore.OfflineStore":
    """Lo store del modello (indici letti una volta per processo, poi aggiornati a ogni
    tentativo salvato con add_published)."""
    key = os.path.abspath(base_model_dir)
    if key not in _MODEL_STORES:
        _MODEL_STORES[key] = ostore.OfflineStore(model_store_dir(key), key="sim_id")
    return _MODEL_STORES[key]


def staging_dir(base_model_dir: str) -> str:
    """Solo backend remote-per-job (D6): i job scaricati uno a uno aspettano qui, una
    cartella per job, e a fine modello entrano nello store in un file solo."""
    return os.path.join(base_model_dir, "data", "staging")


def _staged(base_model_dir: str) -> Dict[str, str]:
    """{sim_id: job} dei job in attesa nello staging (letto una volta, poi aggiornato)."""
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
    """Porta nello store i job dello staging (D6) e svuota lo staging. Ritorna quanti."""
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
    """True se questa (condizione, contesto, replica) e' gia' nel dataset: nell'indice
    dello store del modello (D4), o in attesa nello staging del backend per-job (D6).

    Copre sia le simulazioni prodotte da una run precedente di questa fase, sia
    quelle riusate dal filtraggio e convertite da convert_sampling_to_dataset.py:
    hanno lo stesso sim_id, quindi l'estrazione salta da sola i contesti gia'
    coperti senza doverne tenere una lista a parte.
    """
    stem = dataset_file_stem(condition, context_id, replicate)
    return model_store(base_model_dir).has(stem) or stem in _staged(base_model_dir)


def _append_times_rows(base_model_dir: str, cpu_texts: Dict[str, Tuple[str, List[str]]]) -> None:
    """Righe dei tempi, come prima, dal testo dei CPU_time_*.csv. cpu_texts:
    {job: (sim_id, [testi])}."""
    times_csv_path = _times_csv_path(base_model_dir)
    for job, (stem, texts) in sorted(cpu_texts.items()):
        for text in texts:
            _append_times_row(times_csv_path, {"job_name": job, "sim_id": stem,
                                               **dataset_times.parse_cpu_time_text(text)})

def fetch_jsons(job_name: str, sim_id: Tuple[int, int, int], base_model_dir: str) -> None:
    """
    Download ONLY postprocessed JSONs (and CPU time CSV), then clean remote.
    Il post_json va nello staging del modello e, a fine modello, nello store con
    sim_id = (condition, context_id, replicate) (change extraction-compact-storage, D6).
    I tempi CPU vanno nel CSV del modello.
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
    Solo backend remote-per-job (fetch_jsons): mette il post_json scaricato di un job
    nello staging del modello e registra i suoi tempi CPU. A fine modello
    flush_staging() lo porta nello store (change extraction-compact-storage, D6).
    Il backend local-pool non passa di qui: legge il tar del chunk direttamente
    nello store (_fetch_and_merge_extraction_chunk).
    """
    stem = dataset_file_stem(*sim_id)
    if not os.path.isfile(os.path.join(local_post_json_dir, ostore.cell_data_name(job_name))):
        return   # fallita: niente da salvare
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

# ==================== UNITA' DI LAVORO ====================
# Una simulazione e' indirizzata da (condizione, contesto, replica), design D4:
# condizione 1..5, contesto dalla numerazione unica (1..N_CONTEXTS), replica
# 1..N_REPLICATES. La condizione viene prima: e' la divisione a monte del contesto.
WORK_UNITS: List[Tuple[int, int, int, Tuple[float, float, float, float, float, float]]] = []
_FIELDS = ("tp", "td", "xmin", "xmax", "ymin", "ymax")


def planned_contexts(grid_seed: int, subsample_seed: int, n_offline: int, grid_size: int,
                     context_numbers: List[int]):
    """{numero: combo} dei contesti pianificati, dalla numerazione unica."""
    numbered = {c["number"]: tuple(c[f] for f in _FIELDS)
                for c in numbered_contexts(grid_seed, subsample_seed, n_offline=n_offline, grid_size=grid_size)}
    return {n: numbered[n] for n in context_numbers}


def build_work_units(contexts_by_number, n_replicates, n_conditions: int = N_INITIAL_CONDITIONS):
    """(condition, context_id, replicate, combo) per ogni simulazione, tutto 1-based."""
    return [
        (k, context_id, r + 1, combo)
        for k in range(1, n_conditions + 1)
        for context_id, combo in contexts_by_number.items()
        for r in range(n_replicates)
    ]


def _row_minutes(tp: float, td: float, sim_params: SimParams) -> Tuple[float, float]:
    """(periodo, durata) in minuti di una riga della griglia, che ha le frazioni dei 48
    protocolli online (change unify-context-ranges): stessa regola, stimulation_minutes.
    Import qui dentro per lo stesso motivo di extraction_sim_params: gira solo sul client."""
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
    # random_seed 0-based: e' il seed di PhysiCell, non il numero di replica
    # rilasciato. Le tre repliche di un contesto restano seed 0, 1, 2 come nel
    # filtraggio, cosi' le run riusate e quelle nuove sono confrontabili.
    Physiboss.run_remote_wt_settings(model, protocol, job_name, sim_params,
                                     remote_user, remote_host, remote_base, run_script, base_mount_path,
                                     random_seed=replicate - 1)
    return (job_name, (condition, context_id, replicate))

# ==================== RUN (CODA DINAMICA + FAULT TOLERANCE) ====================
def run_for_one_model(boolean_family: str, boolean_model: str, model_id: Optional[str] = None) -> None:
    print(f"\n=== MODEL: {boolean_family}/{boolean_model} ===")
    model = ModelParameters(boolean_family=boolean_family, boolean_model=boolean_model)

    model_tag = f"{boolean_family}_{boolean_model}" if model_id is None else f"{boolean_family}_{boolean_model}_{model_id}"
    base_model_dir = os.path.join(base_mount_path, model_tag)
    data_dir = os.path.join(base_model_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    # Job rimasti nello staging da un'esecuzione interrotta: nello store prima di ripartire.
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

    # Fine modello: i job scaricati uno a uno entrano nello store (D6).
    n_staged = flush_staging(base_model_dir)
    print(f"store: {n_staged} simulazioni salvate in {model_store_dir(base_model_dir)}")
    # After finishing this model: recompute TOTAL row in the per-model CSV
    _update_total_row(_times_csv_path(base_model_dir))

    print(f"🎉 Completed {boolean_family}/{boolean_model}. Data in: {data_dir}")

def main():
    for fam, mod, model_id in reversed(MODELS):
        run_for_one_model(fam, mod, model_id)


# ==================== BACKEND local-pool (chunked SLURM + pool locale) ====================

def _extraction_job_name(model_tag: str, condition: int, context_id: int, combo, replicate: int) -> str:
    """Il job porta condizione, contesto e replica, non un indice piatto (stesso schema in entrambi i backend)."""
    tp, td = combo[0], combo[1]
    return f"{model_tag}_sim_{condition}_{context_id}_{replicate}_TP{tp}_TD{td}"


def _stage_extraction_model_pool(model: ModelParameters, staging_dir: str) -> None:
    """Copia SOLO il .bnd/.cfg del modello di questo run in staging_dir (layout {family}/{version}.bnd|.cfg), da spedire con ogni chunk."""
    family, version = model.boolean_family, model.boolean_model
    os.makedirs(os.path.join(staging_dir, family), exist_ok=True)
    for ext in ("bnd", "cfg"):
        src = os.path.join(base_mount_path, family, f"{version}.{ext}")
        dst = os.path.join(staging_dir, family, f"{version}.{ext}")
        shutil.copyfile(src, dst)


def _chunk_ranges(n_tasks: int, chunk_total: int):
    chunk_total = max(1, min(chunk_total, max(n_tasks, 1)))
    base, rem = divmod(n_tasks, chunk_total)
    ranges = []
    start = 0
    for c in range(chunk_total):
        size = base + (1 if c < rem else 0)
        ranges.append((start, start + size))
        start += size
    return ranges


def _pending_extraction_sim_indices(base_model_dir: str, task_range, model_tag: Optional[str] = None,
                                     abandoned=None) -> List[int]:
    """Le unita' di lavoro del range ancora senza cell_data: estendere il blocco
    da 500 a 1000 pianifica solo i contesti nuovi, il resto e' gia' presente.
    Con model_tag e abandoned esclude le simulazioni abbandonate (D2)."""
    out = []
    for sim_idx in range(*task_range):
        condition, context_id, replicate, combo = WORK_UNITS[sim_idx]
        if check_if_featched(condition, context_id, replicate, base_model_dir):
            continue
        if abandoned and _extraction_job_name(model_tag, condition, context_id, combo, replicate) in abandoned:
            continue
        out.append(sim_idx)
    return out


def _records_root() -> str:
    """Record dei chunk sul client (run.json, failed_logs/, markers/*.err), da cui si
    contano i fallimenti di ogni simulazione (D2). I nomi dei job portano il modello."""
    return os.path.join(times_dir, "chunk_logs")


def _prepare_extraction_chunk_payload(chunk_dir_local: str, sim_indices: List[int],
                                       model: ModelParameters, model_id: Optional[str], model_tag: str,
                                       sim_params: SimParams) -> None:
    os.makedirs(chunk_dir_local, exist_ok=True)
    model_pool_dir = os.path.join(chunk_dir_local, "model_pool")
    if os.path.exists(model_pool_dir):
        shutil.rmtree(model_pool_dir)
    _stage_extraction_model_pool(model, model_pool_dir)

    tasks = []
    for sim_idx in sim_indices:
        condition, context_id, replicate, combo = WORK_UNITS[sim_idx]
        replicate_idx = replicate - 1   # seed PhysiCell, 0-based
        tp, td, xmin, xmax, ymin, ymax = combo
        init_pos = get_initial_condition(CONDITIONS, condition)
        period_min, duration_min = _row_minutes(tp, td, sim_params)
        protocol = Protocols(
            treatment_duration=duration_min, treatment_period=period_min,
            xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
            initial_positions=init_pos,
        )
        # Il nome del job DEVE essere costruito da (condizione, contesto, replica), gli stessi
        # con cui run_for_one_model_local_pool costruisce sim_id_by_job_name: e' la
        # sola chiave che lega la cartella jobs/<job_name> prodotta dal worker sull'HPC
        # alla simulazione da cui viene. Con l'indice piatto le due mappe non
        # combaciavano e il merge scartava ogni job.
        job_name = _extraction_job_name(model_tag, condition, context_id, combo, replicate)
        tasks.append((job_name, model, protocol, sim_params, replicate_idx))

    with open(os.path.join(chunk_dir_local, "tasks.pickle"), "wb") as f:
        # protocol=4 e non il default: il payload viene scritto dal python del
        # driver e riletto dal python3 DI SISTEMA del nodo, che puo' essere piu'
        # vecchio. Il protocollo 4 e' leggibile da qualunque Python 3.4+.
        pickle.dump(tasks, f, protocol=4)


# Un chunk ucciso di brutto (SIGKILL, crash del nodo, OOM) non scrive nessun
# marker: il trap di extraction_pool_job.sh non gira. Senza questo controllo il
# poll resterebbe su "ancora in esecuzione" per sempre. squeue e' la verita':
# se il job non e' piu' in coda e nessun marker e' comparso, e' morto.
SLURM_GRACE_SECONDS = 180   # squeue puo' non vederlo subito dopo sbatch


def _parse_slurm_job_id(sbatch_output: str) -> Optional[str]:
    m = re.search(r"Submitted batch job (\d+)", sbatch_output)
    return m.group(1) if m else None


# Account HPC del local-pool (change two-hpc-accounts-offline): lista di
# pool_accounts.PoolAccount del blocco EXTRACTION_HPC, default per primo. La
# imposta prepare_accounts() (main, reuse_test.py) prima del primo modello.
ACCOUNTS: Optional[list] = None
POOL_SCRIPT: Optional[str] = None


def prepare_accounts(accounts, pool_script_name: str, preflight: bool = True) -> None:
    """Account del local-pool per questa invocazione: record aperti solo su account
    configurati, poi il controllo all'avvio di ogni account (D3, D5). Una volta sola,
    prima di qualunque sottomissione."""
    global ACCOUNTS, POOL_SCRIPT
    ACCOUNTS = pa.parse_accounts(accounts, "EXTRACTION_HPC") if not isinstance(accounts, list) else accounts
    POOL_SCRIPT = pool_script_name
    pa.check_open_accounts(_records_root(), ACCOUNTS)
    if preflight:
        pa.preflight_pool_accounts(ACCOUNTS, POOL_SCRIPT)


def _fetch_and_merge_extraction_chunk(chunk_remote_name: str, account, chunk_dir_local: str, base_model_dir: str,
                                       sim_id_by_job_name: Dict[str, Tuple[int, int, int]]) -> None:
    """
    Recupera un chunk come l'offline e la selezione online (change
    offline-dataset-simulations, design D7): UN tar con post_json/ (file per
    simulazione e tempi), marker, log delle fallite e run.json. Il tar non si
    scompatta: si legge in streaming nello store del modello, un file e un indice
    per tentativo (change extraction-compact-storage, D3), e i tempi CPU vanno nel
    CSV del modello come prima. run.json e i log in times/chunk_logs/<chunk>. Poi in
    locale si cancella tutto il resto del chunk (payload e file scaricati): nella
    cartella del modello restano solo i dati. Sull'HPC le cartelle del chunk si
    cancellano quando non hanno piu' nessun cell_data che manchi in locale (change
    pre-offline-fixes). account: il PoolAccount su cui il tentativo e' stato sottomesso.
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
        # Niente tar (job ucciso prima di harvest): i job completati sono comunque
        # in una delle due cartelle remote, e contengono solo i file da trattenere.
        print(f"[local-pool] {chunk_remote_name}: nessun post_json.tar, scp per-file")
        for remote_jobs in (f"{account.results}/{chunk_remote_name}/jobs",
                            f"{account.jobs}/{chunk_remote_name}/jobs"):
            account.scp_from(f"{remote_jobs}/*", local_jobs, recursive=True)
        # Anche i marker .err e i log delle fallite (D1): senza, una simulazione
        # fallita in un chunk ucciso sembrerebbe solo "non partita".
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
    print(f"[local-pool] chunk {chunk_remote_name} ({account.name}): {len(published)} simulazioni salvate in "
          f"{model_store_dir(base_model_dir)}")

    lpb.keep_chunk_records(local_jobs, os.path.join(_records_root(), chunk_remote_name))
    shutil.rmtree(chunk_dir_local, ignore_errors=True)

    # Cartelle remote: via quando l'HPC non ha piu' nessun cell_data che manchi in
    # locale (change pre-offline-fixes, D3-D5; stessa regola dell'offline).
    missing = [job for job, sim_id in sim_id_by_job_name.items()
               if not check_if_featched(*sim_id, base_model_dir)]
    removable, why = lpb.remote_dirs_removable(tar_ok, missing, lambda: account.list_cell_jobs(chunk_remote_name))
    if not removable:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: cartelle remote NON cancellate.")
        return
    if missing:
        print(f"[local-pool] chunk {chunk_remote_name}: {why}: cartelle remote cancellate.")
    account.remove(chunk_remote_name)


def run_for_one_model_local_pool(boolean_family: str, boolean_model: str, model_id: Optional[str],
                                  chunk_total: int, pool_script_name: str, poll_interval_seconds: int,
                                  work_units=None, poll_hook=None) -> None:
    """work_units: solo per reuse_test.py, che rifa' poche unita' scelte invece del
    piano intero (stesso percorso: payload, worker, postprocess, merge).

    Account (change two-hpc-accounts-offline): ACCOUNTS (prepare_accounts). Ogni
    tentativo va sull'account con piu' posti liberi e resta li' finche' non e'
    raccolto; i record times/chunk_logs/<tentativo>/submitted.json, di tutti i
    modelli, contano per i tetti e permettono di riprendere i tentativi in volo
    dopo un riavvio. poll_hook: solo test, (records_root, accounts) a ogni giro."""
    if ACCOUNTS is None:
        raise RuntimeError("local-pool extraction without accounts: call prepare_accounts() first")
    print(f"\n=== MODEL (local-pool): {boolean_family}/{boolean_model} ===")
    model = ModelParameters(boolean_family=boolean_family, boolean_model=boolean_model)
    model_tag = f"{boolean_family}_{boolean_model}" if model_id is None else f"{boolean_family}_{boolean_model}_{model_id}"
    base_model_dir = os.path.join(base_mount_path, model_tag)
    data_dir = os.path.join(base_model_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    global WORK_UNITS
    WORK_UNITS = (list(work_units) if work_units is not None else
                  build_work_units(planned_contexts(GRID_SEED, SUBSAMPLE_SEED, N_OFFLINE, GRID_SIZE, CONTEXT_NUMBERS),
                                   N_REPLICATES))
    sim_params = extraction_sim_params(SAVE_TIME, MAX_LIVE_CELLS)
    # Forzato a 1: local_pool_backend.compute_workers() dimensiona i worker
    # assumendo 1 thread OpenMP per simulazione (vedi local_pool_backend.py).
    sim_params.num_threads = 1

    records_root = _records_root()
    plan_prefix = f"{model_tag}_extract_chunk_"
    in_flight: Dict[str, dict] = {}   # tentativo -> record
    for rec in pa.open_submissions(records_root, lambda r: r.get("prefix", "").startswith(plan_prefix)):
        in_flight[rec["attempt"]] = rec
        print(f"[local-pool] ripreso {rec['attempt']} (account {rec['account']}, job {rec.get('job_id')}, "
              f"{len(rec['job_names'])} sim) da un'esecuzione precedente")

    ranges = _chunk_ranges(len(WORK_UNITS), chunk_total)
    abandoned = lpb.abandoned_simulations(records_root)
    if not in_flight and not any(_pending_extraction_sim_indices(base_model_dir, r, model_tag, abandoned)
                                 for r in ranges):
        # Niente da simulare: non si crea ne' si riscrive niente (nemmeno la riga
        # dei totali dei tempi, che Snakemake protegge in sola lettura).
        print(f"✅ {boolean_family}/{boolean_model}: tutte le {len(WORK_UNITS)} simulazioni gia' presenti.")
        return False
    if not any(a.cap for a in ACCOUNTS):
        raise RuntimeError("EXTRACTION_HPC: every account has max_chunks 0, nothing can be submitted")
    chunks_root = os.path.join(base_model_dir, "chunks")
    os.makedirs(chunks_root, exist_ok=True)
    by_name = {a.name: a for a in ACCOUNTS}
    pending_chunks = set(range(len(ranges)))

    while pending_chunks or in_flight:
        abandoned = lpb.abandoned_simulations(records_root)
        busy = {rec["chunk_id"] for rec in in_flight.values()}
        flying = {j for rec in in_flight.values() for j in rec["job_names"]}
        counts = pa.open_counts(records_root)
        for chunk_id in sorted(pending_chunks):
            if chunk_id in busy:
                continue          # un tentativo di questo chunk e' ancora in volo
            pending_sim_indices = [
                i for i in _pending_extraction_sim_indices(base_model_dir, ranges[chunk_id], model_tag, abandoned)
                if _extraction_job_name(model_tag, WORK_UNITS[i][0], WORK_UNITS[i][1], WORK_UNITS[i][3],
                                        WORK_UNITS[i][2]) not in flying]
            if not pending_sim_indices:
                pending_chunks.discard(chunk_id)
                continue
            account = pa.choose_account(ACCOUNTS, counts)
            if account is None:
                break             # nessun posto libero: si riprova al prossimo giro
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            _prepare_extraction_chunk_payload(chunk_dir_local, pending_sim_indices,
                                               model, model_id, model_tag, sim_params)
            sim_id_by_job_name = {}
            for sim_idx in pending_sim_indices:
                condition, context_id, replicate, combo = WORK_UNITS[sim_idx]
                job_name = _extraction_job_name(model_tag, condition, context_id, combo, replicate)
                # (condizione, contesto, replica), non l'indice piatto: e' cio' che
                # _process_local_post_json usa per nominare i file finali.
                sim_id_by_job_name[job_name] = (condition, context_id, replicate)
            # Tentativo dal contatore su disco: mai lo stesso nome dopo un riavvio.
            prefix = f"{plan_prefix}{chunk_id}"
            chunk_remote_name = f"{prefix}_a{lpb.claim_chunk_attempt(records_root, prefix)}"
            print(f"➡️ submitting chunk {chunk_id} ({len(pending_sim_indices)} sim) as {chunk_remote_name} "
                  f"on {account.name}")
            account.ship(chunk_dir_local, chunk_remote_name)
            slurm_job_id = account.submit(POOL_SCRIPT, chunk_remote_name)
            # job_index nel record (non piu' in un pickle accanto al payload): un client
            # riavviato ritrova (condizione, contesto, replica) di ogni job in volo.
            in_flight[chunk_remote_name] = pa.write_submission(records_root, chunk_remote_name, {
                "stage": "extraction", "model": model_tag, "prefix": prefix, "chunk_id": chunk_id,
                "account": account.name, "job_id": slurm_job_id, "job_names": sorted(sim_id_by_job_name),
                "job_index": {j: list(v) for j, v in sim_id_by_job_name.items()},
                "submitted_at": time.time()})
            counts[account.name] = counts.get(account.name, 0) + 1
            pending_chunks.discard(chunk_id)

        if poll_hook is not None:
            poll_hook(records_root, ACCOUNTS)
        if not in_flight:
            if not pending_chunks:
                break
            time.sleep(poll_interval_seconds)    # posti presi da tentativi di altri modelli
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
                elif alive is None and (time.time() - meta["submitted_at"]) > STALE_MINUTES * 60:
                    reason = f"nessun marker e nessuna risposta da squeue da {STALE_MINUTES} minuti"

            if reason is None:
                print(f"⏳ {chunk_remote_name} ({account.name}) ancora in esecuzione...")
                continue

            print(f"📥 {chunk_remote_name} ({account.name}) da recuperare: {reason}")
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{meta['chunk_id']}")
            sim_id_by_job_name = {j: tuple(v) for j, v in meta["job_index"].items()}
            _fetch_and_merge_extraction_chunk(chunk_remote_name, account, chunk_dir_local, base_model_dir,
                                              sim_id_by_job_name)
            pa.close_submission(records_root, chunk_remote_name, reason)
            del in_flight[chunk_remote_name]
            # Rimesso fra i pending: al giro dopo _pending_extraction_sim_indices
            # ricalcola cosa manca davvero e risottomette solo quello. Se non
            # manca niente, il chunk viene semplicemente scartato.
            if meta["chunk_id"] < len(ranges):
                pending_chunks.add(meta["chunk_id"])

    # Le abbandonate di questo modello (D3): si va avanti con gli altri modelli,
    # l'elenco e l'errore arrivano alla fine dell'invocazione.
    abandoned = lpb.abandoned_simulations(_records_root())
    for sim_idx in range(len(WORK_UNITS)):
        condition, context_id, replicate, combo = WORK_UNITS[sim_idx]
        job = _extraction_job_name(model_tag, condition, context_id, combo, replicate)
        if job in abandoned and not check_if_featched(condition, context_id, replicate, base_model_dir):
            ABANDONED.append((model_tag, job, abandoned[job]["attempts"], abandoned[job]["reason"]))
    _update_total_row(_times_csv_path(base_model_dir))
    try:
        os.rmdir(chunks_root)   # vuota se ogni chunk e' stato unito: nel modello restano solo i dati
    except OSError:
        pass
    print(f"🎉 Completed (local-pool) {boolean_family}/{boolean_model}. Data in: {data_dir}")
    return True


def main_local_pool(chunk_total: int, pool_script_name: str, poll_interval_seconds: int) -> bool:
    """True se almeno un modello aveva simulazioni da fare."""
    worked = False
    for fam, mod, model_id in reversed(MODELS):
        worked |= run_for_one_model_local_pool(fam, mod, model_id, chunk_total, pool_script_name,
                                               poll_interval_seconds)
    return worked

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data extraction HPC")
    parser.add_argument("--remote-user", default="rsmeriglio", help="HPC username")
    parser.add_argument("--remote-host", default="hpc-legionlogin.polito.it", help="HPC hostname")
    parser.add_argument("--remote-base", default="", help="HPC base dir (default: /home/USER/masera/meta_model_rick)")
    parser.add_argument("--remote-results", default="", help="HPC results dir (default: REMOTE_BASE/results)")
    parser.add_argument("--run-script", default="", help="HPC run script path (default: REMOTE_BASE/run_job.sh)")
    parser.add_argument("--grid-size", type=int, default=2000,
                        help="Righe della griglia (2000): servono a costruire la numerazione unica, "
                             "non a decidere quanti contesti simulare (--number-of-contexts)")
    parser.add_argument("--number-of-contexts", type=int, required=True,
                        help="extraction_number_of_contexts: blocco di contesti del dataset, uno fra "
                             "500, 1000, 1500, 2000 (i primi N della numerazione unica)")
    parser.add_argument("--subsample-seed", type=int, required=True,
                        help="SAMPLING_SEED: serve a ricostruire la numerazione unica (contesti 1-215 = offline)")
    parser.add_argument("--n-offline", type=int, required=True,
                        help="sampling_number_of_contexts (215): quanti contesti la numerazione mette per primi")
    parser.add_argument("--initial-conditions", required=True,
                        help="initial_conditions.json: le 5 condizioni iniziali condivise")
    parser.add_argument("--selected-models", required=True,
                        help="model_selection.json: i modelli selezionati per il dataset "
                             "(reference_model, variant_ID, model_ID)")
    parser.add_argument("--test-contexts", default=None,
                        help="SOLO TEST (task 8.1): numeri di contesto separati da virgola al posto di "
                             "1..N. Spento di default.")
    parser.add_argument("--grid-seed", type=int, required=True,
                        help="Seed UNICO condiviso da tutti i modelli per il covering array (R3.5.a rebuttal, reviewer 3): "
                             "stesso valore per ogni modello, cosi' i contesti sono identici su tutti e 60 (confronti appaiati)")
    parser.add_argument("--replicates", type=int, default=3,
                        help="R3.5.a rebuttal (reviewer 3): repliche stocastiche per contesto (random_seed diverso, "
                             "stessa combo), per stimare la variabilita' dovuta al simulatore. Non cambia il numero "
                             "di contesti distinti: il totale per modello e' 5 condizioni x number-of-contexts x replicates.")
    parser.add_argument("--max-concurrent", type=int, default=100, help="Max parallel jobs")
    parser.add_argument("--save-time", type=int, default=60, help="Save interval (min) written in XML")
    parser.add_argument("--max-live-cells", type=int, required=True,
                        help="Tetto di cellule VIVE (OFFLINE_EXTRACTION_MAX_LIVE_CELLS, 20000): "
                             "change offline-dataset-failures-cell-cap")
    parser.add_argument("--max-retries", type=int, default=1, help="Max retries for failed job")
    parser.add_argument("--stale-minutes", type=int, default=1500, help="Minutes without marker -> stale")
    parser.add_argument("--base-mount-path", default="/mnt", help="Local mount path for results")
    parser.add_argument("--input-pool", help="Where to find boolean models")
    parser.add_argument("--times-dir", help="Directory to store times")
    parser.add_argument("--backend", choices=["remote-per-job", "local-pool"], default="local-pool",
                        help="local-pool (default): pochi job SLURM (--chunk-total), ciascuno esegue le sue "
                             "simulazioni con un pool di worker locali su un nodo intero (stile tubulomodel "
                             "Morris/Sobol). remote-per-job: un job SLURM per simulazione -- selezionabile "
                             "esplicitamente se lo sbatch dedicato per local-pool non e' ancora pronto sull'HPC.")
    parser.add_argument("--chunk-total", type=int, default=10,
                        help="Solo --backend local-pool: in quante fette dividere la griglia per modello (default: 10)")
    parser.add_argument("--pool-script-name", default="extraction_pool_job.sh",
                        help="Solo --backend local-pool: script sbatch remoto per un chunk")
    parser.add_argument("--accounts", default=None,
                        help="Solo --backend local-pool (obbligatorio): JSON del blocco EXTRACTION_HPC del "
                             "config piu' remote_url dell'account di default (change two-hpc-accounts-offline). "
                             "Ogni account usa <remote_base>/jobs, /results e /logs.")
    parser.add_argument("--no-preflight", action="store_true",
                        help="SOLO TEST: salta il controllo all'avvio degli account")
    parser.add_argument("--poll-interval", type=int, default=30,
                        help="Solo --backend local-pool: secondi fra un poll e l'altro dei chunk in esecuzione")
    parser.add_argument("--done-file", default=None,
                        help="Marker di completamento (unico output Snakemake della regola, change "
                             "offline-dataset-failures-cell-cap D7): scritto per ultimo, solo se non "
                             "resta nessuna simulazione mancante o abbandonata")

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

    GRID_SIZE: {GRID_SIZE} (numerazione) | contesti pianificati: {len(CONTEXT_NUMBERS)} (N_CONTEXTS {N_CONTEXTS}{", TEST " + args.test_contexts if args.test_contexts else ""})
    N_REPLICATES: {N_REPLICATES} (totale simulazioni/modello: {N_INITIAL_CONDITIONS} x {len(CONTEXT_NUMBERS)} x {N_REPLICATES} = {N_INITIAL_CONDITIONS * len(CONTEXT_NUMBERS) * N_REPLICATES})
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
        worked = main_local_pool(args.chunk_total, args.pool_script_name, args.poll_interval)
    else:
        main()
    total = time.time() - start

    # Orchestrator timings (optional; not requested in per-model CSVs)
    print(f"\n=== ALL DONE in {total} seconds ===")
    if worked:   # un lancio senza niente da fare non sovrascrive il tempo del lancio vero
        os.makedirs(times_dir, exist_ok=True)
        with open(os.path.join(times_dir, "data_extraction_effective_time.txt"), "w", encoding="utf-8") as f:
            f.write(f"Total wall time: {total:.2f} seconds\n")

    # Fine (D3, D7): con simulazioni abbandonate, elenco ed errore, nessun marker.
    abandoned_csv = os.path.join(times_dir, "abandoned_simulations.csv")
    if ABANDONED:
        lpb.write_abandoned_csv(abandoned_csv, ABANDONED)
        print(f"ERRORE: {len(ABANDONED)} simulazioni abbandonate dopo {lpb.MAX_CHUNK_FAILURES} chunk falliti "
              f"(elenco in {abandoned_csv}):")
        for model_tag, job, n, reason in ABANDONED[:50]:
            print(f"  {job}: {reason}")
        sys.exit(1)
    if os.path.exists(abandoned_csv):
        os.remove(abandoned_csv)     # elenco di una run precedente, ormai superato
    if args.done_file:
        lpb.write_done_file(args.done_file, {"stage": "extraction", "n_contexts": len(CONTEXT_NUMBERS),
                                             "models": len(MODELS), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
