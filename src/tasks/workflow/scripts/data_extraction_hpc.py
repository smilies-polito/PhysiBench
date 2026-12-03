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
    model_tag = os.path.basename(base_model_dir.rstrip("/"))
    os.makedirs(times_dir, exist_ok=True)
    return os.path.join(times_dir, f"data_extraction_hpc_time_{model_tag}.csv")

def _parse_cpu_time_csv(csv_path: str) -> Dict[str, Optional[str]]:
    """
    Parse CPU_time_<SUFFIX>.csv produced on HPC (only timers):
      columns: source,metric,value,unit,notes
    Returns a dict with timers as strings (or None).
    """
    import csv
    out: Dict[str, Optional[str]] = {
        "timers_StepUserSys_sim_s": None,
        "timers_StepUserSys_post_s": None,
        "timers_StepUserSys_total_s": None,
        "wall_sim_s": None,
        "wall_post_s": None,
    }
    if not os.path.isfile(csv_path):
        return out

    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            src = (row.get("source") or "").strip()
            met = (row.get("metric") or "").strip()
            val = (row.get("value") or "").strip()
            if src == "timers":
                if met == "StepUserSys_sim":
                    out["timers_StepUserSys_sim_s"] = val or None
                elif met == "StepUserSys_post":
                    out["timers_StepUserSys_post_s"] = val or None
                elif met == "StepUserSys_total":
                    out["timers_StepUserSys_total_s"] = val or None
            elif src == "wall":
                if met == "Wall_sim":
                    out["wall_sim_s"] = val or None
                elif met == "Wall_post":
                    out["wall_post_s"] = val or None
    return out

def _append_times_row(times_csv: str, row: Dict[str, Optional[str]]) -> None:
    """
    Append a row to the per-model CSV, creating it with header if missing.
    (Only timers columns, no sacct.)
    """
    import csv
    header = [
        "job_name", "sim_id",
        "timers_StepUserSys_sim_s", "timers_StepUserSys_post_s", "timers_StepUserSys_total_s",
        "wall_sim_s", "wall_post_s",
    ]
    file_exists = os.path.isfile(times_csv)
    with open(times_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in header})

def _update_total_row(times_csv: str) -> None:
    """
    Recompute and (re)write a TOTAL row at the end of the per-model CSV:
    sum numeric timer columns across jobs (ignoring empty/None/'').
    """
    import csv
    if not os.path.isfile(times_csv):
        return

    rows: List[Dict[str, str]] = []
    with open(times_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    if not rows:
        return

    # filter out existing TOTAL rows
    rows = [r for r in rows if (r.get("job_name") or "") != "__TOTAL__"]

    def _to_float(s: Optional[str]) -> float:
        try:
            return float(s) if s not in (None, "",) else 0.0
        except Exception:
            return 0.0

    # sum relevant numeric fields (timers only)
    sum_fields = [
        "timers_StepUserSys_sim_s",
        "timers_StepUserSys_post_s",
        "timers_StepUserSys_total_s",
        "wall_sim_s",
        "wall_post_s",
    ]
    totals: Dict[str, str] = {k: "" for k in rows[0].keys()}
    totals["job_name"] = "__TOTAL__"
    totals["sim_id"]   = ""
    for f in sum_fields:
        s = sum(_to_float(r.get(f)) for r in rows)
        totals[f] = f"{s:.3f}"

    # rewrite file with rows + TOTAL at end
    header = list(rows[0].keys())
    with open(times_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        w.writerow(totals)

# ==================== FETCH (JSON + TEMPI) ====================
def dataset_file_stem(condition: int, context_id: int, replicate: int) -> str:
    """Nome dei file di una simulazione: condizione, contesto, replica (design D4)."""
    return f"{condition}_{context_id}_{replicate}"


def check_if_featched(condition: int, context_id: int, replicate: int, base_model_dir: str) -> bool:
    """True se questa (condizione, contesto, replica) e' gia' nel dataset.

    Copre sia le simulazioni prodotte da una run precedente di questa fase, sia
    quelle riusate dal filtraggio e convertite da convert_sampling_to_dataset.py:
    hanno lo stesso nome, quindi l'estrazione salta da sola i contesti gia'
    coperti senza doverne tenere una lista a parte.
    """
    cell_data_path = os.path.join(base_model_dir, "data", "cell_data",
                                  f"cell_data_{dataset_file_stem(condition, context_id, replicate)}.json.gz")
    return os.path.exists(cell_data_path)

def fetch_jsons(job_name: str, sim_id: Tuple[int, int, int], base_model_dir: str) -> None:
    # Local data dirs
    data_dir = os.path.join(base_model_dir, "data")
    cell_dir = os.path.join(data_dir, "cell_data")
    ip_dir   = os.path.join(data_dir, "input_parameters")
    
    """
    Download ONLY postprocessed JSONs (and CPU time CSV), then clean remote.
    Rename locally with 'sim_id', che e' la terna (condition, context_id, replicate):
      - cell_data_<condition>_<context_id>_<replicate>.json.gz
      - input_parameters_<condition>_<context_id>_<replicate>.json
    Also:
      - read CPU_time_*.csv into per-model times CSV
      - delete copied CPU_time_*.csv to save space
    """
    # Local data dirs
    data_dir = os.path.join(base_model_dir, "data")
    cell_dir = os.path.join(data_dir, "cell_data")
    ip_dir   = os.path.join(data_dir, "input_parameters")
    os.makedirs(cell_dir, exist_ok=True)
    os.makedirs(ip_dir,   exist_ok=True)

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
    Trasforma un post_json/ gia' presente in locale (rinomina con sim_id,
    registra i tempi CPU) nella struttura finale data/cell_data,
    data/input_parameters. Estratta da fetch_jsons (era inline li', dopo lo
    scp) cosi' e' condivisa anche dal merge del backend local-pool, che ha
    gia' il post_json in locale (scp'd in blocco per l'intero chunk) e non
    deve rifare uno scp per singola simulazione.
    """
    # sim_id e' (condition, context_id, replicate): stesso schema di
    # convert_sampling_to_dataset.py, cosi' le simulazioni riusate e quelle
    # estratte hanno gli stessi nomi e check_if_featched le vede entrambe.
    stem = dataset_file_stem(*sim_id)
    data_dir = os.path.join(base_model_dir, "data")
    cell_dir = os.path.join(data_dir, "cell_data")
    ip_dir   = os.path.join(data_dir, "input_parameters")
    ri_dir   = os.path.join(data_dir, "run_info")
    os.makedirs(cell_dir, exist_ok=True)
    os.makedirs(ip_dir,   exist_ok=True)
    os.makedirs(ri_dir,   exist_ok=True)

    cell_src = None
    ip_src = None
    ri_src = None
    cpu_files: List[str] = []

    if os.path.isdir(local_post_json_dir):
        for fname in os.listdir(local_post_json_dir):
            p = os.path.join(local_post_json_dir, fname)
            if fname.endswith(".json.gz") and "cell_data" in fname:
                cell_src = p
            elif fname.endswith(".json") and "input_parameters" in fname:
                ip_src = p
            elif fname.endswith(".json") and fname.startswith("run_info_"):
                ri_src = p   # change offline-dataset-failures-cell-cap, D4
            elif fname.endswith(".csv") and fname.startswith("CPU_time_"):
                cpu_files.append(p)

    # cell_data per ultimo: e' il file che dice "simulazione presente" (check_if_featched).
    if ip_src and os.path.isfile(ip_src):
        dst = os.path.join(ip_dir, f"input_parameters_{stem}.json")
        os.replace(ip_src, dst)

    if ri_src and os.path.isfile(ri_src):
        os.replace(ri_src, os.path.join(ri_dir, f"run_info_{stem}.json"))

    if cell_src and os.path.isfile(cell_src):
        dst = os.path.join(cell_dir, f"cell_data_{stem}.json.gz")
        os.replace(cell_src, dst)

    times_csv_path = _times_csv_path(base_model_dir)
    for cpu_csv in cpu_files:
        metrics = _parse_cpu_time_csv(cpu_csv)
        row = {
            "job_name": job_name,
            "sim_id": stem,
            **metrics,
        }
        _append_times_row(times_csv_path, row)
        try:
            os.remove(cpu_csv)
        except Exception:
            pass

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
    os.makedirs(os.path.join(data_dir, "cell_data"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "input_parameters"), exist_ok=True)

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


def _slurm_job_alive(job_id: Optional[str]) -> Optional[bool]:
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
            [*SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
             'squeue -h -u "$USER" -o %i'],
            stderr=subprocess.DEVNULL, timeout=20,
        )
        return str(job_id).strip() in {line.strip() for line in out.decode().splitlines()}
    except Exception:
        return None


def _submit_extraction_chunk(chunk_dir_local: str, chunk_remote_name: str, pool_script_name: str) -> Optional[str]:
    while True:
        try:
            subprocess.run([
                *SSH_ENV_PREFIX, "scp", "-r", *SSH_OPTS,
                chunk_dir_local, f"{remote_user}@{remote_host}:{remote_base}/jobs/{chunk_remote_name}",
            ], check=True)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"⚠️ scp failed for chunk {chunk_remote_name} ({e}). Retry in 60s...")
            time.sleep(60)
    while True:
        try:
            out = subprocess.check_output([
                *SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
                f"sbatch {pool_script_name} {chunk_remote_name}",
            ], stderr=subprocess.STDOUT).decode()
            print(out.strip())
            return _parse_slurm_job_id(out)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"⚠️ sbatch failed for chunk {chunk_remote_name} ({e}). Retry in 60s...")
            time.sleep(60)


def _scp_from_remote(remote_path: str, local_path: str) -> None:
    subprocess.run([*SSH_ENV_PREFIX, "scp", *SSH_OPTS, f"{remote_user}@{remote_host}:{remote_path}", local_path],
                   check=False, stderr=subprocess.DEVNULL)


def _fetch_and_merge_extraction_chunk(chunk_remote_name: str, chunk_dir_local: str, base_model_dir: str,
                                       sim_id_by_job_name: Dict[str, Tuple[int, int, int]]) -> None:
    """
    Recupera un chunk come l'offline e la selezione online (change
    offline-dataset-simulations, design D7): UN tar con post_json/ (file per
    simulazione e tempi), marker, log delle fallite e run.json. I job con
    finished.ok vanno nel dataset con _process_local_post_json; run.json e i
    log in times/chunk_logs/<chunk>. Poi in locale si cancella tutto il resto
    del chunk (payload e file scompattati): nella cartella del modello restano
    solo i dati. Sull'HPC le cartelle del chunk si cancellano solo se sono
    arrivati tutti i cell_data attesi.
    """
    local_jobs = os.path.join(chunk_dir_local, "fetched_jobs")
    os.makedirs(local_jobs, exist_ok=True)
    if not lpb.download_chunk_tar(_scp_from_remote, f"{remote_results_path}/{chunk_remote_name}/post_json.tar",
                                  os.path.join(chunk_dir_local, "post_json.tar"), local_jobs):
        # Niente tar (job ucciso prima di harvest): i job completati sono comunque
        # in una delle due cartelle remote, e contengono solo i file da trattenere.
        print(f"[local-pool] {chunk_remote_name}: nessun post_json.tar, scp per-file")
        for remote_jobs in (f"{remote_results_path}/{chunk_remote_name}/jobs",
                            f"{remote_base}/jobs/{chunk_remote_name}/jobs"):
            subprocess.run(
                [*SSH_ENV_PREFIX, "scp", "-r", *SSH_OPTS, f"{remote_user}@{remote_host}:{remote_jobs}/*", local_jobs],
                check=False, stderr=subprocess.DEVNULL,
            )
        # Anche i marker .err e i log delle fallite (D1): senza, una simulazione
        # fallita in un chunk ucciso sembrerebbe solo "non partita".
        os.makedirs(os.path.join(local_jobs, "markers"), exist_ok=True)
        remote_job_path = f"{remote_base}/jobs/{chunk_remote_name}"
        subprocess.run([*SSH_ENV_PREFIX, "scp", *SSH_OPTS,
                        f"{remote_user}@{remote_host}:{remote_job_path}/markers/*.err",
                        os.path.join(local_jobs, "markers") + "/"], check=False, stderr=subprocess.DEVNULL)
        subprocess.run([*SSH_ENV_PREFIX, "scp", "-r", *SSH_OPTS,
                        f"{remote_user}@{remote_host}:{remote_job_path}/failed_logs", local_jobs + "/"],
                       check=False, stderr=subprocess.DEVNULL)

    merged = 0
    for job_name in sorted(os.listdir(local_jobs)):
        if job_name not in sim_id_by_job_name:
            continue
        job_dir = os.path.join(local_jobs, job_name)
        if not os.path.exists(os.path.join(job_dir, "finished.ok")):
            continue
        _process_local_post_json(os.path.join(job_dir, "post_json"), job_name,
                                  sim_id_by_job_name[job_name], base_model_dir)
        merged += 1
    print(f"[local-pool] chunk {chunk_remote_name}: {merged} simulazioni unite in {base_model_dir}/data")

    lpb.keep_chunk_records(local_jobs, os.path.join(_records_root(), chunk_remote_name))
    shutil.rmtree(chunk_dir_local, ignore_errors=True)

    missing = [sim_id for sim_id in sim_id_by_job_name.values()
               if not check_if_featched(*sim_id, base_model_dir)]
    if missing:
        print(f"[local-pool] chunk {chunk_remote_name}: {len(missing)} cell_data attesi mancanti "
              f"(es. {missing[:3]}): cartelle remote NON cancellate.")
        return
    subprocess.run([
        *SSH_ENV_PREFIX, "ssh", *SSH_OPTS, f"{remote_user}@{remote_host}",
        f"rm -rf {remote_results_path}/{chunk_remote_name} {remote_base}/jobs/{chunk_remote_name}",
    ], check=False)


def run_for_one_model_local_pool(boolean_family: str, boolean_model: str, model_id: Optional[str],
                                  chunk_total: int, pool_script_name: str, poll_interval_seconds: int,
                                  work_units=None) -> None:
    """work_units: solo per reuse_test.py, che rifa' poche unita' scelte invece del
    piano intero (stesso percorso: payload, worker, postprocess, merge)."""
    print(f"\n=== MODEL (local-pool): {boolean_family}/{boolean_model} ===")
    model = ModelParameters(boolean_family=boolean_family, boolean_model=boolean_model)
    model_tag = f"{boolean_family}_{boolean_model}" if model_id is None else f"{boolean_family}_{boolean_model}_{model_id}"
    base_model_dir = os.path.join(base_mount_path, model_tag)
    data_dir = os.path.join(base_model_dir, "data")
    os.makedirs(os.path.join(data_dir, "cell_data"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "input_parameters"), exist_ok=True)

    global WORK_UNITS
    WORK_UNITS = (list(work_units) if work_units is not None else
                  build_work_units(planned_contexts(GRID_SEED, SUBSAMPLE_SEED, N_OFFLINE, GRID_SIZE, CONTEXT_NUMBERS),
                                   N_REPLICATES))
    sim_params = extraction_sim_params(SAVE_TIME, MAX_LIVE_CELLS)
    # Forzato a 1: local_pool_backend.compute_workers() dimensiona i worker
    # assumendo 1 thread OpenMP per simulazione (vedi local_pool_backend.py).
    sim_params.num_threads = 1

    ranges = _chunk_ranges(len(WORK_UNITS), chunk_total)
    abandoned = lpb.abandoned_simulations(_records_root())
    if not any(_pending_extraction_sim_indices(base_model_dir, r, model_tag, abandoned) for r in ranges):
        # Niente da simulare: non si crea ne' si riscrive niente (nemmeno la riga
        # dei totali dei tempi, che Snakemake protegge in sola lettura).
        print(f"✅ {boolean_family}/{boolean_model}: tutte le {len(WORK_UNITS)} simulazioni gia' presenti.")
        return False
    chunks_root = os.path.join(base_model_dir, "chunks")
    os.makedirs(chunks_root, exist_ok=True)

    pending_chunks = set(range(len(ranges)))
    in_flight: Dict[int, str] = {}

    while pending_chunks or in_flight:
        abandoned = lpb.abandoned_simulations(_records_root())
        for chunk_id in list(pending_chunks):
            pending_sim_indices = _pending_extraction_sim_indices(base_model_dir, ranges[chunk_id],
                                                                  model_tag, abandoned)
            if not pending_sim_indices:
                pending_chunks.discard(chunk_id)
                continue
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
            with open(os.path.join(chunk_dir_local, "job_index.pickle"), "wb") as f:
                pickle.dump(sim_id_by_job_name, f)
            # Tentativo dal contatore su disco: mai lo stesso nome dopo un riavvio.
            prefix = f"{model_tag}_extract_chunk_{chunk_id}"
            chunk_remote_name = f"{prefix}_a{lpb.claim_chunk_attempt(_records_root(), prefix)}"
            print(f"➡️ submitting chunk {chunk_id} ({len(pending_sim_indices)} sim) as {chunk_remote_name}")
            slurm_job_id = _submit_extraction_chunk(chunk_dir_local, chunk_remote_name, pool_script_name)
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
            status = check_remote_status(chunk_remote_name)

            reason = None
            if status in ("OK", "ERR"):
                reason = f"marker finished.{status.lower()}"
            elif (time.time() - meta["submitted_at"]) > SLURM_GRACE_SECONDS:
                # Nessun marker. Se SLURM non ha piu' il job in coda, e' morto
                # senza che il trap sia riuscito a girare (SIGKILL, nodo caduto,
                # OOM): va raccolto e risottomesso, non atteso all'infinito.
                # _slurm_job_alive puo' tornare None (squeue irraggiungibile):
                # in quel caso non si conclude niente e si riprova al giro dopo.
                alive = _slurm_job_alive(meta["slurm_job_id"])
                if alive is False:
                    reason = "sparito da squeue senza marker"
                elif alive is None and (time.time() - meta["submitted_at"]) > STALE_MINUTES * 60:
                    reason = f"nessun marker e nessuna risposta da squeue da {STALE_MINUTES} minuti"

            if reason is None:
                print(f"⏳ chunk {chunk_id} ({chunk_remote_name}) ancora in esecuzione...")
                continue

            print(f"📥 chunk {chunk_id} ({chunk_remote_name}) da recuperare: {reason}")
            chunk_dir_local = os.path.join(chunks_root, f"chunk_{chunk_id}")
            with open(os.path.join(chunk_dir_local, "job_index.pickle"), "rb") as f:
                sim_id_by_job_name = pickle.load(f)
            _fetch_and_merge_extraction_chunk(chunk_remote_name, chunk_dir_local, base_model_dir, sim_id_by_job_name)
            del in_flight[chunk_id]
            # Rimesso fra i pending: al giro dopo _pending_extraction_sim_indices
            # ricalcola cosa manca davvero e risottomette solo quello. Se non
            # manca niente, il chunk viene semplicemente scartato.
            pending_chunks.add(chunk_id)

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
    parser.add_argument("--poll-interval", type=int, default=30,
                        help="Solo --backend local-pool: secondi fra un poll e l'altro dei chunk in esecuzione")
    parser.add_argument("--done-file", default=None,
                        help="Marker di completamento (unico output Snakemake della regola, change "
                             "offline-dataset-failures-cell-cap D7): scritto per ultimo, solo se non "
                             "resta nessuna simulazione mancante o abbandonata")

    args = parser.parse_args()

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
