"""
replicate_rule.py
-----------------
Ripetizioni dei candidati del clustering (change three-replicates-kcenter-clustering,
spec replicate-count). SOLO libreria standard: gira sul nodo HPC con il python3 di
sistema, dove numpy non e' garantito.

Notazione (spec):
  N_{r,p,t}  cellule vive, ripetizione r, protocollo p = 1..48, frame t = 0..36
  z_{r,p,t}  = ln((N_{r,p,t} + 1) / (N_{p,0} + 1)),  t = 1..36  -> 1728 valori
Ogni candidato ha R ripetizioni fisse (CLUSTERING_REPLICATES, 3 per scelta di costo,
2026-11-09); la firma del candidato e' la media delle R firme (clustering_selection).
La regola sequenziale di Hoad con l'errore jackknife e' stata tolta (resta nella
storia git, change 2026-11-09-two-level-signature-clustering).
"""

import hashlib
import math

N_PROTOCOLS = 48
N_FRAMES = 37                 # t = 0..36 (max_time 2160, save_interval 60)

# PhysiCell legge <random_seed type="int"> con pugixml as_int(), che oltre INT_MAX
# satura a 2147483647 (BioFVM/pugixml.cpp:4411): con seed fino a 2^32 - 1 circa
# meta' delle ripetizioni della run del 2026-11-07 aveva lo stesso seed. Il seed
# deve stare in [0, SEED_MAX].
SEED_MAX = 2 ** 31 - 1


def replicate_seed(replicate_seed_base, candidate_id, r):
    """Seed della ripetizione r (1-based) del candidato: funzione fissa, non dipende dall'ordine.

    sha256 troncato a 32 bit e poi a 31 (maschera del bit alto): i seed che erano gia'
    <= SEED_MAX non cambiano.
    """
    text = f"{replicate_seed_base}:{candidate_id}:{r}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) & SEED_MAX


def candidate_seeds(replicate_seed_base, candidate_id, n_replicates):
    """Seed delle ripetizioni 1..R del candidato; errore se due coincidono (probabilita' ~1e-9 per candidato)."""
    seeds = [replicate_seed(replicate_seed_base, candidate_id, r) for r in range(1, n_replicates + 1)]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{candidate_id}: replicate seeds not distinct: {seeds}")
    return seeds


def check_seed(seed):
    """Errore se il seed non sta in [0, SEED_MAX] (il simulatore lo saturerebbe senza avvisare)."""
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) <= SEED_MAX:
        raise ValueError(f"random_seed {seed!r} outside [0, {SEED_MAX}]")
    return int(seed)


def signature(counts):
    """counts[p][t] cellule vive (48 x 37) -> z (1728 valori), N_{p,0} = counts[p][0]."""
    if len(counts) != N_PROTOCOLS:
        raise ValueError(f"expected {N_PROTOCOLS} protocols, got {len(counts)}")
    z = []
    for p, row in enumerate(counts):
        if len(row) != N_FRAMES:
            raise ValueError(f"protocol {p}: expected {N_FRAMES} frames, got {len(row)}")
        den = row[0] + 1
        z.extend(math.log((row[t] + 1) / den) for t in range(1, N_FRAMES))
    return z


# ---------------------------------------------------------------------------
# Esito di una simulazione (spec replicate-count, "A candidate with any failed
# simulation is discarded"). Si guarda l'output GREZZO, prima di postprocess.py:
# postprocess riempie i frame mancanti ripetendo l'ultimo, quindi dal post_json
# una simulazione fermata prima sembrerebbe completa.
#
#   environment  il binario non e' partito (nessun "Using config file", la
#                prima riga che PhysiCell stampa: PhysiCell_settings.cpp:86),
#                o il post-processing non ha prodotto il file: si rilancia,
#                non conta come fallimento del modello
#   failed       cell_cap (main.cpp: oltre MAX_ALIVE_CELLS esce dal ciclo e
#                stampa l'avviso), error (codice d'uscita != 0),
#                early_termination (meno frame del previsto)
#   ok
# ---------------------------------------------------------------------------

import os as _os
import re as _re

STARTED_MARKER = "Using config file"
CELL_CAP_MARKER = "The number of live cells exceeds the maximum allowed"
_FRAME_FILE = _re.compile(r"^output\d{8}\.xml$")


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def count_raw_frames(output_dir):
    try:
        return sum(1 for f in _os.listdir(output_dir) if _FRAME_FILE.match(f))
    except OSError:
        return 0


def classify_simulation(job_dir, exit_code, expected_frames=N_FRAMES):
    """(esito, motivo) di una simulazione appena eseguita in job_dir."""
    stdout = _read(_os.path.join(job_dir, "container_stdout.log")) + \
        _read(_os.path.join(job_dir, "native_stdout.log"))
    if STARTED_MARKER not in stdout:
        return "environment", "simulator_not_started"
    if CELL_CAP_MARKER in stdout:
        return "failed", "cell_cap"
    if exit_code != 0:
        return "failed", "error"
    frames = count_raw_frames(_os.path.join(job_dir, "output"))
    if frames < expected_frames:
        return "failed", "early_termination"
    return "ok", None


def alive_counts_from_post_json(post_json_dir, expected_frames=N_FRAMES):
    """Cellule 'alive' per frame dal cell_data_*.json.gz di postprocess.py (stdlib: gzip + json)."""
    import gzip
    import json
    files = [f for f in _os.listdir(post_json_dir) if f.startswith("cell_data_") and f.endswith(".json.gz")]
    if len(files) != 1:
        raise ValueError(f"{post_json_dir}: expected one cell_data_*.json.gz, found {files}")
    with gzip.open(_os.path.join(post_json_dir, files[0]), "rt", encoding="utf-8") as f:
        frames = json.load(f)
    keys = sorted(frames, key=float)
    counts = [sum(1 for ph in frames[k]["current_phase"] if ph == "alive") for k in keys]
    if len(counts) != expected_frames:
        raise ValueError(f"{post_json_dir}: {len(counts)} frames, expected {expected_frames}")
    return counts
