"""
replicate_rule.py
-----------------
Numero di ripetizioni a runtime (change two-level-signature-clustering, spec
replicate-count). SOLO libreria standard: gira sul nodo HPC con il python3 di
sistema, dove numpy non e' garantito.

Notazione (spec):
  N_{r,p,t}  cellule vive, ripetizione r, protocollo p = 1..48, frame t = 0..36
  z_{r,p,t}  = ln((N_{r,p,t} + 1) / (N_{p,0} + 1)),  t = 1..36  -> 1728 valori
  S2_n       = (1/1728) sum_{p,t} (1/(n-1)) sum_r (z_{r,p,t} - zbar_{p,t})^2
  SE_n^2     = ((n-1)/n) sum_i (S2_(-i) - mean_i S2_(-i))^2      (jackknife)
  d_n        = z * SE_n / S2_n,  d_n = 0 se S2_n = 0
Regola di Hoad, Robinson e Davies (2007) con l'errore jackknife: n0
ripetizioni; alla prima n con d_n <= e si segna N = n; servono L ripetizioni
successive tutte con d <= e, altrimenti si torna a cercare dalla ripetizione
che ha violato. Nessun tetto.
"""

import hashlib
import math

N_PROTOCOLS = 48
N_FRAMES = 37                 # t = 0..36 (max_time 2160, save_interval 60)


def replicate_seed(replicate_seed_base, candidate_id, r):
    """Seed della ripetizione r (1-based) del candidato: funzione fissa, non dipende dall'ordine."""
    text = f"{replicate_seed_base}:{candidate_id}:{r}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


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


def noise_and_se(rows):
    """(S2_n, SE_n) per le righe z (n >= 3: il leave-one-out ha bisogno di n - 1 >= 2)."""
    n = len(rows)
    if n < 3:
        raise ValueError("jackknife needs at least 3 replicates")
    c = len(rows[0])
    s1 = [0.0] * c
    s2 = [0.0] * c
    for row in rows:
        for j, v in enumerate(row):
            s1[j] += v
            s2[j] += v * v
    full = sum((s2[j] - s1[j] * s1[j] / n) / (n - 1) for j in range(c)) / c
    loo = []
    for row in rows:
        acc = 0.0
        for j, v in enumerate(row):
            b1 = s1[j] - v
            b2 = s2[j] - v * v
            acc += (b2 - b1 * b1 / (n - 1)) / (n - 2)
        loo.append(acc / c)
    mean_loo = sum(loo) / n
    se = math.sqrt((n - 1) / n * sum((x - mean_loo) ** 2 for x in loo))
    return full, se


class HoadRule:
    """Macchina a stati della regola. Persistibile con to_dict/from_dict.

    phase: "initial" (meno di n0 ripetizioni), "search" (si cerca la prima n con
    d_n <= e), "lookahead" (N segnato, si controllano le L successive), "done".
    """

    def __init__(self, e=0.10, z=1.96, n0=10, lookahead=5):
        if n0 < 3:
            raise ValueError("n0 must be >= 3")
        self.e, self.z, self.n0, self.lookahead = e, z, n0, lookahead
        self.n = 0
        self.phase = "initial"
        self.N = None
        self.d = {}            # n -> d_n (n >= 3)
        self.s2 = {}           # n -> S2_n

    def _d(self, s2, se):
        return 0.0 if s2 == 0 else self.z * se / s2

    def update(self, rows):
        """Chiamata dopo che la ripetizione n = len(rows) e' completa. Ritorna True se serve un'altra ripetizione."""
        if self.phase == "done":
            raise RuntimeError("rule already stopped")
        if len(rows) != self.n + 1:
            raise ValueError(f"expected replicate {self.n + 1}, got {len(rows)} rows")
        self.n = n = len(rows)
        if n >= 3:
            s2, se = noise_and_se(rows)
            self.s2[n], self.d[n] = s2, self._d(s2, se)
        if self.phase == "initial":
            if n < self.n0:
                return True
            self.phase = "search"
        dn = self.d[n]
        if self.phase == "search":
            if dn <= self.e:
                self.N, self.phase = n, "lookahead"
            return True
        # lookahead
        if dn > self.e:
            self.N, self.phase = None, "search"
            return True
        if n - self.N == self.lookahead:
            self.phase = "done"
            return False
        return True

    def to_dict(self):
        return {"e": self.e, "z": self.z, "n0": self.n0, "lookahead": self.lookahead,
                "n": self.n, "phase": self.phase, "N": self.N,
                "d": {str(k): v for k, v in self.d.items()},
                "s2": {str(k): v for k, v in self.s2.items()}}

    @classmethod
    def from_dict(cls, data):
        rule = cls(data["e"], data["z"], data["n0"], data["lookahead"])
        rule.n, rule.phase, rule.N = data["n"], data["phase"], data["N"]
        rule.d = {int(k): v for k, v in data["d"].items()}
        rule.s2 = {int(k): v for k, v in data["s2"].items()}
        return rule


def run_rule(rows, **params):
    """Applica la regola a una sequenza gia' nota di ripetizioni. Ritorna (N, ripetizioni usate) o (None, None)."""
    rule = HoadRule(**params)
    for n in range(1, len(rows) + 1):
        if not rule.update(rows[:n]):
            return rule.N, n
    return None, None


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
