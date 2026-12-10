"""Tempi di calcolo del dataset: un file per modello, una riga per simulazione.

<times_dir>/data_extraction_hpc_time_<MODELLO>.csv, colonne:
job_name, sim_id (<condizione>_<contesto>_<replica>), CPU (user + sys) di simulazione,
di post-processing e totale, tempo reale di simulazione e di post-processing; in fondo
una riga __TOTAL__ con le somme.

Le righe le scrivono l'estrazione (simulazioni che fa) e la conversione (run offline
riusate): change pre-offline-fixes, D6-D7. Prima stavano in data_extraction_hpc.py e la
conversione non scriveva niente: nel dataset mancavano i tempi delle run offline.
Un sim_id gia' presente non si riscrive. Solo libreria standard.
"""
import csv
import os
from typing import Dict, Iterable, List, Optional

HEADER = [
    "job_name", "sim_id",
    "timers_StepUserSys_sim_s", "timers_StepUserSys_post_s", "timers_StepUserSys_total_s",
    "wall_sim_s", "wall_post_s",
]
TOTAL = "__TOTAL__"
_SUM_FIELDS = HEADER[2:]

# sim_id gia' nel file, letti una volta per file e tenuti per tutta l'esecuzione (D7):
# il controllo dei doppioni non rilegge il file a ogni riga.
_known: Dict[str, set] = {}


def times_csv_path(times_dir: str, model_tag: str) -> str:
    os.makedirs(times_dir, exist_ok=True)
    return os.path.join(times_dir, f"data_extraction_hpc_time_{model_tag}.csv")


def parse_cpu_time_csv(csv_path: str) -> Dict[str, Optional[str]]:
    """CPU_time_<job>.csv scritto sul nodo (colonne source,metric,value,unit,notes)."""
    if not os.path.isfile(csv_path):
        return {k: None for k in _SUM_FIELDS}
    with open(csv_path, "r", encoding="utf-8") as f:
        return parse_cpu_time_text(f.read())


def parse_cpu_time_text(text: str) -> Dict[str, Optional[str]]:
    """Come parse_cpu_time_csv, dal testo del file (per le run offline, che stanno
    nello store: change offline-compact-chunk-storage)."""
    import io
    out: Dict[str, Optional[str]] = {k: None for k in _SUM_FIELDS}
    names = {("timers", "StepUserSys_sim"): "timers_StepUserSys_sim_s",
             ("timers", "StepUserSys_post"): "timers_StepUserSys_post_s",
             ("timers", "StepUserSys_total"): "timers_StepUserSys_total_s",
             ("wall", "Wall_sim"): "wall_sim_s",
             ("wall", "Wall_post"): "wall_post_s"}
    for row in csv.DictReader(io.StringIO(text)):
        key = names.get(((row.get("source") or "").strip(), (row.get("metric") or "").strip()))
        if key:
            out[key] = (row.get("value") or "").strip() or None
    return out


def read_rows(times_csv: str) -> List[Dict[str, str]]:
    """Righe per simulazione (senza __TOTAL__)."""
    if not os.path.isfile(times_csv):
        return []
    with open(times_csv, "r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("job_name") or "") != TOTAL]


def append_times_rows(times_csv: str, rows: List[Dict[str, Optional[str]]]) -> int:
    """Aggiunge le righe con una sola apertura del file (un chunk del dataset ne porta
    migliaia), creando il file con l'intestazione. Salta i sim_id gia' presenti; ritorna
    quante ne ha scritte."""
    known = _known.get(times_csv)
    if known is None:
        known = {r.get("sim_id") for r in read_rows(times_csv)}
        _known[times_csv] = known
    new = []
    for row in rows:
        if row.get("sim_id") not in known:
            known.add(row.get("sim_id"))
            new.append({k: row.get(k) for k in HEADER})
    if new:
        file_exists = os.path.isfile(times_csv)
        with open(times_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            if not file_exists:
                w.writeheader()
            w.writerows(new)
    return len(new)


def append_times_row(times_csv: str, row: Dict[str, Optional[str]]) -> bool:
    """Una riga sola. False (e niente scritto) se il suo sim_id c'e' gia'."""
    return append_times_rows(times_csv, [row]) == 1


def update_total_row(times_csv: str) -> None:
    """Riscrive il file con le righe per simulazione e __TOTAL__ (somme) in fondo."""
    rows = read_rows(times_csv)
    if not rows:
        return

    def _to_float(s: Optional[str]) -> float:
        try:
            return float(s) if s not in (None, "") else 0.0
        except ValueError:
            return 0.0

    totals = {k: "" for k in HEADER}
    totals["job_name"] = TOTAL
    for k in _SUM_FIELDS:
        totals[k] = f"{sum(_to_float(r.get(k)) for r in rows):.3f}"
    tmp = times_csv + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in HEADER})
        w.writerow(totals)
    os.replace(tmp, times_csv)


def sim_ids(times_csv: str) -> Iterable[str]:
    return [r.get("sim_id") for r in read_rows(times_csv)]
