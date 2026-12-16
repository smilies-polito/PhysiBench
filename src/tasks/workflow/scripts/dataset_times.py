"""Compute times of the dataset: one file per model, one row per simulation.

<times_dir>/data_extraction_hpc_time_<MODEL>.csv, columns:
job_name, sim_id (<condition>_<context>_<replica>), CPU (user + sys) of simulation,
of post-processing and total, wall-clock time of simulation and of post-processing; at
the end a __TOTAL__ row with the sums.

The rows are written by the extraction (simulations it runs) and by the conversion
(reused offline runs): change pre-offline-fixes, D6-D7. Before, they were in
data_extraction_hpc.py and the conversion wrote nothing: the dataset lacked the times of
the offline runs. A sim_id already present is not written again. Standard library only.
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

# sim_id already in the file, read once per file and kept for the whole run (D7):
# the duplicate check does not re-read the file at every row.
_known: Dict[str, set] = {}


def times_csv_path(times_dir: str, model_tag: str) -> str:
    os.makedirs(times_dir, exist_ok=True)
    return os.path.join(times_dir, f"data_extraction_hpc_time_{model_tag}.csv")


def parse_cpu_time_csv(csv_path: str) -> Dict[str, Optional[str]]:
    """CPU_time_<job>.csv written on the node (columns source,metric,value,unit,notes)."""
    if not os.path.isfile(csv_path):
        return {k: None for k in _SUM_FIELDS}
    with open(csv_path, "r", encoding="utf-8") as f:
        return parse_cpu_time_text(f.read())


def parse_cpu_time_text(text: str) -> Dict[str, Optional[str]]:
    """Like parse_cpu_time_csv, from the text of the file (for the offline runs, which are
    in the store: change offline-compact-chunk-storage)."""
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
    """Rows per simulation (without __TOTAL__)."""
    if not os.path.isfile(times_csv):
        return []
    with open(times_csv, "r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("job_name") or "") != TOTAL]


def append_times_rows(times_csv: str, rows: List[Dict[str, Optional[str]]]) -> int:
    """Append the rows with a single opening of the file (a dataset chunk carries
    thousands), creating the file with the header. Skip the sim_id already present;
    return how many were written."""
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
    """A single row. False (and nothing written) if its sim_id is already there."""
    return append_times_rows(times_csv, [row]) == 1


def update_total_row(times_csv: str) -> None:
    """Rewrite the file with the per-simulation rows and __TOTAL__ (sums) at the end."""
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
