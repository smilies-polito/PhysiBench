#!/usr/bin/env python3
"""Example: use the PhysiBench multiscale trajectory dataset.

1. Read the simulation manifest (multiscale_simulations_manifest.json) and the
   simulation contexts (extraction_contexts.json) of the released dataset folder.
2. Filter simulations by model, initial configuration and context parameters
   (here the period of the stimulation, in minutes).
3. Load the paired input-parameter and cell-data files of each simulation.
4. Compute population-level summaries: live and apoptotic cells at every saved time.

Python standard library only. Example:

    python examples/dataset_trajectories.py --dataset <simulation_dataset folder> \\
        --model-id 79 --initial-condition 1 --min-period 300 --max-period 500 \\
        --max-simulations 30 --out trajectories.csv

Output: one CSV row per (simulation, saved time) with the live and apoptotic counts, and a
printed summary per context: final live cells / initial cells, mean over the replicates.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path


def load_contexts(dataset):
    """{simulation_ID: context} from extraction_contexts.json (period and duration in minutes,
    boundary values of the external stimulation field)."""
    with open(Path(dataset) / "extraction_contexts.json") as f:
        return {c["number"]: c for c in json.load(f)["contexts"]}


def load_manifest(dataset):
    """List of simulation records; file paths are relative to the dataset folder."""
    with open(Path(dataset) / "multiscale_simulations_manifest.json") as f:
        return json.load(f)


def select(manifest, contexts, model_id=None, family=None, initial_condition=None,
           min_period=None, max_period=None):
    """Records matching the model, the initial configuration and the period range."""
    out = []
    for r in manifest:
        if model_id is not None and str(r["model_ID"]) != str(model_id):
            continue
        if family is not None and r["reference_model"] != family:
            continue
        if initial_condition is not None and r["initial_condition"] != initial_condition:
            continue
        period = contexts[r["simulation_ID"]]["period_minutes"]
        if min_period is not None and period < min_period:
            continue
        if max_period is not None and period > max_period:
            continue
        out.append(r)
    return out


def load_simulation(dataset, record):
    """(input parameters, cell data) of one simulation.

    Input parameters: {name: {"value": v, "path": XML path in the PhysiCell settings}}.
    Cell data: {time in minutes: {"ID": [...], "x_position": [...], "y_position": [...],
    "z_position": [...], "current_phase": ["alive" | "apoptotic" | ...]}}."""
    with open(Path(dataset) / record["input_parameters_file"]) as f:
        params = json.load(f)
    with gzip.open(Path(dataset) / record["cell_data_file"], "rt") as f:
        cells = json.load(f)
    return params, cells


def population(cells):
    """[(time, live, apoptotic)] in time order."""
    rows = []
    for t in sorted(cells, key=float):
        phases = cells[t]["current_phase"]
        rows.append((float(t), phases.count("alive"), phases.count("apoptotic")))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="released simulation_dataset folder")
    ap.add_argument("--model-id", help="model_ID of a dataset model")
    ap.add_argument("--family", help="reference family, e.g. EGFTNF")
    ap.add_argument("--initial-condition", type=int, help="initial cell configuration, 1 to 5")
    ap.add_argument("--min-period", type=float, help="minimum stimulation period, minutes")
    ap.add_argument("--max-period", type=float, help="maximum stimulation period, minutes")
    ap.add_argument("--max-simulations", type=int, default=30,
                    help="load at most this many simulations, in manifest order (default 30)")
    ap.add_argument("--out", default="trajectories.csv", help="output CSV")
    a = ap.parse_args()

    contexts = load_contexts(a.dataset)
    manifest = load_manifest(a.dataset)
    chosen = select(manifest, contexts, a.model_id, a.family, a.initial_condition,
                    a.min_period, a.max_period)
    print(f"{len(chosen):,} of {len(manifest):,} simulations match; loading {min(len(chosen), a.max_simulations)}")
    chosen = chosen[:a.max_simulations]

    final_ratio = defaultdict(list)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_ID", "reference_model", "variant_ID", "initial_condition",
                    "simulation_ID", "replicate", "period_minutes", "time", "live", "apoptotic"])
        for r in chosen:
            params, cells = load_simulation(a.dataset, r)
            ctx = contexts[r["simulation_ID"]]
            # The input-parameter file records the stimulation the simulation ran with.
            if abs(params["treatment_period"]["value"] - ctx["period_minutes"]) > 1e-6:
                raise SystemExit(f"{r['input_parameters_file']}: period differs from context {r['simulation_ID']}")
            rows = population(cells)
            for t, live, apo in rows:
                w.writerow([r["model_ID"], r["reference_model"], r["variant_ID"], r["initial_condition"],
                            r["simulation_ID"], r["replicate"], ctx["period_minutes"], t, live, apo])
            initial = rows[0][1]
            key = (r["model_ID"], r["initial_condition"], r["simulation_ID"])
            final_ratio[key].append(rows[-1][1] / initial if initial else float("nan"))

    print(f"wrote {a.out}")
    print("model_ID  initial_condition  simulation_ID  replicates  final live / initial (mean)")
    for (m, ic, sim), v in sorted(final_ratio.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        print(f"{m:>8}  {ic:>17}  {sim:>13}  {len(v):>10}  {sum(v) / len(v):.3f}")


if __name__ == "__main__":
    main()
