#!/usr/bin/env python3
"""Regola `extraction_contexts`: scrive extraction_contexts.json, la numerazione
unica dei contesti (change offline-dataset-simulations, design D3).

Il file dice max_time una volta in testa e, per ogni numero: riga del pool,
frazioni (come le gestiamo noi), minuti (come li riceve PhysiCell) e bordi. I
minuti vengono da stimulation_minutes con il max_time di get_defaults(), lo
stesso da cui lo prendono offline ed estrazione."""
import argparse
import json
import os

from doe_covering_array import numbered_contexts
from simulation_model_protocol import SimulationParameters, stimulation_minutes


def extraction_contexts_payload(grid_seed, subsample_seed, n_offline, grid_size):
    max_time = SimulationParameters.get_defaults().max_time
    contexts = []
    for c in numbered_contexts(grid_seed, subsample_seed, n_offline=n_offline, grid_size=grid_size):
        period, duration = stimulation_minutes(c["tp"], c["td"], max_time)
        contexts.append({
            "number": c["number"],
            "pool_row": c["pool_row"],
            "period_fraction": c["tp"],
            "duration_fraction": c["td"],
            "period_minutes": period,
            "duration_minutes": duration,
            "xmin": c["xmin"], "xmax": c["xmax"], "ymin": c["ymin"], "ymax": c["ymax"],
        })
    return {
        "max_time": max_time,
        "grid_seed": grid_seed,
        "subsample_seed": subsample_seed,
        "n_offline": n_offline,
        "grid_size": grid_size,
        "contexts": contexts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-seed", type=int, required=True, help="EXTRACTION_GRID_SEED")
    parser.add_argument("--subsample-seed", type=int, required=True, help="SAMPLING_SEED")
    parser.add_argument("--n-offline", type=int, required=True, help="sampling_number_of_contexts")
    parser.add_argument("--grid-size", type=int, required=True, help="extraction_grid_size")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = extraction_contexts_payload(args.grid_seed, args.subsample_seed, args.n_offline, args.grid_size)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = f"{args.output}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    os.replace(tmp, args.output)
    print(f"Wrote {len(payload['contexts'])} contexts (max_time {payload['max_time']}) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
