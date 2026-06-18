input_params = ["treatment_period", "treatment_duration", "TNF_dirichlet_xmin", "TNF_dirichlet_xmax", "TNF_dirichlet_ymin", "TNF_dirichlet_ymax"]
cell_states = ["alive", "apoptotic", "necrotic"]
import json
import gzip

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import platform
import os
import socket

import os, gzip, json
from collections import Counter
from pathlib import Path

# This script is expected to live at <PhysiBench>/src/applications/metamodel/scripts/.
# It reads the multiscale simulation dataset produced by PhysiBench and writes one
# data.csv per model. All paths resolve to the PhysiBench project root and can be
# overridden via environment variables.
PROJECT_ROOT = Path(os.environ.get("PHYSIBENCH_ROOT", Path(__file__).resolve().parents[4]))
SIM_DATASET_DIR = Path(os.environ.get(
    "METAMODEL_SIM_DATASET_DIR", PROJECT_ROOT / "data" / "simulation_dataset"
))
OUTPUT_ROOT = Path(os.environ.get(
    "METAMODEL_OUTPUT_DIR", PROJECT_ROOT / "output" / "applications" / "metamodel"
))
output_data_dir = str(OUTPUT_ROOT / "datasets")
os.makedirs(output_data_dir, exist_ok=True)

# Only keep entries that are model folders exposing data/input_parameters
# (skips initial_positions.json, times/, and any other sibling files/dirs that
# PhysiBench writes alongside the per-model simulation folders).
models_list = [
    d for d in sorted(os.listdir(SIM_DATASET_DIR))
    if (SIM_DATASET_DIR / d / "data" / "input_parameters").is_dir()
]

for data_dir_n in models_list:
    DATA_DIR = os.path.join(str(SIM_DATASET_DIR), data_dir_n, "data")
    INPUT_DIR = os.path.join(DATA_DIR, "input_parameters")
    output_dir = os.path.join(output_data_dir, data_dir_n)
    os.makedirs(output_dir, exist_ok=True)

    # for each json file in the input directory, read the file into a dictionary
    input_parameters = {
        "treatment_period": [],
        "treatment_duration": [],
        "TNF_dirichlet_xmin": [],
        "TNF_dirichlet_xmax": [],
        "TNF_dirichlet_ymin": [],
        "TNF_dirichlet_ymax": [],
    }

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".json")]
    files = sorted(files, key=lambda x: int(x.split('.')[0].split('_')[-1]))
    print(files)

    save_time = None
    for file in files:
        with open(os.path.join(INPUT_DIR, file), "r") as f:
            j = json.load(f)
            input_parameters["treatment_period"].append(j["treatment_period"]["value"])
            input_parameters["treatment_duration"].append(j["treatment_duration"]["value"])
            input_parameters["TNF_dirichlet_xmin"].append(j["TNF_dirichlet_xmin"]["value"])
            input_parameters["TNF_dirichlet_xmax"].append(j["TNF_dirichlet_xmax"]["value"])
            input_parameters["TNF_dirichlet_ymin"].append(j["TNF_dirichlet_ymin"]["value"])
            input_parameters["TNF_dirichlet_ymax"].append(j["TNF_dirichlet_ymax"]["value"])
            if save_time is None:
                save_time = j["save_time"]["value"]

    print(save_time)

    CELL_DATA_DIR = os.path.join(DATA_DIR, "cell_data")

    cell_data = {
        "alive": [],
        "apoptotic": [],
        "necrotic": [],
    }

    files = [f for f in os.listdir(CELL_DATA_DIR) if f.endswith(".json.gz")]
    files = sorted(files, key=lambda x: int(x.split('.')[0].split('_')[-1]))
    print(files)

    n_steps = None
    for file in files:
        with gzip.open(os.path.join(CELL_DATA_DIR, file), "rb") as f_unzipped:
            j = json.loads(f_unzipped.read().decode("utf-8"))

            alive, apoptotic, necrotic = [], [], []

            for v in j.values():
                cp = v["current_phase"]

                # normalizza a lista di stringhe
                if isinstance(cp, str):
                    phases = [cp.lower()]
                elif isinstance(cp, list):
                    phases = [str(p).lower() for p in cp]
                else:
                    phases = []

                # conta match, ma se non ce n’è → 0
                alive.append(phases.count("alive") if "alive" in phases else 0)
                apoptotic.append(phases.count("apoptotic") if "apoptotic" in phases else 0)
                necrotic.append(phases.count("necrotic") if "necrotic" in phases else 0)

            cell_data["alive"].append(alive)
            cell_data["apoptotic"].append(apoptotic)
            cell_data["necrotic"].append(necrotic)

            n_steps = len(j) if n_steps is None else min(n_steps, len(j))

    # Truncate every trajectory to the common (minimum) length so they can be
    # stacked into a rectangular array downstream. PhysiBench pads to a constant
    # length within a model, so this is usually a no-op.
    if n_steps is not None:
        for cs in cell_data:
            cell_data[cs] = [seq[:n_steps] for seq in cell_data[cs]]

    print(n_steps)


    print(n_steps)
    print(cell_data["alive"])
    print(cell_data["apoptotic"])
    print(cell_data["necrotic"])

    CELL_DATA_DIR = os.path.join(DATA_DIR, "cell_data")

    # prepara contenitori
    unique_phases = set()
    phase_counts = Counter()

    # prendi tutti i file .json.gz ordinati per step
    files = [f for f in os.listdir(CELL_DATA_DIR) if f.endswith(".json.gz")]
    files = sorted(files, key=lambda x: int(x.split('.')[0].split('_')[-1]))

    print(f"Trovati {len(files)} file.")

    # loop su tutti i file
    for file in files:
        with gzip.open(os.path.join(CELL_DATA_DIR, file), "rb") as f_unzipped:
            j = json.loads(f_unzipped.read().decode("utf-8"))
            for v in j.values():
                cp = v["current_phase"]
                if isinstance(cp, list):
                    unique_phases.update(cp)
                    phase_counts.update(cp)
                else:
                    unique_phases.add(cp)
                    phase_counts[cp] += 1

    # stampa risultati
    print("\n=== Valori unici di current_phase ===")
    for p in sorted(unique_phases):
        print(p)

    print("\n=== Conteggi totali ===")
    for p, c in phase_counts.most_common():
        print(f"{p}: {c}")

    data = pd.DataFrame({
        **input_parameters,
        **cell_data
    }).reset_index()

    # add the index of the input parameters
    data['index_input_params'] = data.groupby(input_params).ngroup()

    data.to_csv(os.path.join(output_dir, "data.csv"), index=False)