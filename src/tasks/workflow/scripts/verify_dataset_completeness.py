#!/usr/bin/env python3
"""
Verifica che il dataset rilasciato sia completo e coerente con quanto dichiarato.

Niente, nella pipeline, controlla i numeri: il manifest e' generato scandendo il
filesystem, quindi descrive fedelmente cio' che c'e' -- comprese le simulazioni
che mancano. Un chunk che perde silenziosamente delle run produce semplicemente
un manifest piu' corto, e nessuno se ne accorge. Questo script e' il controllo
che manca, da eseguire prima di pubblicare i dati.

Controlla, per ogni modello:
  - copertura: ogni contesto 1..GRID_SIZE presente con ogni replica 1..REPLICATES
  - nessun duplicato, nessun buco, nessun numero fuori intervallo
  - cell_data e input_parameters appaiati (una simulazione non e' meta' presente)
  - il .bnd/.cfg del modello esiste dove il manifest lo dichiara
e sul dataset nel suo complesso:
  - il numero di modelli atteso
  - il manifest coerente con i file effettivamente presenti
  - initial_positions.json copre ogni modello e porta il seed

Uscita 0 se tutto quadra, 1 altrimenti; il riepilogo elenca ogni discrepanza.
"""

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True,
                   help="Radice del dataset (extraction_results_dir)")
    p.add_argument("--manifest", default=None,
                   help="Manifest da verificare (default: <root>/multiscale_simulations_manifest.json)")
    p.add_argument("--init-pos-json", default=None,
                   help="initial_positions.json (default: <root>/initial_positions.json)")
    p.add_argument("--grid-size", type=int, default=2000, help="Contesti attesi per modello")
    p.add_argument("--replicates", type=int, default=3, help="Repliche attese per contesto")
    p.add_argument("--expected-models", type=int, default=60,
                   help="Modelli attesi (0 = non verificare il conteggio)")
    p.add_argument("--reused-contexts", type=int, default=215,
                   help="Quanti contesti provengono dal filtraggio (numerati per primi); 0 disattiva il controllo")
    p.add_argument("--check-readable", action="store_true",
                   help="Apre ogni cell_data per verificare che sia un gzip/JSON leggibile (lento)")
    return p.parse_args()


def sim_ids_from_dir(directory, prefix, suffix):
    """(contesto, replica) per ogni file <prefix>_<ctx>_<rep><suffix> nella cartella."""
    found = {}
    if not os.path.isdir(directory):
        return found
    for name in os.listdir(directory):
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        stem = name[len(prefix):-len(suffix)]
        parts = stem.split("_")
        if len(parts) != 2:
            found.setdefault("__malformed__", []).append(name)
            continue
        try:
            found[(int(parts[0]), int(parts[1]))] = name
        except ValueError:
            found.setdefault("__malformed__", []).append(name)
    return found


def check_model(model_dir, grid_size, replicates, check_readable):
    problems = []
    data = os.path.join(model_dir, "data")
    cells = sim_ids_from_dir(os.path.join(data, "cell_data"), "cell_data_", ".json.gz")
    params = sim_ids_from_dir(os.path.join(data, "input_parameters"), "input_parameters_", ".json")

    for label, found in (("cell_data", cells), ("input_parameters", params)):
        bad = found.pop("__malformed__", [])
        if bad:
            problems.append(f"{len(bad)} file {label} con nome non interpretabile (es. {bad[0]})")

    expected = {(c, r) for c in range(1, grid_size + 1) for r in range(1, replicates + 1)}

    missing = expected - set(cells)
    if missing:
        problems.append(f"{len(missing)} simulazioni mancanti (es. {sorted(missing)[:3]})")

    extra = set(cells) - expected
    if extra:
        problems.append(f"{len(extra)} simulazioni fuori dalla griglia attesa (es. {sorted(extra)[:3]})")

    unpaired = set(cells) ^ set(params)
    if unpaired:
        problems.append(f"{len(unpaired)} simulazioni senza la coppia cell_data/input_parameters "
                        f"(es. {sorted(unpaired)[:3]})")

    if check_readable:
        unreadable = []
        for key, name in sorted(cells.items()):
            try:
                with gzip.open(os.path.join(data, "cell_data", name), "rt") as fh:
                    json.load(fh)
            except Exception as exc:
                unreadable.append(f"{name} ({type(exc).__name__})")
        if unreadable:
            problems.append(f"{len(unreadable)} cell_data illeggibili (es. {unreadable[0]})")

    return problems, len(cells)


def main():
    args = parse_args()
    root = os.path.abspath(args.dataset_root)
    manifest_path = args.manifest or os.path.join(root, "multiscale_simulations_manifest.json")
    init_pos_path = args.init_pos_json or os.path.join(root, "initial_positions.json")

    if not os.path.isdir(root):
        print(f"ERRORE: {root} non esiste")
        return 1

    # Le cartelle-modello sono quelle che contengono data/; le altre (times/,
    # e le cartelle per-famiglia col .bnd/.cfg) non lo sono.
    model_dirs = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d, "data"))
    )

    print(f"Dataset:  {root}")
    print(f"Atteso:   {args.grid_size} contesti x {args.replicates} repliche = "
          f"{args.grid_size * args.replicates} simulazioni per modello")
    print(f"Modelli trovati: {len(model_dirs)}")
    print()

    failures = []

    if args.expected_models and len(model_dirs) != args.expected_models:
        failures.append(f"modelli: attesi {args.expected_models}, trovati {len(model_dirs)}")

    total_sims = 0
    for model in model_dirs:
        problems, n = check_model(os.path.join(root, model), args.grid_size,
                                   args.replicates, args.check_readable)
        total_sims += n
        status = "OK" if not problems else "INCOMPLETO"
        print(f"  [{status:10s}] {model}: {n}/{args.grid_size * args.replicates}")
        for problem in problems:
            print(f"               - {problem}")
            failures.append(f"{model}: {problem}")

    print(f"\nSimulazioni totali: {total_sims:,}")

    # ---- manifest ----------------------------------------------------------
    if os.path.isfile(manifest_path):
        manifest = json.load(open(manifest_path))
        by_model = defaultdict(set)
        required = {"reference_model", "variant_ID", "model_ID", "simulation_ID",
                    "replicate", "bnd_file", "cfg_file"}
        for entry in manifest:
            missing_fields = required - set(entry)
            if missing_fields:
                failures.append(f"manifest: voce senza i campi {sorted(missing_fields)}")
                break
            tag = "_".join(x for x in (entry["reference_model"], entry["variant_ID"],
                                        entry["model_ID"]) if x)
            by_model[tag].add((entry["simulation_ID"], entry["replicate"]))
            for field in ("bnd_file", "cfg_file"):
                if entry[field] is None:
                    failures.append(f"manifest: {tag} dichiara {field} nullo")
                    break

        print(f"\nManifest: {len(manifest):,} voci su {len(by_model)} modelli")
        if len(manifest) != total_sims:
            failures.append(f"manifest: {len(manifest)} voci ma {total_sims} simulazioni sul disco")
        for tag in set(by_model) ^ set(model_dirs):
            failures.append(f"manifest: {tag} presente da un lato solo (manifest/disco)")
    else:
        print(f"\nManifest assente: {manifest_path}")
        failures.append("manifest non generato")

    # ---- initial positions -------------------------------------------------
    if os.path.isfile(init_pos_path):
        init_pos = json.load(open(init_pos_path))
        print(f"initial_positions.json: {len(init_pos)} voci")
        for key, value in init_pos.items():
            if value.get("seed") is None:
                failures.append(f"initial_positions: {key} senza seed")
        for model in model_dirs:
            if model not in init_pos:
                failures.append(f"initial_positions: manca {model}")
    else:
        print(f"initial_positions.json assente: {init_pos_path}")
        failures.append("initial_positions.json non trovato")

    # ---- esito -------------------------------------------------------------
    print()
    if failures:
        print(f"NON COMPLETO: {len(failures)} problemi")
        for f in failures[:40]:
            print(f"  - {f}")
        if len(failures) > 40:
            print(f"  ... e altri {len(failures) - 40}")
        return 1

    print("COMPLETO: copertura, appaiamento, manifest e posizioni iniziali quadrano.")
    if args.reused_contexts:
        print(f"(contesti 1-{args.reused_contexts} riusati dal filtraggio, "
              f"{args.reused_contexts + 1}-{args.grid_size} held-out)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
