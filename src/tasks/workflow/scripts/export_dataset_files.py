#!/usr/bin/env python3
"""
export_dataset_files.py
-----------------------
Scrive dagli store dei modelli il layout per simulazione del dataset (change
extraction-compact-storage, D8), solo alla release e solo se si sceglie quel
formato:

  <dataset>/<modello>/data/cell_data/cell_data_<sim_id>.json.gz
  <dataset>/<modello>/data/input_parameters/input_parameters_<sim_id>.json
  <dataset>/<modello>/data/run_info/run_info_<sim_id>.json

con sim_id = <condizione>_<contesto>_<replica>. cell_data con lo stesso scrittore
dello store (posizioni a 0,01 um), gli altri due il testo salvato. I file gia'
presenti con lo stesso contenuto si saltano: si puo' fermare e rilanciare. Il
manifest delle traiettorie si genera dopo, sui file esportati.

Uso:
  python export_dataset_files.py --dataset-root ../../data/simulation_dataset [--models m1 m2] [--done-file F]
"""

import argparse
import json
import os
import sys
import time

import offline_store as ostore


def export_model(model_dir):
    """(simulazioni, file scritti) di un modello."""
    store = ostore.OfflineStore(ostore.dataset_store_dir(model_dir), key="sim_id")
    data_dir = os.path.join(model_dir, "data")
    n_sims = n_files = 0
    for _, record in store.iter_records():
        n_files += ostore.write_dataset_files(record, data_dir)
        n_sims += 1
    return n_sims, n_files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, help="Radice del dataset (una cartella per modello)")
    ap.add_argument("--models", nargs="*", default=None, help="Solo questi modelli (default: tutti quelli con uno store)")
    ap.add_argument("--done-file", default=None, help="Scritto a export finito (output della regola Snakemake)")
    args = ap.parse_args()

    models = args.models or sorted(
        m for m in os.listdir(args.dataset_root)
        if os.path.isdir(ostore.dataset_store_dir(os.path.join(args.dataset_root, m))))
    if not models:
        raise SystemExit(f"Nessun modello con uno store sotto {args.dataset_root}")
    t0 = time.time()
    summary = {}
    for k, m in enumerate(models, 1):
        n_sims, n_files = export_model(os.path.join(args.dataset_root, m))
        summary[m] = {"simulations": n_sims, "files_written": n_files}
        print(f"[export] {k}/{len(models)} {m}: {n_sims:,} simulazioni, {n_files:,} file scritti "
              f"({time.time() - t0:.0f} s)", flush=True)
    if args.done_file:
        tmp = args.done_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"models": summary}, f, indent=1)
        os.replace(tmp, args.done_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
