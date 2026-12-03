#!/usr/bin/env python3
"""
convert_sampling_to_dataset.py
------------------------------
Porta nel dataset di traiettorie le simulazioni gia' eseguite durante il
filtraggio offline, per i modelli selezionati per il dataset.

Perche' esiste
--------------
I contesti 1-215 del filtraggio sono i primi 215 della numerazione unica
(doe_covering_array.numbered_contexts), e le due fasi girano con gli stessi
parametri, gli stessi seed di replica e lo stesso postprocess sul nodo. Per un
modello selezionato, le sue run offline sotto la condizione iniziale che gli e'
stata assegnata sono quindi le stesse che l'estrazione produrrebbe: riusarle
evita 60 x 215 x 3 = 38.700 simulazioni. Le altre 4 condizioni le simula
l'estrazione (change offline-dataset-simulations).

Che siano davvero le stesse lo mostra il test di riuso (reuse_test.py): senza
un reuse_test.json superato la conversione non parte.

Cosa fa
-------
Copia, senza toccarli, i due file che il postprocess ha scritto sul nodo per
ogni run offline (cell_data e input_parameters), con il nome del dataset:
  results/subject_{i}_context_{c}_rep_{r}/post_json/cell_data_<job>.json.gz
    -> <modello>/data/cell_data/cell_data_{condizione}_{c+1}_{r+1}.json.gz
Indice offline c = contesto numero c + 1; replica 0-based r = replica r + 1.
Per ogni modello scrive converted.json con l'elenco dei file copiati: il
manifest lo legge per marcare quelle simulazioni con origin "offline".
Copia anche run_info e scrive i tempi di calcolo di ogni run (dal suo
CPU_time_<job>.csv) nel file dei tempi del modello, come fa l'estrazione per
le sue (change pre-offline-fixes, D6): senza, nel dataset mancavano i tempi
dei contesti 1-215. Un sim_id gia' nel file non si riscrive.

Cosa NON fa
-----------
Non adatta e non ripara: una run mancante resta da simulare, e la simula
l'estrazione.
"""

import argparse
import json
import os
import shutil

import dataset_times

CONVERTED_FILE = "converted.json"


def load_selected_models(selection_path):
    """[(reference_model, variant_ID, model_ID)] da model_selection.json."""
    with open(selection_path) as f:
        records = json.load(f)
    return [(r["reference_model"], r["variant_ID"], None if r.get("model_ID") is None else str(r["model_ID"]))
            for r in records]


def model_dir_name(family, variant, model_id):
    return f"{family}_{variant}" if model_id is None else f"{family}_{variant}_{model_id}"


SUBJECTS_HEADER = ["index", "family", "model", "interface", "initial_condition"]  # = offline_sampling.SUBJECTS_HEADER


def read_subjects_csv(path):
    """subjects.csv nel formato con intestazione (offline_sampling.write_subjects_csv).
    Letto qui senza importare offline_sampling, che si porta dietro scipy."""
    import csv
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != SUBJECTS_HEADER:
            raise SystemExit(f"{path}: header {header}, expected {SUBJECTS_HEADER} (old format?)")
        return [dict(zip(SUBJECTS_HEADER, row)) for row in reader if row]


def require_passed_reuse_test(path):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"Reuse test result {path!r} not found: run reuse_test.py first. Nothing converted.")
    with open(path) as f:
        result = json.load(f)
    if result.get("status") != "passed":
        raise SystemExit(f"Reuse test {path} has status {result.get('status')!r}, not 'passed'. Nothing converted.")


def offline_job_name(subject_idx, ctx_idx, rep_idx):
    """Lo stesso schema di offline_sampling._job_name."""
    return f"subject_{subject_idx}_context_{ctx_idx}_rep_{rep_idx}"


def convert_model(subject_idx, condition, model_key, n_offline, result_dir, dataset_root, n_replicates,
                  dry_run=False, times_dir=None):
    """Copia le run offline di un modello. Ritorna (copiate, mancanti)."""
    data_dir = os.path.join(dataset_root, model_key, "data")
    cell_dir = os.path.join(data_dir, "cell_data")
    ip_dir = os.path.join(data_dir, "input_parameters")
    ri_dir = os.path.join(data_dir, "run_info")
    if not dry_run:
        os.makedirs(cell_dir, exist_ok=True)
        os.makedirs(ip_dir, exist_ok=True)
        os.makedirs(ri_dir, exist_ok=True)

    if not dry_run:
        times_csv = dataset_times.times_csv_path(times_dir, model_key)
    copied, missing = [], []
    # Indice offline c = contesto c + 1 della numerazione unica (i primi n_offline).
    # Non si rilegge contexts.pickle: e' scritto da offline_sampling eseguito come
    # __main__ e un altro script non lo riapre.
    for ctx_idx in range(n_offline):
        context_id = ctx_idx + 1
        for rep_idx in range(n_replicates):
            job = offline_job_name(subject_idx, ctx_idx, rep_idx)
            post = os.path.join(result_dir, job, "post_json")
            cell_src = os.path.join(post, f"cell_data_{job}.json.gz")
            ip_src = os.path.join(post, f"input_parameters_{job}.json")
            # Come si e' fermata e quanti frame ha (change offline-dataset-failures-cell-cap, D4).
            ri_src = os.path.join(post, f"run_info_{job}.json")
            # Tempi di calcolo della run (change pre-offline-fixes, D6).
            cpu_src = os.path.join(post, f"CPU_time_{job}.csv")
            stem = f"{condition}_{context_id}_{rep_idx + 1}"
            if not (os.path.isfile(cell_src) and os.path.isfile(ip_src) and os.path.isfile(ri_src)
                    and os.path.isfile(cpu_src)):
                missing.append(stem)
                continue
            if not dry_run:
                # cell_data per ultimo: e' il file che dice "simulazione presente".
                shutil.copyfile(ip_src, os.path.join(ip_dir, f"input_parameters_{stem}.json"))
                shutil.copyfile(ri_src, os.path.join(ri_dir, f"run_info_{stem}.json"))
                shutil.copyfile(cell_src, os.path.join(cell_dir, f"cell_data_{stem}.json.gz"))
                # Anche per le run gia' copiate prima, se il loro sim_id manca (D7: niente doppioni).
                dataset_times.append_times_row(times_csv, {"job_name": job, "sim_id": stem,
                                                           **dataset_times.parse_cpu_time_csv(cpu_src)})
            copied.append(stem)

    if not dry_run:
        dataset_times.update_total_row(times_csv)
        record = {"origin": "offline", "initial_condition": condition, "subject_index": subject_idx,
                  "simulations": copied}
        tmp = os.path.join(dataset_root, model_key, f"{CONVERTED_FILE}.tmp")
        with open(tmp, "w") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, os.path.join(dataset_root, model_key, CONVERTED_FILE))
    return copied, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True,
                    help="Directory del sampling (subjects.csv, results/)")
    ap.add_argument("--n-offline", type=int, required=True,
                    help="sampling_number_of_contexts (215): i contesti offline sono 1..n-offline")
    ap.add_argument("--selected-models", required=True,
                    help="model_selection.json: i modelli selezionati per il dataset")
    ap.add_argument("--initial-conditions", required=True,
                    help="initial_conditions.json: si controlla che le condizioni dei subject esistano")
    ap.add_argument("--reuse-test", required=True, help="reuse_test.json: deve avere status 'passed'")
    ap.add_argument("--dataset-root", required=True,
                    help="Radice del dataset di traiettorie (una directory per modello)")
    ap.add_argument("--times-dir", required=True,
                    help="Cartella dei tempi del dataset (config extraction_times_dir): una riga per run copiata")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--done-marker", default=None,
                    help="File scritto a conversione finita (output della regola Snakemake)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Verifica corrispondenze e riporta, senza scrivere nulla")
    args = ap.parse_args()

    require_passed_reuse_test(args.reuse_test)
    from initial_positions import load_initial_conditions
    conditions = load_initial_conditions(args.initial_conditions)

    subjects = {(row["family"], row["model"]): (int(row["index"]), int(row["initial_condition"]))
                for row in read_subjects_csv(os.path.join(args.sampling_dir, "subjects.csv"))}
    result_dir = os.path.join(args.sampling_dir, "results")
    models = load_selected_models(args.selected_models)

    print(f"{len(models)} modelli selezionati, {args.n_offline} contesti offline, {args.replicates} repliche "
          f"-> fino a {args.n_offline * args.replicates} simulazioni riusate per modello (condizione assegnata)")

    total_copied = total_missing = 0
    summary = []
    for family, variant, model_id in models:
        model_key = model_dir_name(family, variant, model_id)
        if (family, variant) not in subjects:
            raise SystemExit(f"{model_key}: not among the offline subjects; the selected list and "
                             f"subjects.csv do not match.")
        subject_idx, condition = subjects[(family, variant)]
        if condition not in conditions:
            raise SystemExit(f"{model_key}: condition {condition} is not in {args.initial_conditions}")
        copied, missing = convert_model(subject_idx, condition, model_key, args.n_offline, result_dir,
                                        args.dataset_root, args.replicates, dry_run=args.dry_run,
                                        times_dir=args.times_dir)
        total_copied += len(copied)
        total_missing += len(missing)
        summary.append({"model": model_key, "initial_condition": condition, "copied": len(copied),
                        "missing": missing})
        note = "" if not missing else f", {len(missing)} mancanti ({missing[0]}...) da simulare"
        print(f"  {model_key} (condizione {condition}): {len(copied)} copiate{note}")

    print(f"\nTotale: {total_copied} copiate, {total_missing} mancanti (le simula l'estrazione)")
    if args.dry_run:
        print("(dry run: nessun file scritto)")
    elif args.done_marker:
        os.makedirs(os.path.dirname(os.path.abspath(args.done_marker)), exist_ok=True)
        with open(args.done_marker, "w") as f:
            json.dump({"copied": total_copied, "missing": total_missing, "models": summary}, f, indent=1)


if __name__ == "__main__":
    main()
