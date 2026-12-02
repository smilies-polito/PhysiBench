#!/usr/bin/env python3
"""
convert_sampling_to_dataset.py
------------------------------
Porta nel dataset di traiettorie le simulazioni gia' eseguite durante il
filtraggio offline, per i modelli selezionati per l'estrazione.

Perche' esiste
--------------
I 215 contesti del filtraggio sono un sottoinsieme letterale dei 2000 della
griglia di estrazione, e le due fasi girano con gli stessi identici parametri
di simulazione (dominio, durata, intervallo di salvataggio) e gli stessi tre
seed di replica. Le run del filtraggio per i 60 modelli selezionati sono
quindi fisicamente intercambiabili con quelle che l'estrazione produrrebbe
per quegli stessi contesti: riusarle evita di rieseguire 60 x 215 x 3 =
38.700 simulazioni, il 10.75% del dataset.

Cosa NON fa
-----------
Non adatta e non ripara: una run che non corrisponde esattamente a quello che
l'estrazione avrebbe usato viene scartata, e il suo contesto resta da
simulare. Aggiustare una run divergente e' il modo in cui una simulazione
sottilmente diversa entra nel dataset sembrando identica alle altre.

Numerazione
-----------
Le simulazioni sono indirizzate da (simulation_ID, replicate): il contesto va
da 1 a 2000 e la replica da 1 a 3. I contesti gia' simulati dal filtraggio
prendono 1-215, quelli coperti dall'estrazione 216-2000, cosi' la provenienza
si legge dal numero di contesto. Le tre repliche di un contesto sono la
stessa quadrupla con replica diversa: aggregabili quando serve un riassunto,
separabili quando serve isolare la variabilita' stocastica.
"""

import argparse
import csv
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "..", "..", "hpc_setup_helper", "tools"))


def load_subjects(subjects_csv):
    """(family, model) -> (indice del subject, dict della posizione iniziale).

    Stesso formato scritto da Subjects.toCSV() in offline_sampling.py:
    i,type,cx,cy,density,cell_type,mode,length,family,model,seed
    """
    subjects = {}
    with open(subjects_csv) as f:
        for row in csv.reader(f):
            if not row:
                continue
            subjects[(row[8], row[9])] = (
                int(row[0]),
                {
                    "type": row[1],
                    "center": [float(row[2]), float(row[3])],
                    "density": float(row[4]),
                    "cell_type": row[5],
                    "mode": row[6],
                    "length": float(row[7]),
                    "seed": int(row[10]) if len(row) > 10 and row[10] not in ("None", "") else None,
                },
            )
    return subjects


def initial_positions_match(released, sampled):
    """La popolazione cellulare iniziale deve essere la stessa, seed incluso.

    Il seed governa QUALI posizioni del reticolo sono occupate: due
    configurazioni con la stessa geometria ma seed diverso hanno lo stesso
    numero di cellule in posti diversi, e il manifest non mostrerebbe la
    differenza.
    """
    if released is None or sampled is None:
        return False, "initial position missing on one side"
    for key in ("type", "cell_type", "mode"):
        if str(released.get(key)) != str(sampled.get(key)):
            return False, f"{key}: {released.get(key)!r} != {sampled.get(key)!r}"
    for key in ("density", "length"):
        if abs(float(released.get(key, float("nan"))) - float(sampled.get(key, float("nan")))) > 1e-9:
            return False, f"{key}: {released.get(key)} != {sampled.get(key)}"
    rc, sc = list(released.get("center", [])), list(sampled.get("center", []))
    if len(rc) != len(sc) or any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(rc, sc)):
        return False, f"center: {rc} != {sc}"
    if released.get("seed") != sampled.get("seed"):
        return False, f"seed: {released.get('seed')!r} != {sampled.get('seed')!r}"
    return True, ""


def context_to_input_parameters(context, replicate_seed, max_time):
    """I parametri del contesto, con gli stessi nomi di campo che l'estrazione
    scrive negli input_parameters_<sim_id>.json (vedi postprocess.py).

    Periodo e durata sono i MINUTI dati al simulatore, come nell'estrazione: i
    contesti sono frazioni (change unify-context-ranges), convertite con la stessa
    regola usata per scrivere l'XML (stimulation_minutes)."""
    from simulation_model_protocol import stimulation_minutes
    p = context.protocol
    if getattr(p, "absolute", False):
        period, duration = float(p.treatment_period), float(p.treatment_duration)
    else:
        period, duration = stimulation_minutes(p.treatment_period, p.treatment_duration, max_time)
    return {
        "treatment_duration": {"value": float(duration), "path": "user_parameters/treatment_duration"},
        "treatment_period": {"value": float(period), "path": "user_parameters/treatment_period"},
        "TNF_dirichlet_xmin": {"value": float(p.xmin), "path": "user_parameters/TNF_dirichlet_xmin"},
        "TNF_dirichlet_xmax": {"value": float(p.xmax), "path": "user_parameters/TNF_dirichlet_xmax"},
        "TNF_dirichlet_ymin": {"value": float(p.ymin), "path": "user_parameters/TNF_dirichlet_ymin"},
        "TNF_dirichlet_ymax": {"value": float(p.ymax), "path": "user_parameters/TNF_dirichlet_ymax"},
        "random_seed": {"value": float(replicate_seed), "path": "random_seed"},
    }


def convert_model(subject_idx, model_key, initial_position, contexts, result_dir,
                  dataset_root, n_replicates, max_time, save_interval, dry_run=False):
    """Converte le run del filtraggio di un modello. Ritorna (ammesse, scartate)."""
    import postprocess

    data_dir = os.path.join(dataset_root, model_key, "data")
    cell_dir = os.path.join(data_dir, "cell_data")
    ip_dir = os.path.join(data_dir, "input_parameters")
    if not dry_run:
        os.makedirs(cell_dir, exist_ok=True)
        os.makedirs(ip_dir, exist_ok=True)

    admitted, skipped = [], []
    for ctx_idx, context in enumerate(contexts):
        for rep_idx in range(n_replicates):
            job = f"subject_{subject_idx}_context_{ctx_idx}_rep_{rep_idx}"
            sim_output = os.path.join(result_dir, job, "output")

            # I numeri rilasciati partono da 1: contesto 1-215, replica 1-3.
            context_id = ctx_idx + 1
            replicate = rep_idx + 1

            if not os.path.isdir(sim_output):
                skipped.append((context_id, replicate, "no simulation output"))
                continue
            if not any(n.endswith("_cells.mat") for n in os.listdir(sim_output)):
                skipped.append((context_id, replicate, "output directory has no cell data"))
                continue

            if dry_run:
                admitted.append((context_id, replicate))
                continue

            base = os.path.join(cell_dir, f"cell_data_{context_id}_{replicate}")
            ok = postprocess._cell_data_to_json_gz(base, sim_output, max_time, save_interval)
            if not ok:
                skipped.append((context_id, replicate, "conversion failed"))
                continue

            with open(os.path.join(ip_dir, f"input_parameters_{context_id}_{replicate}.json"), "w") as f:
                json.dump(context_to_input_parameters(context, rep_idx, max_time), f, indent=2)
            admitted.append((context_id, replicate))

    return admitted, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True,
                    help="Directory del sampling (contiene subjects.csv, contexts.pickle, results/)")
    ap.add_argument("--initial-positions", required=True,
                    help="initial_positions.json prodotto dalla selezione dei modelli")
    ap.add_argument("--dataset-root", required=True,
                    help="Radice del dataset di traiettorie (una directory per modello)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--max-time", type=float, default=2160.0)
    ap.add_argument("--save-interval", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true",
                    help="Verifica corrispondenze e riporta, senza scrivere nulla")
    args = ap.parse_args()

    subjects = load_subjects(os.path.join(args.sampling_dir, "subjects.csv"))
    with open(os.path.join(args.sampling_dir, "contexts.pickle"), "rb") as f:
        contexts = pickle.load(f)
    with open(args.initial_positions) as f:
        released = json.load(f)
    result_dir = os.path.join(args.sampling_dir, "results")

    print(f"{len(released)} modelli selezionati, {len(contexts)} contesti, "
          f"{args.replicates} repliche -> {len(contexts) * args.replicates} simulazioni per modello")

    total_admitted = total_skipped = 0
    for model_key, released_ip in sorted(released.items()):
        # model_key: {family}_{variant}_{model_id}
        parts = model_key.rsplit("_", 1)
        family_variant = parts[0].rsplit("_", 1)
        if len(family_variant) != 2:
            print(f"  {model_key}: chiave non interpretabile, saltato")
            continue
        family, variant = family_variant

        if (family, variant) not in subjects:
            print(f"  {model_key}: nessun subject corrispondente nel sampling, saltato")
            continue
        subject_idx, sampled_ip = subjects[(family, variant)]

        same, why = initial_positions_match(released_ip, sampled_ip)
        if not same:
            # Popolazione iniziale diversa: TUTTE le run di questo modello sono
            # inutilizzabili, non solo alcune. Si scarta il modello intero.
            print(f"  {model_key}: popolazione iniziale diversa da quella del sampling ({why}) "
                  f"-- nessuna run riusata, tutti i contesti da simulare")
            total_skipped += len(contexts) * args.replicates
            continue

        admitted, skipped = convert_model(
            subject_idx, model_key, released_ip, contexts, result_dir,
            args.dataset_root, args.replicates, args.max_time, args.save_interval,
            dry_run=args.dry_run)
        total_admitted += len(admitted)
        total_skipped += len(skipped)
        note = "" if not skipped else f", {len(skipped)} scartate ({skipped[0][2]}...)"
        print(f"  {model_key}: {len(admitted)} ammesse{note}")

    print(f"\nTotale: {total_admitted} ammesse, {total_skipped} da simulare")
    if args.dry_run:
        print("(dry run: nessun file scritto)")


if __name__ == "__main__":
    main()
