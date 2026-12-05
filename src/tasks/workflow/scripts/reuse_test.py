#!/usr/bin/env python3
"""
reuse_test.py -- test di riuso delle run offline (change offline-dataset-simulations, design D5).

Prima di convertire run offline nel dataset, si mostra che il percorso
dell'estrazione produce le stesse identiche simulazioni. Campione:
  - un modello per famiglia (7), scelto con SAMPLING_SEED;
  - 2 contesti offline per modello, scelti con SAMPLING_SEED;
  - la condizione iniziale assegnata al modello nell'offline;
  - la replica che ruota 1, 2, 3, 1, ... sulle 14 run, cosi' ogni seed di
    PhysiCell (0, 1, 2) e' provato almeno una volta.
Le 14 run si rifanno con il codice dell'estrazione (payload di
data_extraction_hpc, worker local_pool_chunk_worker, postprocess) e si
confrontano con quelle offline:
  - cell_data: identico in ogni campo e valore, senza tolleranza, con le posizioni
    a 0,01 um su entrambi i lati (cell_positions: le run offline stanno nello store,
    l'estrazione arrotonda al merge; change offline-compact-chunk-storage);
  - input_parameters: identico in ogni campo, nessuna chiave esclusa;
  - run_info (come si e' fermata, quanti frame: change offline-dataset-failures-cell-cap): identico.
Scrive reuse_test.json con l'esito per run; status "passed" solo se tutte e 14
coincidono. Va rifatto se cambiano il codice di simulazione o il container.

Le 14 run girano sullo stesso backend local-pool dell'estrazione (HPC).
"""

import argparse
import gzip
import json
import os
import shutil

from initial_positions import model_stream, load_initial_conditions
from convert_sampling_to_dataset import read_subjects_csv
from cell_positions import round_cell_data
import offline_store as ostore

N_CONTEXTS_PER_MODEL = 2


def choose_sample(subjects_rows, seed, candidate_contexts):
    """[(family, model, subject_index, condition, context_number, replicate)], 14 run.

    Modello e contesti escono da stream seedati per famiglia (model_stream), non
    da un generatore condiviso: la scelta di una famiglia non dipende dalle altre."""
    by_family = {}
    for row in subjects_rows:
        by_family.setdefault(row["family"], []).append(row)
    sample = []
    for family in sorted(by_family):
        rows = sorted(by_family[family], key=lambda r: int(r["index"]))
        rng = model_stream(seed, "reuse_test", family)
        row = rows[rng.randrange(len(rows))]
        for context in sorted(rng.sample(list(candidate_contexts), N_CONTEXTS_PER_MODEL)):
            sample.append([family, row["model"], int(row["index"]), int(row["initial_condition"]), context])
    return [tuple(s) + ((j % 3) + 1,) for j, s in enumerate(sample)]


def offline_job(subject_index, context_number, replicate):
    return f"subject_{subject_index}_context_{context_number - 1}_rep_{replicate - 1}"


def offline_runs(sampling_dir, sample):
    """{job: (cell_data, input_parameters, run_info)} delle run offline del campione
    presenti nello store, con tutti e tre i file. cell_data ricostruito dallo store
    (posizioni a 0,01 um, z = 0), gli altri due dal loro testo originale."""
    store = ostore.OfflineStore(os.path.join(sampling_dir, "store"))
    jobs = {offline_job(s[2], s[4], s[5]) for s in sample}
    out = {}
    for job, record in store.iter_records(jobs):
        files = record["files"]
        ip, ri = f"input_parameters_{job}.json", f"run_info_{job}.json"
        if ip in files and ri in files:
            out[job] = (ostore.decode_cell_data(record), json.loads(files[ip]), json.loads(files[ri]))
    return out


def first_difference(a, b, path=""):
    """Il primo campo in cui due strutture JSON differiscono, o None."""
    if type(a) != type(b):
        return f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}: present on one side only"
            d = first_difference(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def run_extraction_path(sample, args, conditions):
    """Rifa' le run del campione con il codice dell'estrazione. Ritorna
    {(family, model, cond, ctx, rep): (cell_data, input_parameters, run_info) o None},
    letti dallo store del modello (change extraction-compact-storage, D7)."""
    import data_extraction_hpc as d
    d.CONDITIONS = conditions
    d.GRID_SEED, d.SUBSAMPLE_SEED, d.N_OFFLINE, d.GRID_SIZE = args.grid_seed, args.sampling_seed, args.n_offline, args.grid_size
    d.N_REPLICATES, d.SAVE_TIME = args.replicates, args.save_time
    d.MAX_LIVE_CELLS = args.max_live_cells
    # Una cartella nuova per ogni esecuzione: con run gia' presenti l'estrazione
    # le salterebbe e il test passerebbe senza rifare niente.
    import time
    d.base_mount_path = os.path.join(os.path.abspath(args.scratch_dir), time.strftime("run_%Y%m%d_%H%M%S"))
    if os.path.exists(d.base_mount_path):
        raise SystemExit(f"{d.base_mount_path} already exists: wait a second and rerun")
    os.makedirs(d.base_mount_path)
    print(f"Reuse test runs in {d.base_mount_path}")
    d.times_dir = os.path.join(d.base_mount_path, "times")
    # Account del blocco EXTRACTION_HPC e controllo all'avvio (change two-hpc-accounts-offline).
    d.prepare_accounts(args.accounts, args.pool_script_name, preflight=not args.no_preflight)
    combos = d.planned_contexts(args.grid_seed, args.sampling_seed, args.n_offline, args.grid_size,
                                sorted({s[4] for s in sample}))
    by_model = {}
    for family, model, _, cond, ctx, rep in sample:
        by_model.setdefault((family, model), []).append((cond, ctx, rep, combos[ctx]))
    out = {}
    for (family, model), units in sorted(by_model.items()):
        os.makedirs(os.path.join(d.base_mount_path, family), exist_ok=True)
        for ext in ("bnd", "cfg"):
            shutil.copyfile(os.path.join(args.pool, family, f"{model}.{ext}"),
                            os.path.join(d.base_mount_path, family, f"{model}.{ext}"))
        model_tag = f"{family}_{model}"
        base_model_dir = os.path.join(d.base_mount_path, model_tag)
        d.run_for_one_model_local_pool(family, model, None, chunk_total=1,
                                       pool_script_name=args.pool_script_name,
                                       poll_interval_seconds=args.poll_interval, work_units=units)
        out.update({(family, model, *key): v for key, v in extraction_runs(
            base_model_dir, [(cond, ctx, rep) for cond, ctx, rep, _ in units]).items()})
    return out


def extraction_runs(base_model_dir, units):
    """{(cond, ctx, rep): (cell_data, input_parameters, run_info) o None} dallo store del
    modello: None se la run non c'e' o le manca un file."""
    stems = {f"{cond}_{ctx}_{rep}": (cond, ctx, rep) for cond, ctx, rep in units}
    store = ostore.OfflineStore(ostore.dataset_store_dir(base_model_dir), key="sim_id")
    out = {key: None for key in stems.values()}
    for stem, record in store.iter_records(stems):
        job, files = record["job"], record["files"]
        ip, ri = f"input_parameters_{job}.json", f"run_info_{job}.json"
        if ip in files and ri in files:
            out[stems[stem]] = (ostore.decode_cell_data(record), json.loads(files[ip]), json.loads(files[ri]))
    return out


def compare_run(off, ext):
    """Campi del confronto di una run: offline (cell_data, input_parameters, run_info)
    contro estrazione (stessa terna o None)."""
    if ext is None:
        return dict(cell_data_equal=False, input_parameters_equal=False, run_info_equal=False,
                    difference="extraction run produced no files")
    # round_cell_data sul lato estrazione non cambia niente se il merge ha gia'
    # arrotondato (idempotente): lo rende esplicito qui.
    cd = first_difference(off[0], round_cell_data(ext[0]))
    ipd = first_difference(off[1], ext[1])
    rid = first_difference(off[2], ext[2])
    return dict(cell_data_equal=cd is None, input_parameters_equal=ipd is None, run_info_equal=rid is None,
                difference=("cell_data " + cd) if cd else (("input_parameters " + ipd) if ipd else
                                                           (("run_info " + rid) if rid else None)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True)
    ap.add_argument("--pool", required=True, help="selected_pool (i .bnd/.cfg dei modelli del campione)")
    ap.add_argument("--initial-conditions", required=True)
    ap.add_argument("--sampling-seed", type=int, required=True)
    ap.add_argument("--grid-seed", type=int, required=True)
    ap.add_argument("--n-offline", type=int, required=True)
    ap.add_argument("--grid-size", type=int, required=True)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--save-time", type=int, default=60)
    ap.add_argument("--max-live-cells", type=int, required=True,
                    help="OFFLINE_EXTRACTION_MAX_LIVE_CELLS: lo stesso tetto dell'offline")
    ap.add_argument("--scratch-dir", required=True,
                    help="Dove scrivere le run rifatte (fuori dal dataset), in una sottocartella nuova per esecuzione")
    ap.add_argument("--output", required=True, help="reuse_test.json")
    ap.add_argument("--pool-script-name", default="extraction_pool_job.sh")
    ap.add_argument("--poll-interval", type=int, default=30)
    ap.add_argument("--accounts", required=True,
                    help="JSON del blocco EXTRACTION_HPC del config piu' remote_url dell'account di default "
                         "(change two-hpc-accounts-offline)")
    ap.add_argument("--no-preflight", action="store_true", help="SOLO TEST: salta il controllo degli account")
    ap.add_argument("--stale-minutes", type=int, default=1500)
    ap.add_argument("--test-contexts", default=None,
                    help="SOLO TEST (task 8.1): contesti fra cui scegliere invece di 1..n-offline")
    args = ap.parse_args()

    import data_extraction_hpc as d
    import pool_accounts as pa
    try:
        pa.parse_accounts(args.accounts, "EXTRACTION_HPC")
    except ValueError as e:
        ap.error(str(e))
    d.STALE_MINUTES = args.stale_minutes

    conditions = load_initial_conditions(args.initial_conditions)
    rows = read_subjects_csv(os.path.join(args.sampling_dir, "subjects.csv"))
    candidates = (range(1, args.n_offline + 1) if args.test_contexts is None
                  else [int(x) for x in args.test_contexts.split(",")])
    sample = choose_sample(rows, args.sampling_seed, candidates)
    print(f"Reuse test: {len(sample)} runs, replicates used {sorted({s[5] for s in sample})}")

    offline = offline_runs(args.sampling_dir, sample)
    missing = [s for s in sample if offline_job(s[2], s[4], s[5]) not in offline]
    if missing:
        raise SystemExit(f"Offline runs of the sample not available yet ({len(missing)} of {len(sample)}, "
                         f"e.g. {missing[0]}). Run the reuse test once they exist.")

    redone = run_extraction_path(sample, args, conditions)
    runs, passed = [], True
    for family, model, subject_index, cond, ctx, rep in sample:
        entry = {"family": family, "model": model, "subject_index": subject_index, "initial_condition": cond,
                 "context": ctx, "replicate": rep}
        entry.update(compare_run(offline[offline_job(subject_index, ctx, rep)],
                                 redone[(family, model, cond, ctx, rep)]))
        passed &= entry["cell_data_equal"] and entry["input_parameters_equal"] and entry["run_info_equal"]
        runs.append(entry)
        print(f"  {family}/{model} cond {cond} ctx {ctx} rep {rep}: "
              f"{'identical' if entry['difference'] is None else 'DIFFERENT -- ' + entry['difference']}")

    result = {"status": "passed" if passed else "failed", "sampling_seed": args.sampling_seed,
              "n_runs": len(runs), "replicates_used": sorted({r["replicate"] for r in runs}), "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=1)
    print(f"Reuse test {result['status']}: {sum(r['difference'] is None for r in runs)}/{len(runs)} identical. "
          f"Wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
