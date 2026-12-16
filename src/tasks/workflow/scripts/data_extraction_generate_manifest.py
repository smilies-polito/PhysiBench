#!/usr/bin/env python3

import argparse
import gzip
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dataset_times
import offline_store as ostore


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate a manifest.json from simulation folders stored under /mnt."
    )
    parser.add_argument(
        "--mnt-root",
        default="/mnt",
        help="Root directory containing one folder per model.",
    )
    parser.add_argument(
        "--output",
        default=str(here / "multiscale_simulations_manifest.json"),
        help="Output manifest path.",
    )
    parser.add_argument("--selected-models", required=True,
                        help="model_selection.json: the models of the dataset (the same list "
                             "conversion and extraction use).")
    parser.add_argument("--number-of-contexts", type=int, required=True,
                        help="Released block: contexts 1..N of the shared numbering.")
    parser.add_argument("--work-dir", default=None,
                        help="Working folder of the extraction (config extraction_work_dir): "
                             "<work>/<model>/data/store and <work>/<model>/converted.json. "
                             "Default: the mount root (layout before dataset-release-export, D4).")
    parser.add_argument("--times-dir", default=None,
                        help="Times directory of the dataset (config extraction_times_dir); "
                             "default <mnt-root>/times. One row per simulation is required.")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--n-conditions", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1,
                        help="Processes, one model at a time each (change dataset-release-export).")
    parser.add_argument("--test-contexts", default=None,
                        help="TEST ONLY (task 8.1): comma-separated context numbers instead of 1..N.")
    parser.add_argument("--verify-sample", type=int, default=None,
                        help="Open and fully check only this many simulations per model (seeded sample): "
                             "their input-parameter file (seed, stimulation fields) and cell-data file "
                             "(frames). The other entries are written from the store index and the "
                             "naming conventions (seed = replicate - 1), with presence checked by "
                             "listing the folders. Default: every simulation is opened and checked.")
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="Seed of the per-model sample of --verify-sample")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def simulation_id_from_path(path: Path):
    """(initial_condition, simulation_ID, replicate) from the file name.

    initial_condition is one of the 5 shared initial populations,
    simulation_ID is the CONTEXT of the single numbering, replicate is which of the
    stochastic repetitions it is. The repetitions of one condition and one
    context are found by fixing the first two and varying replicate.
    """
    prefix = "input_parameters_"
    suffix = ".json"
    name = path.name
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Unexpected input parameters filename: {name}")
    parts = name[len(prefix):-len(suffix)].split("_")
    if len(parts) != 3:
        raise ValueError(
            f"Unexpected input parameters filename: {name}. Expected "
            f"input_parameters_<initial_condition>_<simulation_ID>_<replicate>.json")
    return int(parts[0]), int(parts[1]), int(parts[2])


def parse_model_key(model_key: str) -> Tuple[str, str, Optional[str]]:
    parts = model_key.split("_")
    if len(parts) < 2:
        raise ValueError(f"Invalid model key format: {model_key}")
    if parts[-1].startswith("V"):
        return "_".join(parts[:-1]), parts[-1], None
    if len(parts) < 3 or not parts[-2].startswith("V"):
        raise ValueError(f"Invalid model key format: {model_key}")
    return "_".join(parts[:-2]), parts[-2], parts[-1]


def expected_seed(replicate: int) -> int:
    """PhysiCell seed of a replicate: 0-based, seed = replicate - 1.

    Same convention as data_extraction_hpc.py (random_seed=replicate - 1) and
    offline_sampling.py (random_seed=replicate_idx). If it changes there, it
    changes here.
    """
    return replicate - 1


def read_seed(input_parameters: Dict[str, Any], input_path: Path) -> int:
    """The seed PhysiCell actually ran with, from random_seed.value.

    postprocess.py and convert_sampling_to_dataset.py store it as a float;
    it is returned as an int, and must be integral.
    """
    try:
        value = input_parameters["random_seed"]["value"]
    except (KeyError, TypeError):
        raise ValueError(f"{input_path}: no random_seed.value") from None
    if value is None or float(value) != int(float(value)):
        raise ValueError(f"{input_path}: random_seed.value is not an integer: {value!r}")
    return int(float(value))


# Stimulation-protocol fields every input-parameter file must carry (paper, "Resource integrity").
STIMULATION_FIELDS = ("treatment_period", "treatment_duration", "TNF_dirichlet_xmin",
                      "TNF_dirichlet_xmax", "TNF_dirichlet_ymin", "TNF_dirichlet_ymax")


def check_stimulation_fields(input_parameters: Dict[str, Any], input_path: Path) -> None:
    """Each stimulation field is present with a finite numeric value; otherwise an error naming the file."""
    for name in STIMULATION_FIELDS:
        try:
            value = float(input_parameters[name]["value"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{input_path}: stimulation field {name} missing or not numeric") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{input_path}: stimulation field {name} is not finite: {value!r}")


# Folders in the dataset root that are not models: the compute times
# of the extraction (config extraction_times_dir).
NON_MODEL_DIRS = {"times"}


def model_dir_name(reference_model: str, variant_id: str, model_id: Optional[str]) -> str:
    return f"{reference_model}_{variant_id}" if model_id is None else f"{reference_model}_{variant_id}_{model_id}"


def load_selected_models(selection_path: Path) -> List[Tuple[str, str, Optional[str]]]:
    records = load_json(selection_path)
    return [(r["reference_model"], r["variant_ID"], None if r.get("model_ID") is None else str(r["model_ID"]))
            for r in records]


def cell_frames(path: Path) -> int:
    """Number of saved frames in an exported cell file ({time: {...}})."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return len(json.load(handle))


def model_entries(job) -> List[Dict[str, Any]]:
    """Manifest entries of one selected model, in (condition, context, replicate) order."""
    (model_key, (reference_model, variant_id, model_id), mnt_root, work_root, manifest_dir, times_dir,
     expected_list, verify_sample, sample_seed) = job
    expected = set(expected_list)
    # Simulations opened and fully checked: all, or a seeded sample per model.
    if verify_sample is None:
        to_open = expected
    else:
        to_open = set(random.Random(f"{sample_seed}:{model_key}").sample(sorted(expected),
                                                                         min(verify_sample, len(expected))))

    def rel(path: Path) -> str:
        return os.path.relpath(path, manifest_dir)

    manifest: List[Dict[str, Any]] = []
    model_dir = mnt_root / model_key
    input_dir = model_dir / "data" / "input_parameters"
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Selected model {model_key}: no {input_dir}")
    bnd_path = mnt_root / reference_model / f"{variant_id}.bnd"
    cfg_path = mnt_root / reference_model / f"{variant_id}.cfg"
    missing_files = [str(p) for p in (bnd_path, cfg_path) if not p.is_file()]
    if missing_files:
        raise FileNotFoundError(f"{model_key}: missing model file(s) {missing_files}")
    cell_dir = model_dir / "data" / "cell_data"
    cell_names = set(os.listdir(cell_dir)) if cell_dir.is_dir() else set()
    work_model_dir = work_root / model_key
    index_rows = ostore.OfflineStore(ostore.dataset_store_dir(str(work_model_dir)), key="sim_id").rows

    converted_path = work_model_dir / "converted.json"
    converted = set(load_json(converted_path)["simulations"]) if converted_path.is_file() else set()

    found = {simulation_id_from_path(p): p for p in input_dir.glob("input_parameters_*.json")}
    absent = sorted(expected - set(found))
    if absent:
        raise FileNotFoundError(f"{model_key}: {len(absent)} simulation(s) of the block missing, e.g. "
                                f"(initial_condition, simulation_ID, replicate) = {absent[0]}")
    extra = sorted(set(found) - expected)
    if extra:
        raise ValueError(f"{model_key}: {len(extra)} simulation(s) outside the block, e.g. {extra[0]}")

    # One compute-time row per simulation, offline or extraction (change pre-offline-fixes, D8).
    times_csv = times_dir / f"data_extraction_hpc_time_{model_key}.csv"
    time_ids = list(dataset_times.sim_ids(str(times_csv)))
    wanted = {f"{k}_{c}_{r}" for (k, c, r) in expected}
    no_time = sorted(wanted - set(time_ids))
    if no_time:
        raise FileNotFoundError(f"{model_key}: {len(no_time)} simulation(s) without a row in {times_csv}, "
                                f"e.g. {no_time[:3]}")
    extra_time = sorted(set(time_ids) - wanted)
    if extra_time:
        raise ValueError(f"{model_key}: {len(extra_time)} row(s) of {times_csv} outside the manifest, "
                         f"e.g. {extra_time[:3]}")
    if len(time_ids) != len(wanted):
        raise ValueError(f"{model_key}: {len(time_ids) - len(wanted)} duplicate row(s) in {times_csv}")

    for (condition, simulation_id, replicate) in sorted(expected):
        input_path = found[(condition, simulation_id, replicate)]
        stem = f"{condition}_{simulation_id}_{replicate}"
        sim_name = (f"{model_key} initial_condition={condition} simulation_ID={simulation_id} "
                    f"replicate={replicate}")
        cell_path = cell_dir / f"cell_data_{stem}.json.gz"
        if cell_path.name not in cell_names:
            raise FileNotFoundError(f"{sim_name}: missing output file {cell_path}")
        row = index_rows.get(stem)
        if row is None:
            raise FileNotFoundError(f"{sim_name}: no row in the store index of {model_key}")
        stop = row["stop"]
        if stop not in ("end", "cell_cap"):
            raise ValueError(f"{sim_name}: stop {stop!r} in the store index is neither end nor cell_cap")
        try:
            n_frames = int(row["n_frames"])
        except (TypeError, ValueError):
            raise ValueError(f"{sim_name}: n_frames {row['n_frames']!r} in the store index is not an integer") from None
        if (condition, simulation_id, replicate) in to_open:
            in_file = cell_frames(cell_path)
            if in_file != n_frames:
                raise ValueError(f"{sim_name}: {in_file} frame(s) in {cell_path} but n_frames {n_frames} in the store index")
            input_parameters = load_json(input_path)
            check_stimulation_fields(input_parameters, input_path)
            seed = read_seed(input_parameters, input_path)
        else:
            seed = expected_seed(replicate)
        if seed != expected_seed(replicate):
            raise ValueError(
                f"{sim_name}: seed {seed} in {input_path} differs from "
                f"replicate - 1 = {expected_seed(replicate)}")
        manifest.append(
            {
                "reference_model": reference_model,
                "variant_ID": variant_id,
                "model_ID": model_id,
                "initial_condition": condition,
                "simulation_ID": simulation_id,
                "replicate": replicate,
                "seed": seed,
                "origin": "offline" if stem in converted else "extraction",
                "input_parameters_file": rel(input_path),
                "cell_data_file": rel(cell_path),
                "bnd_file": rel(bnd_path),
                "cfg_file": rel(cfg_path),
                "stop": stop,
                "n_frames": n_frames,
            }
        )
    return manifest


def build_manifest(
    mnt_root: Path,
    selected_models: List[Tuple[str, str, Optional[str]]],
    context_numbers: List[int],
    n_replicates: int = 3,
    n_conditions: int = 5,
    manifest_dir: Optional[Path] = None,
    times_dir: Optional[Path] = None,
    workers: int = 1,
    work_root: Optional[Path] = None,
    verify_sample: Optional[int] = None,
    sample_seed: int = 0,
) -> List[Dict[str, Any]]:
    """One entry per simulation of the released dataset, with fourteen fields.

    R3.1.b rebuttal (reviewer 3) + change offline-dataset-simulations: model
    identifiers, initial_condition, simulation_ID, replicate, seed, origin,
    input_parameters_file, cell_data_file, bnd_file, cfg_file. seed is READ from
    the simulation's input-parameter file and checked against replicate - 1.
    origin is "offline" for the simulations listed in the model's converted.json
    (written by convert_sampling_to_dataset.py), "extraction" otherwise.
    stop and n_frames come from the simulation's row in the model's store index
    (change dataset-release-export, D3; run records are not released): stop is
    "end" or "cell_cap", and n_frames must equal the number of frames in the
    exported cell file. A missing row, a bad stop or a frame mismatch is an error.

    The manifest covers exactly the dataset: the selected models only, each with
    every (initial_condition, simulation_ID, replicate) of the block. A model
    directory or model-file directory that is not selected, a missing selected
    model, a missing or extra simulation: each is an error naming the cause. A
    manifest is complete or not written at all.
    """
    if not mnt_root.exists():
        raise FileNotFoundError(f"Mount root does not exist: {mnt_root}")
    if manifest_dir is None:
        manifest_dir = mnt_root
    if work_root is None:
        work_root = mnt_root
    if times_dir is None:
        times_dir = work_root / "times"


    selected = {model_dir_name(*m): m for m in selected_models}
    families = {m[0] for m in selected_models}
    variants_by_family: Dict[str, set] = {}
    for family, variant, _ in selected_models:
        variants_by_family.setdefault(family, set()).add(variant)

    # 1. Nothing in the dataset root that is not a selected model.
    for path in sorted(p for p in mnt_root.iterdir() if p.is_dir()):
        name = path.name
        if name in selected or name in NON_MODEL_DIRS:
            continue
        if name in families:
            for f in sorted(path.iterdir()):
                variant = f.name.rsplit(".", 1)[0]
                if f.suffix not in (".bnd", ".cfg") or variant not in variants_by_family[name]:
                    raise ValueError(f"{f}: model file of a model that is not selected for the dataset")
            continue
        raise ValueError(f"{path}: directory of a model that is not selected for the dataset")

    expected = {(k, c, r) for k in range(1, n_conditions + 1) for c in context_numbers
                for r in range(1, n_replicates + 1)}
    manifest: List[Dict[str, Any]] = []

    jobs = [(model_key, selected[model_key], mnt_root, work_root, manifest_dir, times_dir, sorted(expected),
             verify_sample, sample_seed)
            for model_key in sorted(selected)]
    if workers > 1:
        with Pool(workers) as pool:
            parts = pool.map(model_entries, jobs, chunksize=1)
    else:
        parts = [model_entries(j) for j in jobs]
    for part in parts:
        manifest.extend(part)
    return manifest


def main() -> int:
    args = parse_args()

    output_path = Path(args.output).resolve()
    context_numbers = (list(range(1, args.number_of_contexts + 1)) if args.test_contexts is None
                       else [int(x) for x in args.test_contexts.split(",")])
    manifest = build_manifest(
        mnt_root=Path(args.mnt_root).resolve(),
        selected_models=load_selected_models(Path(args.selected_models)),
        context_numbers=context_numbers,
        n_replicates=args.replicates,
        n_conditions=args.n_conditions,
        manifest_dir=output_path.parent,
        times_dir=None if args.times_dir is None else Path(args.times_dir).resolve(),
        workers=args.workers,
        work_root=None if args.work_dir is None else Path(args.work_dir).resolve(),
        verify_sample=args.verify_sample,
        sample_seed=args.sample_seed,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    os.replace(tmp_path, output_path)

    print(f"Wrote {len(manifest)} manifest entries to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
