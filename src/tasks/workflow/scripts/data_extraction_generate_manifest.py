#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def simulation_id_from_path(path: Path):
    """(simulation_ID, replicate) dal nome del file.

    simulation_ID identifica il CONTESTO (1..grid size), replicate quale delle
    ripetizioni stocastiche di quel contesto e' (1..n). La forma del dataset e'
    "N contesti ripetuti r volte", non un elenco piatto di simulazioni scorrelate,
    e l'indirizzamento lo rispecchia: le ripetizioni di un contesto si trovano
    fissando simulation_ID e variando replicate. Chi aggrega su repliche non deve
    decodificare niente, e chi vuole isolare la variabilita' stocastica nemmeno.
    """
    prefix = "input_parameters_"
    suffix = ".json"
    name = path.name
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Unexpected input parameters filename: {name}")
    stem = name[len(prefix):-len(suffix)]
    parts = stem.split("_")
    if len(parts) != 2:
        raise ValueError(
            f"Unexpected input parameters filename: {name}. Expected "
            f"input_parameters_<simulation_ID>_<replicate>.json")
    return int(parts[0]), int(parts[1])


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


def build_manifest(
    mnt_root: Path,
    manifest_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """One entry per simulation, with ten fields.

    R3.1.b rebuttal (reviewer 3): the paper says the trajectory manifest links
    each simulation to its model, context, stochastic seed, input-parameter
    file and output file. On top of the seven earlier fields (model
    identifiers, simulation_ID, replicate, bnd_file, cfg_file) each entry now
    records seed, input_parameters_file and cell_data_file. replicate and seed
    are distinct fields: seed is READ from the simulation's input-parameter
    file, not derived from replicate, and checked against expected_seed.

    All paths are relative to manifest_dir (the directory the manifest is
    written to; default mnt_root). Any missing file or inconsistent seed is an
    error naming the simulation: a manifest is complete or not written at all.
    """
    if not mnt_root.exists():
        raise FileNotFoundError(f"Mount root does not exist: {mnt_root}")
    if manifest_dir is None:
        manifest_dir = mnt_root

    def rel(path: Path) -> str:
        return os.path.relpath(path, manifest_dir)

    manifest: List[Dict[str, Any]] = []

    for model_dir in sorted(path for path in mnt_root.iterdir() if path.is_dir()):
        input_dir = model_dir / "data" / "input_parameters"
        if not input_dir.is_dir():
            continue

        reference_model, variant_id, model_id = parse_model_key(model_dir.name)

        # Il .bnd/.cfg del modello Boolean -- NON le posizioni iniziali, che
        # restano solo in initial_positions.json (una per modello, elencata li'
        # e non ripetuta per ogni simulazione). data_extraction_hpc.py
        # (load_initial_positions) copia il .bnd/.cfg in
        # mnt_root/<reference_model>/<variant_ID>.bnd|.cfg: stesso file per ogni
        # model_ID/simulation_ID di quella (reference_model, variant_ID).
        bnd_path = mnt_root / reference_model / f"{variant_id}.bnd"
        cfg_path = mnt_root / reference_model / f"{variant_id}.cfg"
        cell_dir = model_dir / "data" / "cell_data"

        for input_path in sorted(input_dir.glob("input_parameters_*.json")):
            simulation_id, replicate = simulation_id_from_path(input_path)
            sim_name = (f"{model_dir.name} simulation_ID={simulation_id} "
                        f"replicate={replicate}")

            missing = [str(p) for p in (bnd_path, cfg_path) if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"{sim_name}: missing model file(s) {missing}")

            cell_path = cell_dir / f"cell_data_{simulation_id}_{replicate}.json.gz"
            if not cell_path.is_file():
                raise FileNotFoundError(f"{sim_name}: missing output file {cell_path}")

            seed = read_seed(load_json(input_path), input_path)
            if seed != expected_seed(replicate):
                raise ValueError(
                    f"{sim_name}: seed {seed} in {input_path} differs from "
                    f"replicate - 1 = {expected_seed(replicate)}")

            manifest.append(
                {
                    "reference_model": reference_model,
                    "variant_ID": variant_id,
                    "model_ID": model_id,
                    "simulation_ID": simulation_id,
                    "replicate": replicate,
                    "seed": seed,
                    "input_parameters_file": rel(input_path),
                    "cell_data_file": rel(cell_path),
                    "bnd_file": rel(bnd_path),
                    "cfg_file": rel(cfg_path),
                }
            )

    manifest.sort(
        key=lambda entry: (
            entry["reference_model"],
            entry["variant_ID"],
            "" if entry["model_ID"] is None else entry["model_ID"],
            entry["simulation_ID"],
            entry["replicate"],
        )
    )
    return manifest


def main() -> int:
    args = parse_args()

    output_path = Path(args.output).resolve()
    manifest = build_manifest(
        mnt_root=Path(args.mnt_root).resolve(),
        manifest_dir=output_path.parent,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(f"Wrote {len(manifest)} manifest entries to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
