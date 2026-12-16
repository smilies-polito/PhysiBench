#!/usr/bin/env python3
"""Example: use the PhysiBench benchmark suite.

1. Load the suite manifest (variant_models_manifest.json) and the screening results
   (final_pool.csv) of the released benchmark-suite folder.
2. Select models by reference family, optionally only the recommended ones.
3. Launch one PhysiBoSS simulation of a chosen model.

Listing models needs only the Python standard library:

    python examples/suite_models.py --suite <benchmark_suite folder> --family EGFTNF --recommended

Launching a simulation needs the PhysiBoSS build of the repository, so it is run from
src/tasks inside the PhysiBench container (the same setting as the rule run_physiboss_by_id):

    cd src/tasks
    python ../../examples/suite_models.py --suite ../../data/boolean_models/benchmark_suite \\
        --run 79 --out ../../output/examples/model_79

The stimulation protocol and the initial cells are the protocol_* and ip_* keys of
config.yaml. With --context N, the stimulation of context N of the trajectory dataset
(extraction_contexts.json) is used instead.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

RUN_SCRIPT = Path("workflow/scripts/run_physiboss_from_model.py")  # relative to src/tasks


def load_suite(suite_dir):
    """Models of the suite: one dict per model, manifest fields plus the screening flags."""
    suite_dir = Path(suite_dir)
    with open(suite_dir / "variant_models_manifest.json") as f:
        models = json.load(f)
    with open(suite_dir / "final_pool.csv", newline="") as f:
        screening = {int(row["model_ID"]): row for row in csv.DictReader(f)}
    for m in models:
        row = screening[int(m["model_ID"])]
        m["recommended"] = row["recommended"] == "True"
        m["passes_all_metrics"] = row["passes_all_metrics"] == "True"
        m["initial_condition"] = int(row["initial_condition"])
    return models


def select(models, family=None, recommended=False):
    """Models of one reference family (all families if None), optionally recommended only."""
    return [m for m in models
            if (family is None or m["reference_model"] == family)
            and (m["recommended"] or not recommended)]


def protocol_arguments(config_path, contexts_path=None, context=None):
    """Command-line arguments of run_physiboss_from_model.py for the protocol and initial cells."""
    import yaml  # in the PhysiBench environment
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    stim = {k: cfg[f"protocol_{k}"] for k in
            ("treatment_duration", "treatment_period", "xmin", "xmax", "ymin", "ymax")}
    if context is not None:
        with open(contexts_path) as f:
            ctx = {c["number"]: c for c in json.load(f)["contexts"]}[context]
        stim = {"treatment_duration": ctx["duration_fraction"],
                "treatment_period": ctx["period_fraction"],
                "xmin": ctx["xmin"], "xmax": ctx["xmax"], "ymin": ctx["ymin"], "ymax": ctx["ymax"]}
    args = []
    for k, v in stim.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    for k in ("type", "center_x", "center_y", "density", "cell_type", "mode", "length"):
        args += [f"--ip-{k.replace('_', '-')}", str(cfg[f"ip_{k}"])]
    return args


def run_model(model, suite_dir, out_dir, protocol_args):
    """Stage the model as <out>/models/<family>/<variant>.bnd|.cfg and run PhysiBoSS on it."""
    out_dir = Path(out_dir)
    stage = out_dir / "models" / model["reference_model"]
    stage.mkdir(parents=True, exist_ok=True)
    for key, ext in (("bnd_file", ".bnd"), ("cfg_file", ".cfg")):
        shutil.copyfile(Path(suite_dir) / model[key], stage / f"{model['variant_ID']}{ext}")
    cmd = [sys.executable, str(RUN_SCRIPT),
           "--base-models-dir", str(out_dir / "models"),
           "--output-dir", str(out_dir / "physiboss"),
           "--model-family", model["reference_model"],
           "--model-name", model["variant_ID"]] + protocol_args
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, help="released benchmark-suite folder")
    ap.add_argument("--family", help="reference family, e.g. EGFTNF, cell_cycle, macrophage")
    ap.add_argument("--recommended", action="store_true", help="only models recommended by the screening")
    ap.add_argument("--run", type=int, metavar="MODEL_ID", help="launch one simulation of this model")
    ap.add_argument("--out", help="output folder of the simulation (with --run)")
    ap.add_argument("--config", default="config/config.yaml", help="config.yaml (with --run)")
    ap.add_argument("--context", type=int, help="use the stimulation of this dataset context (with --run)")
    ap.add_argument("--contexts", default="../../data/simulation_dataset/extraction_contexts.json",
                    help="extraction_contexts.json (with --context)")
    a = ap.parse_args()

    models = load_suite(a.suite)
    chosen = select(models, a.family, a.recommended)
    print(f"{len(chosen)} of {len(models)} models"
          + (f" in family {a.family}" if a.family else "")
          + (" (recommended only)" if a.recommended else ""))
    for m in chosen[:10]:
        print(f"  model_ID {m['model_ID']:>4}  {m['reference_model']} {m['variant_ID']}"
              f"  recommended={m['recommended']}  {m['bnd_file']}")
    if len(chosen) > 10:
        print(f"  ... {len(chosen) - 10} more")

    if a.run is not None:
        if not a.out:
            ap.error("--run needs --out")
        model = next((m for m in models if int(m["model_ID"]) == a.run), None)
        if model is None:
            ap.error(f"no model with model_ID {a.run}")
        run_model(model, a.suite, a.out, protocol_arguments(a.config, a.contexts, a.context))


if __name__ == "__main__":
    main()
