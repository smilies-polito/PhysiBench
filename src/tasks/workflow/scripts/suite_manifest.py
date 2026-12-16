"""Benchmark-suite manifest (variant_models_manifest.json).

R3.1.b rebuttal (reviewer 3): the paper's table lists five fields per model,
reference_model, variant_ID, model_ID, bnd_file and cfg_file, but cell 27 of
sensitivity_analysis.ipynb wrote only the first three. This module copies the
retained models into the suite layout and writes the manifest with all five
fields. Paths are relative to the manifest's directory, so the released archive
can be moved. A missing source file is an error, not a skipped copy: an entry
whose files do not exist would be exactly the description/content mismatch the
reviewer criticised.
"""

import json
import os
import shutil

MANIFEST_NAME = "variant_models_manifest.json"


def model_directory_name(reference_model, variant_id, model_id):
    # model_ID and directory name must be the same identifier:
    # data_extraction_hpc.parse_model_key reads the id from the directory.
    return f"{reference_model}_{variant_id}_{model_id}"


def write_suite(final, mutated_boolean_models_dir, output_models_dir):
    """Copy each retained model and write the suite manifest.

    final: ordered list of (reference_model, variant_ID); model_ID is the index.
    Source files: <mutated_boolean_models_dir>/<reference_model>/<variant_ID>.bnd|.cfg.
    Output files: <output_models_dir>/<reference_model>_<variant_ID>_<model_ID>/model.bnd|.cfg.
    Returns the manifest entries.
    """
    sources = []
    for model_id, (family, model) in enumerate(final):
        bnd = os.path.join(mutated_boolean_models_dir, family, f"{model}.bnd")
        cfg = os.path.join(mutated_boolean_models_dir, family, f"{model}.cfg")
        missing = [p for p in (bnd, cfg) if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                f"Model {family}/{model} (model_ID {model_id}): missing source "
                f"file(s) {missing}")
        sources.append((model_id, family, model, bnd, cfg))

    os.makedirs(output_models_dir, exist_ok=True)
    manifest = []
    for model_id, family, model, bnd, cfg in sources:
        directory_name = model_directory_name(family, model, model_id)
        out_dir = os.path.join(output_models_dir, directory_name)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy2(bnd, os.path.join(out_dir, "model.bnd"))
        shutil.copy2(cfg, os.path.join(out_dir, "model.cfg"))
        manifest.append({
            "reference_model": family,
            "variant_ID": model,
            "model_ID": model_id,
            "bnd_file": f"{directory_name}/model.bnd",
            "cfg_file": f"{directory_name}/model.cfg",
        })

    with open(os.path.join(output_models_dir, MANIFEST_NAME), "w") as f:
        json.dump(manifest, f, indent=4)
    return manifest
