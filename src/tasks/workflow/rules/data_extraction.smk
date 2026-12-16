# Trajectory dataset (change offline-dataset-simulations, design D9):
#   sampling -> filtering -> reuse_test -> convert_sampling_to_dataset
#            -> data_extraction_hpc -> data_extraction_generate_manifest
# The dataset models are those of model_selection.json (written by the
# filtering); the initial populations are the 5 conditions of initial_conditions.json;
# the contexts use the single numbering (extraction_contexts.json). Each rule can
# also be run alone: snakemake <rule>.

SELECTED_MODELS = config["filtering_output_dir"] + "/model_selection.json"
import json as _json_extraction
# HPC accounts of the extraction and of the reuse test (change two-hpc-accounts-offline): the
# EXTRACTION_HPC block plus remote_url of the default account, as JSON for --accounts.
EXTRACTION_ACCOUNTS = _json_extraction.dumps(dict(config["EXTRACTION_HPC"], remote_url=config["remote_url"]))
# TEST ONLY (task 8.1), all off by default (keys absent or null):
#   test_selected_models     list of the selected models instead of model_selection.json
#   (for other models of the suite use extraction_models, below)
#   test_offline_contexts    offline contexts among which the reuse test chooses (the first K)
#   test_extraction_contexts context numbers of the extraction and of the manifest (e.g. "1,2,216")
if config.get("test_selected_models"):
    SELECTED_MODELS = config["test_selected_models"]
# Other models of the suite on the same contexts: extraction_models in config.yaml is a
# list of model_ID of final_pool.csv (null = the 60 of model_selection.json). The list is
# written in extraction_models_dir, in the format of model_selection.json, and replaces it
# for conversion, extraction and manifest; the model files come from selected_pool.
# Working files, markers and exported dataset also move to extraction_models_dir, so the
# released dataset is never touched. Seeds, contexts and initial conditions are unchanged.
if config.get("extraction_models"):
    import csv as _csv_extraction, os as _os_extraction
    if config.get("test_selected_models"):
        raise ValueError("set extraction_models or test_selected_models, not both")
    _ids = [int(x) for x in config["extraction_models"]]
    if len(set(_ids)) != len(_ids):
        raise ValueError(f"extraction_models: duplicated model_ID in {_ids}")
    with open(config["filtering_output_dir"] + "/final_pool.csv") as _f:
        _suite = {int(r["model_ID"]): r for r in _csv_extraction.DictReader(_f)}
    _missing = [i for i in _ids if i not in _suite]
    if _missing:
        raise ValueError(f"extraction_models: model_ID not in final_pool.csv: {_missing}")
    _text = _json_extraction.dumps([{"reference_model": _suite[i]["family"], "variant_ID": _suite[i]["model"],
                                     "model_ID": i} for i in _ids], indent=1) + "\n"
    _base = config["extraction_models_dir"]
    config["extraction_work_dir"] = _base + "/work"
    config["extraction_times_dir"] = _base + "/work/times"
    config["extraction_done_file"] = _base + "/work/extraction.done"
    config["conversion_done_file"] = _base + "/conversion_done.json"
    config["extraction_results_dir"] = _base + "/dataset"
    SELECTED_MODELS = _base + "/model_list.json"
    _os_extraction.makedirs(_os_extraction.path.dirname(SELECTED_MODELS), exist_ok=True)
    # Rewritten only when the list changes, so that the file date stays the same.
    if not _os_extraction.path.exists(SELECTED_MODELS) or open(SELECTED_MODELS).read() != _text:
        with open(SELECTED_MODELS, "w") as _f:
            _f.write(_text)
EXPORT_DONE = (config["extraction_models_dir"] + "/dataset_export.json" if config.get("extraction_models")
               else config["release_dir"] + "/dataset_export.json")
SELECTION_FROM_POOL = bool(config.get("test_selected_models") or config.get("extraction_models"))
TEST_REUSE = (f"--test-contexts {','.join(str(c) for c in range(1, int(config['test_offline_contexts']) + 1))}"
              if config.get("test_offline_contexts") else "")
TEST_EXTRACTION = (f"--test-contexts {config['test_extraction_contexts']}"
                   if config.get("test_extraction_contexts") else "")


# Reuse test: 14 offline runs (one model per family, 2 contexts, replicate that
# rotates 1-2-3) redone with the extraction code, on the same local-pool backend
# of the HPC, and compared field by field. It depends only on the offline:
# it can be launched as soon as the runs of the sample exist.
rule reuse_test:
    input:
        sampling_done = config["sampling_done_file"],
        pool = config["selected_pool_dir"],
        initial_conditions = config["initial_conditions_file"],
        extraction_contexts = config["extraction_contexts_file"],
    output:
        result = config["reuse_test_file"],
    params:
        sampling_dir = config["sampling_dir"],
        scratch = config["reuse_test_scratch_dir"],
        sampling_seed = config["SAMPLING_SEED"],
        grid_seed = config["EXTRACTION_GRID_SEED"],
        n_offline = config["sampling_number_of_contexts"],
        grid_size = config["extraction_grid_size"],
        replicates = config.get("REPLICATES", 3),
        save_time = config["extraction_save_time"],
        max_live_cells = config["OFFLINE_EXTRACTION_MAX_LIVE_CELLS"],
        accounts = EXTRACTION_ACCOUNTS,
        pool_script_name = config.get("local_pool_extraction_script_name", "extraction_pool_job.sh"),
        poll_interval = config.get("local_pool_poll_interval", 30),
        test = TEST_REUSE,
    shell:
        """
        python workflow/scripts/reuse_test.py \\
            --sampling-dir "{params.sampling_dir}" \\
            --pool "{input.pool}" \\
            --initial-conditions "{input.initial_conditions}" \\
            --sampling-seed {params.sampling_seed} \\
            --grid-seed {params.grid_seed} \\
            --n-offline {params.n_offline} \\
            --grid-size {params.grid_size} \\
            --replicates {params.replicates} \\
            --save-time {params.save_time} \\
            --max-live-cells {params.max_live_cells} \\
            --scratch-dir "{params.scratch}" \\
            --output "{output.result}" \\
            --accounts '{params.accounts}' \\
            --pool-script-name '{params.pool_script_name}' \\
            --poll-interval {params.poll_interval} {params.test}
        """


# The offline runs of the selected models, under the assigned condition, copied
# into the dataset with the names (condition, context, replicate). It refuses to start without
# a passed reuse_test.json.
rule convert_sampling_to_dataset:
    input:
        reuse_test = config["reuse_test_file"],
        filtering = config["filtering_output_dir"],
        sampling_done = config["sampling_done_file"],
        initial_conditions = config["initial_conditions_file"],
        extraction_contexts = config["extraction_contexts_file"],
    output:
        done = config["conversion_done_file"],
    params:
        selected_models = SELECTED_MODELS,
        sampling_dir = config["sampling_dir"],
        work_dir = config["extraction_work_dir"],
        replicates = config.get("REPLICATES", 3),
        n_offline = config["sampling_number_of_contexts"],
        times_dir = config["extraction_times_dir"],
    shell:
        """
        python workflow/scripts/convert_sampling_to_dataset.py \\
            --sampling-dir "{params.sampling_dir}" \\
            --n-offline {params.n_offline} \\
            --selected-models "{params.selected_models}" \\
            --initial-conditions "{input.initial_conditions}" \\
            --reuse-test "{input.reuse_test}" \\
            --work-dir "{params.work_dir}" \\
            --times-dir "{params.times_dir}" \\
            --replicates {params.replicates} \\
            --done-marker "{output.done}"
        """


# Note: as data extraction is expensive, the output is protected. Upon changes in upstream data, or config. changes, it must be explicitly
# overwritten.
rule data_extraction_hpc:
    input:
        filtered_models = config["filtered_output_dir_flattened"],
        filtering = config["filtering_output_dir"],
        conversion = config["conversion_done_file"],
        initial_conditions = config["initial_conditions_file"],
        extraction_contexts = config["extraction_contexts_file"],
    output:
        # Only the marker (change offline-dataset-failures-cell-cap, D7): data and times
        # are not outputs, so Snakemake never deletes them (failure, resumption).
        done = config["extraction_done_file"],
    params:
        remote_user = config["remote_user"],
        remote_host = config["remote_host"],
        remote_base = config["extraction_remote_base"],
        remote_results = config["extraction_remote_results"],
        run_script = config["extraction_remote_script"],
        grid_size = config["extraction_grid_size"],
        n_contexts = config["extraction_number_of_contexts"],
        grid_seed = config["EXTRACTION_GRID_SEED"],
        subsample_seed = config["SAMPLING_SEED"],
        n_offline = config["sampling_number_of_contexts"],
        selected_models = SELECTED_MODELS,
        replicates = config.get("REPLICATES", 3),
        max_concurrent = config["extraction_max_concurrent"],
        save_time = config["extraction_save_time"],
        max_live_cells = config["OFFLINE_EXTRACTION_MAX_LIVE_CELLS"],
        max_retries = config["extraction_max_retries"],
        stale_minutes = config["extraction_stale_minutes"],
        times_dir = config["extraction_times_dir"],
        base_output_dir = config["extraction_work_dir"],
        model_files_root = config["extraction_results_dir"],
        backend = config.get("execution_backend", "local-pool"),
        # SLURM limit per family and warning margin, as in the offline (change
        # dataset-campaign-continuous-queue). Keys absent: those of the pool script.
        time_limits = (
            (f"--time-limit '{config['local_pool_extraction_time_limit']}' "
             if config.get("local_pool_extraction_time_limit") else "")
            + (f"--time-limit-slow '{config['local_pool_extraction_time_limit_slow']}' "
               if config.get("local_pool_extraction_time_limit_slow") else "")
            + (f"--slow-families '{','.join(config['local_pool_extraction_slow_families'])}' "
               if config.get("local_pool_extraction_slow_families") else "")
            + (f"--signal-margin {int(config['local_pool_extraction_signal_margin'])}"
               if config.get("local_pool_extraction_signal_margin") else "")),
        pool_script_name = config.get("local_pool_extraction_script_name", "extraction_pool_job.sh"),
        accounts = EXTRACTION_ACCOUNTS,
        poll_interval = config.get("local_pool_poll_interval", 30),
        test = TEST_EXTRACTION,
        # With the forced test list the models may not be among the filtered ones:
        # their files are taken from the selected_pool (same family/V.bnd structure).
        input_pool = (config["selected_pool_dir"] if SELECTION_FROM_POOL
                      else config["filtered_output_dir_flattened"]),
    shell:
        """
        python workflow/scripts/data_extraction_hpc.py \\
            --remote-user '{params.remote_user}' \\
            --remote-host '{params.remote_host}' \\
            --remote-base '{params.remote_base}' \\
            --remote-results '{params.remote_results}' \\
            --run-script '{params.run_script}' \\
            --grid-size {params.grid_size} \\
            --number-of-contexts {params.n_contexts} \\
            --grid-seed {params.grid_seed} \\
            --subsample-seed {params.subsample_seed} \\
            --n-offline {params.n_offline} \\
            --initial-conditions '{input.initial_conditions}' \\
            --selected-models '{params.selected_models}' \\
            --replicates {params.replicates} \\
            --max-concurrent {params.max_concurrent} \\
            --save-time {params.save_time} \\
            --max-live-cells {params.max_live_cells} \\
            --max-retries {params.max_retries} \\
            --stale-minutes {params.stale_minutes} \\
            --base-mount-path '{params.base_output_dir}' \\
            --model-files-root '{params.model_files_root}' \\
            --input-pool {params.input_pool} \\
            --times-dir '{params.times_dir}' \\
            --backend '{params.backend}' \\
            {params.time_limits} \\
            --pool-script-name '{params.pool_script_name}' \\
            --accounts '{params.accounts}' \\
            --poll-interval {params.poll_interval} \\
            --done-file '{output.done}' {params.test}
        """

# R3.5.a (change dataset-variance-decomposition): ANOVA decomposition of the variance of the
# outputs per simulation (final frame) into model, context, initial configuration,
# interactions and replicates, on the complete models. It reads the model stores.
rule variance_decomposition:
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        filtering = config["filtering_output_dir"],
        initial_conditions = config["initial_conditions_file"],
        script = "workflow/scripts/variance_decomposition.py",
        metrics = "workflow/scripts/offline_metrics.py",
    output:
        per_simulation = config["variance_decomposition_dir"] + "/per_simulation.csv.gz",
        components = config["variance_decomposition_dir"] + "/components.csv",
        run_info = config["variance_decomposition_dir"] + "/run_info.json",
    params:
        work_dir = config["extraction_work_dir"],
        selection = config["filtering_output_dir"] + "/model_selection.json",
        n_contexts = config["extraction_number_of_contexts"],
        replicates = config["REPLICATES"],
        contact_um = config["offline_filter"]["fragmentation_contact_um"],
        min_cells = config["offline_filter"]["fragmentation_min_cells"],
        workers = config["VARIANCE_DECOMPOSITION_NUM_PROCESSES"],
        out = config["variance_decomposition_dir"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/variance_decomposition.py \\
            --work-dir "{params.work_dir}" --model-selection "{params.selection}" \\
            --initial-conditions "{input.initial_conditions}" --n-contexts {params.n_contexts} \\
            --replicates {params.replicates} --contact-um {params.contact_um} --min-cells {params.min_cells} \\
            --workers {params.workers} --out "{params.out}"
        """

# R3.6.a / R1.2.b (change behavioral-heterogeneity-levels): variability, outlier
# strength and mean of the |r| per screening metric, on the 1995 / 944 / 1051 models
# (screening data) and on the 60 of the dataset (215 screening contexts and 1785
# held-out, per initial configuration), plus Spearman between the two sets of contexts.
rule behavioral_levels:
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        filtering = config["filtering_output_dir"],
        offline_per_simulation = config["offline_metrics_dir"] + "/per_simulation.csv.gz",
        initial_conditions = config["initial_conditions_file"],
        extraction_contexts = config["extraction_contexts_file"],
        script = "workflow/scripts/behavioral_levels.py",
        metrics = "workflow/scripts/offline_metrics.py",
        selection_code = "workflow/scripts/dataset_selection.py",
        decomposition_code = "workflow/scripts/variance_decomposition.py",
    output:
        suite = config["behavioral_levels_dir"] + "/suite_levels.csv",
        dataset = config["behavioral_levels_dir"] + "/dataset_levels.csv",
        ranks = config["behavioral_levels_dir"] + "/rank_comparison.csv",
        run_info = config["behavioral_levels_dir"] + "/run_info.json",
    params:
        work_dir = config["extraction_work_dir"],
        offline_filter = _json_extraction.dumps(config["offline_filter"]),
        dataset_selection = _json_extraction.dumps(config["dataset_selection"]),
        replicates = config["REPLICATES"],
        workers = config["BEHAVIORAL_LEVELS_NUM_PROCESSES"],
        out = config["behavioral_levels_dir"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/behavioral_levels.py \\
            --offline-per-simulation "{input.offline_per_simulation}" \\
            --final-pool "{input.filtering}/final_pool.csv" --recommended "{input.filtering}/recommended_models.csv" \\
            --model-selection "{input.filtering}/model_selection.json" --work-dir "{params.work_dir}" \\
            --initial-conditions "{input.initial_conditions}" --extraction-contexts "{input.extraction_contexts}" \\
            --replicates {params.replicates} --offline-filter '{params.offline_filter}' \\
            --dataset-selection '{params.dataset_selection}' --workers {params.workers} --out "{params.out}"
        """

# Suite release (change dataset-release-export, D1): the three screening files
# copied into the suite folder (the originals stay in output/).
# The pipeline writes the unzipped release; zipping and upload are done outside.
rule release_suite_files:
    input:
        suite = config["filtered_output_dir"],
        filtering = config["filtering_output_dir"],
        per_simulation = config["offline_metrics_dir"] + "/per_simulation.csv.gz",
        script = "workflow/scripts/release_suite_files.py",
    output:
        record = config["release_dir"] + "/benchmark_suite_files.json",
    shell:
        """
        python workflow/scripts/release_suite_files.py --suite-dir "{input.suite}" \\
            --final-pool "{input.filtering}/final_pool.csv" --per-simulation "{input.per_simulation}" \\
            --model-selection "{input.filtering}/model_selection.json" --record "{output.record}"
        """

# Export of the per-simulation layout from the model stores (change
# extraction-compact-storage, D8): only at release, if that format is chosen.
# The manifest is generated on the exported files.
rule export_dataset_files:
    # Change dataset-release-export (D2): two files per simulation, complete models only,
    # in parallel over the stores; the summary goes to release_dir, outside the release.
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        filtering = config["filtering_output_dir"],
        initial_conditions = config["initial_conditions_file"],
        script = "workflow/scripts/export_dataset_files.py",
    output:
        done = EXPORT_DONE,
    params:
        dataset_root = config["extraction_results_dir"],
        work_dir = config["extraction_work_dir"],
        selection = SELECTED_MODELS,
        n_contexts = config["extraction_number_of_contexts"],
        replicates = config["REPLICATES"],
        workers = config["EXPORT_NUM_PROCESSES"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/export_dataset_files.py \\
            --dataset-root "{params.dataset_root}" --work-dir "{params.work_dir}" --model-selection "{params.selection}" \\
            --initial-conditions "{input.initial_conditions}" --n-contexts {params.n_contexts} \\
            --replicates {params.replicates} --workers {params.workers} --done-file "{output.done}"
        """

rule data_extraction_generate_manifest:
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        export_done = rules.export_dataset_files.output.done,
        # model_selection.json is inside the output directory of the filtering:
        # dependency on the directory, the file is passed as a parameter.
        filtering = config["filtering_output_dir"],
    output:
        manifest = config["extraction_results_dir"] + "/multiscale_simulations_manifest.json"
    params:
        extraction_dir = config["extraction_results_dir"],
        work_dir = config["extraction_work_dir"],
        times_dir = config["extraction_times_dir"],
        selected_models = SELECTED_MODELS,
        n_contexts = config["extraction_number_of_contexts"],
        replicates = config.get("REPLICATES", 3),
        test = TEST_EXTRACTION,
        workers = config["EXPORT_NUM_PROCESSES"],
    shell:
        """
        python workflow/scripts/data_extraction_generate_manifest.py \\
            --mnt-root '{params.extraction_dir}' \\
            --work-dir '{params.work_dir}' \\
            --output '{output.manifest}' \\
            --times-dir '{params.times_dir}' \\
            --selected-models '{params.selected_models}' \\
            --number-of-contexts {params.n_contexts} \\
            --replicates {params.replicates} --workers {params.workers} {params.test}
        """
