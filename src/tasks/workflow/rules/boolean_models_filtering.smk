# 1- Run sampling required for sensitivity analysis
# NOTE (Start-and-Stop Resumption):
# offline_sampling.py persists subjects.csv and contexts.pickle with embedded seeds,
# skips already completed simulations in results/, and writes evaluation tables atomically.
# If interrupted with Ctrl+C, re-run with:
#   snakemake -R sampling --keep-incomplete
# to resume completed simulation jobs and evaluations cleanly without data corruption.
import json as _json_offline

# Account HPC dell'offline (change two-hpc-accounts-offline): il blocco OFFLINE_HPC piu'
# remote_url dell'account di default, in JSON per offline_sampling.py --accounts.
OFFLINE_ACCOUNTS = _json_offline.dumps(dict(config["OFFLINE_HPC"], remote_url=config["remote_url"]))

rule sampling:
    input:
        pool = config["selected_pool_dir"],
        initial_conditions = config["initial_conditions_file"],
        extraction_contexts = config["extraction_contexts_file"],
    output:
        # Solo il marker: la cartella dei risultati non e' un output, cosi' Snakemake
        # non la cancella mai (fallimento, --rerun-incomplete). Change
        # offline-dataset-failures-cell-cap, D7.
        done = config["sampling_done_file"],
    params:
        sampling_dir = config["sampling_dir"],
        n_contexts = config["sampling_number_of_contexts"],
        # Il numero di modelli viene dal pool e si controlla contro
        # interfacce x MUTATION.N (change offline-dataset-simulations, D8).
        mutants_per_interface = config["MUTATION"]["N"],
        use_remote = "--use-remote" if config.get("use_remote", False) else "",
        # Fix: Added single quotes around the config values
        remote_url = lambda wildcards: f"--remote-url '{config['remote_url']}'" if config.get("remote_url") else "",
        remote_results = lambda wildcards: f"--remote-results-path '{config['remote_results_path']}'" if config.get("remote_results_path") else "",
        remote_failed = lambda wildcards: f"--remote-failed-path '{config['remote_failed_path']}'" if config.get("remote_failed_path") else "",
        remote_temp = lambda wildcards: f"--remote-temp-path '{config['remote_temp_path']}'" if config.get("remote_temp_path") else "",
        max_jobs_stop = config.get("max_jobs_stop", 480),
        max_jobs_resume = config.get("max_jobs_resume", 210),
        hpc_script_name = config.get("hpc_script_name", ""),
        backend = config.get("execution_backend", "local-pool"),
        chunk_total = config.get("local_pool_sampling_chunk_total", config.get("local_pool_chunk_total", 10)),
        pool_script_name = config.get("local_pool_sampling_script_name", "sampling_pool_job.sh"),
        accounts = OFFLINE_ACCOUNTS,
        # Limite SLURM per chunk (decisione dell'utente del 2026-12-03): vedi config.
        time_limits = (
            (f"--time-limit '{config['local_pool_sampling_time_limit']}' "
             if config.get("local_pool_sampling_time_limit") else "")
            + (f"--time-limit-slow '{config['local_pool_sampling_time_limit_slow']}' "
               if config.get("local_pool_sampling_time_limit_slow") else "")
            + (f"--slow-families '{','.join(config['local_pool_sampling_slow_families'])}' "
               if config.get("local_pool_sampling_slow_families") else "")
            + (f"--signal-margin {int(config['local_pool_sampling_signal_margin'])} "
               if config.get("local_pool_sampling_signal_margin") else "")
        ),
        poll_interval = config.get("local_pool_poll_interval", 30),
        sampling_seed = config["SAMPLING_SEED"],
        extraction_grid_seed = config["EXTRACTION_GRID_SEED"],
        replicates = config.get("REPLICATES", 3),
        max_live_cells = config["OFFLINE_EXTRACTION_MAX_LIVE_CELLS"],
        # Range di subject di QUESTO sito. Con entrambi a null il run copre tutto,
        # esattamente come prima. Servono a dividere il filtraggio fra due cluster
        # SENZA dividere la cartella del pool: entrambi enumerano tutti i subject
        # (numerazione globale), ciascuno sottomette il proprio range.
        subject_range = (
            (f"--subject-start {config['sampling_subject_start']} "
             if config.get("sampling_subject_start") is not None else "")
            + (f"--subject-end {config['sampling_subject_end']} "
               if config.get("sampling_subject_end") is not None else "")
        ),
        # SOLO TEST (task 8.1), spenti di default (chiavi assenti o null).
        test_options = (
            (f"--test-subjects {config['test_offline_subjects']} "
             if config.get("test_offline_subjects") else "")
            + (f"--test-contexts {config['test_offline_contexts']} "
               if config.get("test_offline_contexts") else "")
        ),
    shell:
        """
        python workflow/scripts/offline_sampling.py \
            {params.n_contexts} \
            "{input.pool}" \
            "{params.sampling_dir}" \
            --done-file "{output.done}" \
            --initial-conditions "{input.initial_conditions}" \
            --mutants-per-interface {params.mutants_per_interface} \
            {params.use_remote} \
            {params.remote_url} \
            {params.remote_results} \
            {params.remote_failed} \
            {params.remote_temp} \
            --max-jobs-stop "{params.max_jobs_stop}" \
            --max-jobs-resume "{params.max_jobs_resume}" \
            --remote-script-name "{params.hpc_script_name}" \
            --backend "{params.backend}" \
            --chunk-total "{params.chunk_total}" \
            --pool-script-name "{params.pool_script_name}" \
            --accounts '{params.accounts}' \
            --poll-interval "{params.poll_interval}" \
            --sampling-seed "{params.sampling_seed}" \
            --extraction-grid-seed "{params.extraction_grid_seed}" \
            --replicates "{params.replicates}" \
            --max-live-cells {params.max_live_cells} \
            {params.time_limits} {params.subject_range} {params.test_options}
        """

# Quattro metriche con soglia, flag recommended (OR) e passes_all_metrics (AND) su tutti i 1995 modelli
# (change offline-filter-spatial-metrics). Ogni chiave di offline_filter e' obbligatoria:
# una chiave mancante o vuota arriva vuota e il notebook si ferma con un errore che la
# nomina. Senza --allow-errors un errore nel notebook fa fallire la regola, e Snakemake
# toglie le cartelle di output incomplete.
_OFFLINE_FILTER = config.get("offline_filter") or {}

def _filter_param(key):
    v = _OFFLINE_FILTER.get(key)
    return "" if v is None else v

# Scelta dei modelli del dataset (change dataset-model-selection): anche qui le
# chiavi sono obbligatorie; passate al notebook in JSON.
DATASET_SELECTION = _json_offline.dumps(config.get("dataset_selection") or {})

rule offline_metrics:
    # Change offline-filter-spatial-metrics (D1): cellule al frame 0; vive (anche per
    # settore), baricentro, aggregati e allungamento al frame finale di ogni simulazione dello store dell'offline, una riga
    # per simulazione, senza soglie.
    # Riprendibile: le parti per tentativo in <offline_metrics_dir>/parts/<id dei parametri> restano.
    input:
        sampling_done = config["sampling_done_file"],
    output:
        per_simulation = config["offline_metrics_dir"] + "/per_simulation.csv.gz",
        parameters = config["offline_metrics_dir"] + "/parameters.json",
    params:
        store = config["sampling_dir"] + "/store",
        subjects = config["sampling_dir"] + "/subjects.csv",
        n_contexts = config["sampling_number_of_contexts"],
        replicates = config.get("REPLICATES", 3),
        output_dir = config["offline_metrics_dir"],
        workers = config.get("offline_metrics_workers", 16),
        contact_um = _filter_param("fragmentation_contact_um"),
        min_cells = _filter_param("fragmentation_min_cells"),
    shell:
        """
        python workflow/scripts/offline_metrics.py compute \
            --store "{params.store}" \
            --subjects "{params.subjects}" \
            --n-contexts {params.n_contexts} \
            --replicates {params.replicates} \
            --output-dir "{params.output_dir}" \
            --contact-um "{params.contact_um}" \
            --min-cells "{params.min_cells}" \
            --workers {params.workers}
        """

rule filtering:
    input:
        sampling_done = config["sampling_done_file"],
        per_simulation = config["offline_metrics_dir"] + "/per_simulation.csv.gz",
        metrics_parameters = config["offline_metrics_dir"] + "/parameters.json",
    output:
        filtering = directory(config["filtering_output_dir"]),
        filtered_models = directory(config["filtered_output_dir"]),
    params:
        population_sector_sigma_min = _filter_param("population_sector_sigma_min"),
        population_min_sectors = _filter_param("population_min_sectors"),
        position_min_cells = _filter_param("position_min_cells"),
        position_min_contexts = _filter_param("position_min_contexts"),
        position_sd_min_um = _filter_param("position_sd_min_um"),
        fragmentation_sigma_min = _filter_param("fragmentation_sigma_min"),
        shape_min_contexts = _filter_param("shape_min_contexts"),
        shape_sigma_min = _filter_param("shape_sigma_min"),
        dataset_selection = DATASET_SELECTION,
        output_dir = config["filtering_output_dir"],
        filtered_output_dir = config["filtered_output_dir"],
        mutated_models_pool = config["selected_pool_dir"],
        sampling_dir = config["sampling_dir"],
        offline_metrics_dir = config["offline_metrics_dir"],
    shell:
        """
        export OUTPUT_DIR="{params.output_dir}" && \
        export MAIN_DIR="{params.sampling_dir}" && \
        export OFFLINE_METRICS_DIR="{params.offline_metrics_dir}" && \
        export POPULATION_SECTOR_SIGMA_MIN="{params.population_sector_sigma_min}" && \
        export POPULATION_MIN_SECTORS="{params.population_min_sectors}" && \
        export POSITION_MIN_CELLS="{params.position_min_cells}" && \
        export POSITION_MIN_CONTEXTS="{params.position_min_contexts}" && \
        export POSITION_SD_MIN_UM="{params.position_sd_min_um}" && \
        export FRAGMENTATION_SIGMA_MIN="{params.fragmentation_sigma_min}" && \
        export SHAPE_MIN_CONTEXTS="{params.shape_min_contexts}" && \
        export SHAPE_SIGMA_MIN="{params.shape_sigma_min}" && \
        export DATASET_SELECTION='{params.dataset_selection}' && \
        export FILTERED_OUTPUT_DIR="{params.filtered_output_dir}" && \
        export MUTATED_BOOLEAN_MODELS_DIR="{params.mutated_models_pool}" && \
        jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 \
        --output-dir="{params.output_dir}" \
        --output=sensitivity_analysis_output.ipynb \
        workflow/scripts/sensitivity_analysis.ipynb
        """

rule screening_threshold_figure:
    # Change screening-threshold-figure: supplementary figure of the four offline-screening
    # metrics with their thresholds, from the released outputs of rule filtering only (no
    # rerun of filtering). Thresholds and counts read from the report, counts checked
    # against final_pool.csv. No randomness.
    input:
        filtering = config["filtering_output_dir"],
        script = "workflow/scripts/screening_threshold_figure.py",
    output:
        pdf = config["filtering_figures_dir"] + "/supp_thresholds.pdf",
        png = config["filtering_figures_dir"] + "/supp_thresholds.png",
        table = config["filtering_figures_dir"] + "/supp_thresholds_table.csv",
    params:
        out = config["filtering_figures_dir"],
    shell:
        """
        python workflow/scripts/screening_threshold_figure.py \
            --final-pool "{input.filtering}/final_pool.csv" \
            --report "{input.filtering}/offline_filter_report.json" --out "{params.out}"
        """

rule resource_characterization:
    # Change resource-characterization (R1.2.a): structure (regulatory graph), rule changes
    # against the parent interface model, offline outputs (live / initial cells on the 215
    # contexts), per family and recommended vs no metric. Descriptive only, deterministic.
    input:
        filtering = config["filtering_output_dir"],
        suite = config["filtered_output_dir"],
        interfaces = config["interface_output_dir"],
        selected_pool = config["selected_pool_dir"],
        offline_metrics = config["offline_metrics_dir"] + "/per_simulation.csv.gz",
        script = "workflow/scripts/resource_characterization.py",
        graph = "workflow/scripts/regulatory_graph.py"
    output:
        models = config["resource_characterization_dir"] + "/models.csv",
        nodes = config["resource_characterization_dir"] + "/node_degrees.csv.gz",
        outputs = config["resource_characterization_dir"] + "/offline_outputs.csv.gz",
        summary = config["resource_characterization_dir"] + "/summary.csv",
        figures = directory(config["resource_characterization_dir"] + "/figures"),
        info = config["resource_characterization_dir"] + "/run_info.json"
    params:
        out_dir = config["resource_characterization_dir"],
        processes = config["RESOURCE_CHARACTERIZATION_NUM_PROCESSES"]
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/resource_characterization.py \
            --final-pool "{input.filtering}/final_pool.csv" \
            --suite "{input.suite}" \
            --manifest "{input.suite}/variant_models_manifest.json" \
            --interface-dir "{input.interfaces}" \
            --mutation-counts "{input.selected_pool}/mutation_counts.jsonl" \
            --offline-metrics "{input.offline_metrics}" \
            --out "{params.out_dir}" \
            --processes {params.processes}
        """

rule filtered_flattened:
    input:
        filtered_models = config["filtered_output_dir"]
    output:
        filtered_models_flattened = directory(config["filtered_output_dir_flattened"])
    shell:
        """
        python workflow/scripts/make_benchmark_suite_flat.py {input.filtered_models} {output.filtered_models_flattened}
        """

rule structural_distance_test:
    # Small networks with known signed, directed arcs: checks the regulatory graph
    # (fails on any mismatch) and records the response of the three distances.
    input:
        script = "workflow/scripts/structural_distance_test.py",
        graph = "workflow/scripts/regulatory_graph.py",
        distances = "workflow/scripts/protocols_distance_static.py"
    output:
        csv = f'{config["static_distance_test_dir"]}/toy_results.csv',
        md = f'{config["static_distance_test_dir"]}/toy_results.md'
    params:
        out_dir = config["static_distance_test_dir"]
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            python workflow/scripts/structural_distance_test.py --out {params.out_dir}
        """

rule static_distances:
    # Structural distances between the released models (regulatory graph, three
    # library distances), control set of permuted reference models, figures.
    input:
        released_models = config["filtered_output_dir"],
        reference_models = config["source_boolean_models_dir"]
    output:
        static_distances_dir = directory(config["static_distance_dir"])
    params:
        partial_dir = config["static_distance_partial_dir"],
        num_processes = config["STATIC_DISTANCE_NUM_PROCESSES"],
        max_per_family = config["STATIC_DISTANCE_MAX_PER_FAMILY"],
        control_copies = config["STATIC_DISTANCE_CONTROL_COPIES"],
        distance_types = config["STATIC_DISTANCE_MEASURES"],
        seed = config["STATIC_DISTANCE_SEED"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            python workflow/scripts/protocols_distance_static.py \
                --suite {input.released_models} \
                --references {input.reference_models} \
                --out {output.static_distances_dir} \
                --partial {params.partial_dir} \
                --processes {params.num_processes} \
                --seed {params.seed} \
                --copies {params.control_copies} \
                --max-per-family {params.max_per_family} \
                --measures {params.distance_types}
        """

rule structural_distance_subsets:
    # Change structural-distance-subset-figures: the same heatmaps and within/between-family
    # figures as for the suite, on the 944 recommended and the 60 dataset models, read from
    # the saved matrices (no distance recomputed). No randomness.
    input:
        static = config["static_distance_dir"],
        final_pool = config["filtering_output_dir"] + "/final_pool.csv",
        selection = config["filtering_output_dir"] + "/model_selection.json",
        script = "workflow/scripts/structural_distance_subsets.py",
        figures = "workflow/scripts/protocols_distance_static.py",
    output:
        table = config["static_distance_subsets_dir"] + "/within_between_subsets.csv",
        models = config["static_distance_subsets_dir"] + "/subset_models.csv",
        run_info = config["static_distance_subsets_dir"] + "/run_info.json",
    params:
        out = config["static_distance_subsets_dir"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/structural_distance_subsets.py \
            --static-dir "{input.static}" --final-pool "{input.final_pool}" \
            --selection "{input.selection}" --out "{params.out}"
        """
