# Dataset di traiettorie (change offline-dataset-simulations, design D9):
#   sampling -> filtering -> reuse_test -> convert_sampling_to_dataset
#            -> data_extraction_hpc -> data_extraction_generate_manifest
# I modelli del dataset sono quelli di model_selection.json (scritto dal
# filtering); le popolazioni iniziali le 5 condizioni di initial_conditions.json;
# i contesti la numerazione unica (extraction_contexts.json). Ogni regola si
# lancia anche da sola: snakemake <regola>.

SELECTED_MODELS = config["filtering_output_dir"] + "/model_selection.json"
import json as _json_extraction
# Account HPC dell'estrazione e del test di riuso (change two-hpc-accounts-offline): il
# blocco EXTRACTION_HPC piu' remote_url dell'account di default, in JSON per --accounts.
EXTRACTION_ACCOUNTS = _json_extraction.dumps(dict(config["EXTRACTION_HPC"], remote_url=config["remote_url"]))
# SOLO TEST (task 8.1), tutte spente di default (chiavi assenti o null):
#   test_selected_models     lista dei selezionati al posto di model_selection.json
#   test_offline_contexts    contesti offline fra cui il test di riuso sceglie (i primi K)
#   test_extraction_contexts numeri di contesto dell'estrazione e del manifest (es. "1,2,216")
if config.get("test_selected_models"):
    SELECTED_MODELS = config["test_selected_models"]
TEST_REUSE = (f"--test-contexts {','.join(str(c) for c in range(1, int(config['test_offline_contexts']) + 1))}"
              if config.get("test_offline_contexts") else "")
TEST_EXTRACTION = (f"--test-contexts {config['test_extraction_contexts']}"
                   if config.get("test_extraction_contexts") else "")


# Test di riuso: 14 run offline (un modello per famiglia, 2 contesti, replica che
# ruota 1-2-3) rifatte con il codice dell'estrazione, sullo stesso backend
# local-pool dell'HPC, e confrontate campo per campo. Dipende solo dall'offline:
# si lancia appena esistono le run del campione.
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


# Le run offline dei modelli selezionati, sotto la condizione assegnata, copiate
# nel dataset con i nomi (condizione, contesto, replica). Rifiuta di partire senza
# un reuse_test.json superato.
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
        dataset_root = config["extraction_results_dir"],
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
            --dataset-root "{params.dataset_root}" \\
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
        # Solo il marker (change offline-dataset-failures-cell-cap, D7): dati e tempi
        # non sono output, cosi' Snakemake non li cancella mai (fallimento, ripresa).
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
        base_output_dir = config["extraction_results_dir"],
        backend = config.get("execution_backend", "local-pool"),
        # Limite SLURM per famiglia e preavviso, come nell'offline (change
        # dataset-campaign-continuous-queue). Chiavi assenti: quelli dello script del pool.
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
        # Con la lista forzata del test i modelli possono non essere fra i filtrati:
        # i loro file si prendono dal selected_pool (stessa struttura famiglia/V.bnd).
        input_pool = (config["selected_pool_dir"] if config.get("test_selected_models")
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
            --input-pool {params.input_pool} \\
            --times-dir '{params.times_dir}' \\
            --backend '{params.backend}' \\
            {params.time_limits} \\
            --pool-script-name '{params.pool_script_name}' \\
            --accounts '{params.accounts}' \\
            --poll-interval {params.poll_interval} \\
            --done-file '{output.done}' {params.test}
        """

# R3.5.a (change dataset-variance-decomposition): scomposizione ANOVA della varianza delle
# uscite per simulazione (frame finale) in modello, contesto, configurazione iniziale,
# interazioni e repliche, sui modelli completi. Legge gli store dei modelli.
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
        dataset_dir = config["extraction_results_dir"],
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
            --dataset-dir "{params.dataset_dir}" --model-selection "{params.selection}" \\
            --initial-conditions "{input.initial_conditions}" --n-contexts {params.n_contexts} \\
            --replicates {params.replicates} --contact-um {params.contact_um} --min-cells {params.min_cells} \\
            --workers {params.workers} --out "{params.out}"
        """

# R3.6.a / R1.2.b (change behavioral-heterogeneity-levels): variabilita', forza degli
# outlier e media dei |r| per metrica dello screening, sui 1995 / 944 / 1051 modelli
# (dati dello screening) e sui 60 del dataset (215 contesti dello screening e 1785
# held-out, per configurazione iniziale), piu' Spearman fra i due insiemi di contesti.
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
        dataset_dir = config["extraction_results_dir"],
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
            --model-selection "{input.filtering}/model_selection.json" --dataset-dir "{params.dataset_dir}" \\
            --initial-conditions "{input.initial_conditions}" --extraction-contexts "{input.extraction_contexts}" \\
            --replicates {params.replicates} --offline-filter '{params.offline_filter}' \\
            --dataset-selection '{params.dataset_selection}' --workers {params.workers} --out "{params.out}"
        """

# Release della suite (change dataset-release-export, D1): i tre file dello
# screening copiati nella cartella della suite (gli originali restano in output/).
# La pipeline scrive la release non zippata; zip e caricamento si fanno fuori.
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

# Export del layout per simulazione dagli store dei modelli (change
# extraction-compact-storage, D8): solo alla release, se si sceglie quel formato.
# Il manifest si genera sui file esportati.
rule export_dataset_files:
    # Change dataset-release-export (D2): due file per simulazione, solo modelli completi,
    # in parallelo sugli store; il riepilogo va in release_dir, fuori dalla release.
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        filtering = config["filtering_output_dir"],
        initial_conditions = config["initial_conditions_file"],
        script = "workflow/scripts/export_dataset_files.py",
    output:
        done = config["release_dir"] + "/dataset_export.json",
    params:
        dataset_root = config["extraction_results_dir"],
        selection = config["filtering_output_dir"] + "/model_selection.json",
        n_contexts = config["extraction_number_of_contexts"],
        replicates = config["REPLICATES"],
        workers = config["EXPORT_NUM_PROCESSES"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/export_dataset_files.py \\
            --dataset-root "{params.dataset_root}" --model-selection "{params.selection}" \\
            --initial-conditions "{input.initial_conditions}" --n-contexts {params.n_contexts} \\
            --replicates {params.replicates} --workers {params.workers} --done-file "{output.done}"
        """

rule data_extraction_generate_manifest:
    input:
        extraction_done = rules.data_extraction_hpc.output.done,
        export_done = rules.export_dataset_files.output.done,
        # model_selection.json sta dentro l'output-directory del filtering:
        # dipendenza dalla directory, il file passa come parametro.
        filtering = config["filtering_output_dir"],
    output:
        manifest = config["extraction_results_dir"] + "/multiscale_simulations_manifest.json"
    params:
        extraction_dir = config["extraction_results_dir"],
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
            --output '{output.manifest}' \\
            --times-dir '{params.times_dir}' \\
            --selected-models '{params.selected_models}' \\
            --number-of-contexts {params.n_contexts} \\
            --replicates {params.replicates} --workers {params.workers} {params.test}
        """
