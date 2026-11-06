
# Run boolean model mutation pipeline
# -----------------------------------------------------

# 1- Create a base pool of generic boolean models - from each original model
#   a number of generic ones can be created.
rule base_pool:
    input: 
        source_boolean_models = config["source_boolean_models_dir"]
    output: 
        base_pool = directory(f"{config['base_pool_dir']}")
    params:
        num_generic_by_family = config['NUM_GENERICS_BY_FAMILY'],
        min_alive_fraction = config.get('BASE_POOL_MIN_ALIVE_FRACTION', 0.25),
        protocol_seed = config.get('PROTOCOL_SEED', 41),
        interface_seed = config.get('INTERFACE_SEED', 42),
        protocols_file = config.get('online_protocols_file',
                                    f"{config['mutated_boolean_models_dir']}.protocols.json"),
    shell: """
		python workflow/scripts/make_model_generic.py {input.source_boolean_models} {output.base_pool} {params.num_generic_by_family} \
            --protocol-seed {params.protocol_seed} \
            --interface-seed {params.interface_seed} \
			--min-alive-fraction {params.min_alive_fraction} \
            --protocols-file "{params.protocols_file}"
	"""

# 2- From the base pool, create a pool of mutated boolean models
# NOTE (Start-and-Stop Resumption):
# create_boolean_variants.py checkpoints its exact RNG states (random and np.random),
# the adaptive iteration counter and the accepted-model count to the file given by
# --checkpoint-path (config: pool_checkpoint_path).
#
# That file MUST live outside this rule's outputs. Snakemake removes a rule's outputs
# BEFORE re-running it: Job.prepare() calls remove_existing_output() (snakemake/jobs.py),
# which for a directory() output ends in shutil.rmtree() (snakemake/io/__init__.py).
# A checkpoint stored inside {output.tmp} is therefore destroyed before the script can
# read it, and the resume never happens -- verified experimentally against snakemake
# 9.14.3. No CLI flag disables that removal: --keep-incomplete only skips the cleanup
# performed AFTER a failed job, not the removal performed before execution.
#
# To use start-and-stop, put the flag on the run that may be interrupted, not on the
# resuming one (by then the outputs are already gone):
#   snakemake pool --keep-incomplete      # long run; Ctrl+C or crash is safe
#   snakemake pool --keep-incomplete      # re-run: picks up from the checkpoint
# The script exits non-zero when interrupted, so the rule fails, the "cp -r" below does
# not run, and a partial pool is never promoted to {output.mutated_boolean_models}.
rule pool:
    input:
        source_boolean_models = config["base_pool_dir"]
    output:
        mutated_boolean_models = directory(config["mutated_boolean_models_dir"]),
        tmp = temp(directory(f"{config['mutated_boolean_models_dir']}.tmp"))
    params:
        min_dist = config["MIN_DISTANCE"],
        max_tested = config["MAX_TESTED"],
        max_created_nodes = config["MAX_CREATED_NODES"],
        min_mutations = config["MIN_MUTATIONS"],
        max_mutations = config["MAX_MUTATIONS"],
        mutation_probs = " ".join(map(str, config["MUTATION_P"])),
        protocol_seed = config.get("PROTOCOL_SEED", 41),
        mutation_seed = config.get("MUTATION_SEED", 43),
        protocols_file = config.get("online_protocols_file",
                                    f"{config['mutated_boolean_models_dir']}.protocols.json"),
        checkpoint_path = config.get("pool_checkpoint_path",
                                     f"{config['mutated_boolean_models_dir']}.checkpoint.pkl"),
    shell:
        """
        python workflow/scripts/create_boolean_variants.py \
            {output.tmp} \
            {input.source_boolean_models} \
            {config[target_number_of_models]} \
            --min-dist {params.min_dist} \
            --max-tested {params.max_tested} \
            --max-created-nodes {params.max_created_nodes} \
            --min-mutations {params.min_mutations} \
            --max-mutations {params.max_mutations} \
            --mutation-probs {params.mutation_probs} \
            --protocol-seed {params.protocol_seed} \
            --mutation-seed {params.mutation_seed} \
            --checkpoint-path "{params.checkpoint_path}" \
            --protocols-file "{params.protocols_file}"
        cp -r {output.tmp} {output.mutated_boolean_models}
        """

# 3- Reproducibility test for base_pool and pool rules
# Executes a short verification run twice under identical seeds, mocking the physical simulator
# with a deterministic True/False array for protocol acceptance.
# No data is stored persistently and existing datasets are not modified.
rule reproducibility_test:
    params:
        source_boolean_models = config.get("source_boolean_models_dir", "../../data/reference_models"),
        protocol_seed = config.get("PROTOCOL_SEED", 41),
        interface_seed = config.get("INTERFACE_SEED", 42),
        mutation_seed = config.get("MUTATION_SEED", 43),
        mutation_probs = " ".join(map(str, config.get("MUTATION_P", [0.15, 0.26, 0.228, 0.25, 0.01, 0.002, 0.1, 0.00]))),
        min_dist = config.get("MIN_DISTANCE", 0.15),
        max_created_nodes = config.get("MAX_CREATED_NODES", 45),
        min_mutations = config.get("MIN_MUTATIONS", 10),
        max_mutations = config.get("MAX_MUTATIONS", 2000),
    shell:
        """
        python workflow/scripts/reproducibility_test.py \
            --source-models "{params.source_boolean_models}" \
            --protocol-seed {params.protocol_seed} \
            --interface-seed {params.interface_seed} \
            --mutation-seed {params.mutation_seed} \
            --mutation-probs {params.mutation_probs} \
            --min-dist {params.min_dist} \
            --max-created-nodes {params.max_created_nodes} \
            --min-mutations {params.min_mutations} \
            --max-mutations {params.max_mutations}
        """

