# Definitions shared by offline and dataset (change offline-dataset-simulations).
# Each rule can also be run alone: snakemake <rule>.

# The 5 shared initial conditions, from the INITIAL_CONDITIONS_SEED recipe.
# The seed is read without a default: if the key is missing, snakemake stops
# and names it.
rule initial_conditions:
    output:
        conditions = config["initial_conditions_file"],
    params:
        seed = config["INITIAL_CONDITIONS_SEED"],
    shell:
        """
        python workflow/scripts/make_initial_conditions.py \
            --seed {params.seed} \
            --output "{output.conditions}"
        """

# The single numbering of the contexts: 1-215 offline (subset order),
# 216-2000 the rest of the pool (pool order). max_time first, then for each
# number: pool row, fractions, minutes, borders.
rule extraction_contexts:
    output:
        contexts = config["extraction_contexts_file"],
    params:
        grid_seed = config["EXTRACTION_GRID_SEED"],
        subsample_seed = config["SAMPLING_SEED"],
        n_offline = config["sampling_number_of_contexts"],
        grid_size = config["extraction_grid_size"],
    shell:
        """
        python workflow/scripts/make_extraction_contexts.py \
            --grid-seed {params.grid_seed} \
            --subsample-seed {params.subsample_seed} \
            --n-offline {params.n_offline} \
            --grid-size {params.grid_size} \
            --output "{output.contexts}"
        """
