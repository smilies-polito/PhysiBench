# Definizioni condivise da offline e dataset (change offline-dataset-simulations).
# Ogni regola si lancia anche da sola: snakemake <regola>.

# Le 5 condizioni iniziali condivise, dalla ricetta di INITIAL_CONDITIONS_SEED.
# Il seed si legge senza default: se manca la chiave, snakemake si ferma
# nominandola.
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

# La numerazione unica dei contesti: 1-215 offline (ordine del sottoinsieme),
# 216-2000 il resto del pool (ordine del pool). max_time in testa, poi per ogni
# numero: riga del pool, frazioni, minuti, bordi.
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
