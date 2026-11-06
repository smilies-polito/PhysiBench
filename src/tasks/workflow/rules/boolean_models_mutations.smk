# Boolean model generation
# -----------------------------------------------------
# Le rule base_pool (make_model_generic.py, 12 interfacce casuali per famiglia)
# e pool (create_boolean_variants.py, accettazione online su MIN_DISTANCE) sono
# state rimosse dal change repo-cleanup-src-data-output: le sostituiscono le
# rule del clustering a due livelli (change two-level-signature-clustering).

# Reproducibility test (da riscrivere per gli stadi nuovi: change
# two-level-signature-clustering, task 6.4 -- finche' non e' riscritto non gira)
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

