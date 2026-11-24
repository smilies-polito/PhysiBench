# Boolean model generation
# -----------------------------------------------------
# Le rule base_pool (make_model_generic.py, 12 interfacce casuali per famiglia)
# e pool (create_boolean_variants.py, accettazione online su MIN_DISTANCE) sono
# state rimosse dal change repo-cleanup-src-data-output: le sostituiscono le
# rule del clustering.

# Selezione a batch con max-min (change budget-batch-maxmin-selection)
# -----------------------------------------------------
# Fase 1 (per famiglia): la campagna di livello 1 ha simulato le interfacce
# (clustering_campaign.py, ferma); clustering_phase1.py rigioca su quei dati la
# regola a batch e scrive parents.json, i genitori della fase 2. Il checkpoint
# phase1 lo esegue se parents.json manca.
# Fase 2 (per genitore, wildcard interface = <famiglia>__I<indice>): la fa la
# CAMPAGNA, fuori da Snakemake, perche' dura giorni e si ferma da sola:
#   python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml
# in uno screen. La rule level2_check controlla che l'interfaccia sia ferma e copia
# la sua selezione in kept_snapshot.json: Snakemake cancella l'output di un job
# prima di rieseguirlo, e non deve poter cancellare kept.json della campagna.
CLU = config["clustering_output_dir"]
CLU_SCRIPT = "python workflow/scripts/clustering_pipeline.py"

wildcard_constraints:
    interface = r"[A-Za-z0-9_]+__I\d\d\d+"


checkpoint phase1:
    output:
        parents = f"{CLU}/parents.json",
    shell:
        "python workflow/scripts/clustering_phase1.py --config config/config.yaml"


rule level1_report:
    input:
        parents = f"{CLU}/parents.json",
    output:
        report = f"{CLU}/level1_cross_branch_report.json",
    shell:
        CLU_SCRIPT + " level1-report"


rule level2_check:
    input:
        parents = f"{CLU}/parents.json",
    output:
        kept = f"{CLU}/level2/{{interface}}/kept_snapshot.json",
    shell:
        CLU_SCRIPT + " level2-check --interface {wildcards.interface}"


def _level2_interfaces(wildcards):
    """Genitori della fase 1 (parents.json), filtrati da CLUSTERING_LEVEL2_INTERFACES."""
    import json
    wanted = config.get("CLUSTERING_LEVEL2_INTERFACES", "all")
    with open(checkpoints.phase1.get().output.parents) as f:
        parents = json.load(f)["parents"]
    return [p["interface"] for p in parents if wanted == "all" or p["interface"] in wanted]


# Nodo sorgente di ogni ruolo per le interfacce genitore (change release-interface-assignment,
# rebuttal R3.3.a): ricostruito dall'estrazione seedata e controllato byte per byte contro i
# modelli salvati dal livello 1 (che legge soltanto). clustered_pool lo copia nel pool.
rule interface_assignment:
    input:
        parents = f"{CLU}/parents.json",
    output:
        assignment = f"{CLU}/interface_assignment.jsonl",
    shell:
        CLU_SCRIPT + " interface-assignment"


rule clustered_pool:
    input:
        level1_report = f"{CLU}/level1_cross_branch_report.json",
        interface_assignment = f"{CLU}/interface_assignment.jsonl",
        kept = lambda w: expand(f"{CLU}/level2/{{interface}}/kept_snapshot.json", interface=_level2_interfaces(w)),
    output:
        pool = directory(config["clustered_pool_dir"]),
        report = f"{CLU}/level2_cross_branch_report.json",
    params:
        interfaces = lambda w: " ".join(_level2_interfaces(w)),
    shell:
        CLU_SCRIPT + " clustered-pool --interfaces {params.interfaces}"


# Reproducibility test del clustering: esegue due volte la catena completa (campagna
# di livello 1, fase 1, campagna della fase 2, pool) con un simulatore finto e un HPC
# locale su una configurazione ridotta, e confronta tutto; controlla anche che con un
# altro REPLICATE_SEED i conteggi cambino. Nessun dato persistente.
rule reproducibility_test:
    shell:
        "python workflow/scripts/reproducibility_test.py --config config/config.yaml"
