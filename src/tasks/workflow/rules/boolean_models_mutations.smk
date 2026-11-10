# Boolean model generation
# -----------------------------------------------------
# Le rule base_pool (make_model_generic.py, 12 interfacce casuali per famiglia)
# e pool (create_boolean_variants.py, accettazione online su MIN_DISTANCE) sono
# state rimosse dal change repo-cleanup-src-data-output: le sostituiscono le
# rule del clustering a due livelli (change two-level-signature-clustering).

# Clustering a due livelli
# -----------------------------------------------------
# Livello 1 per famiglia (wildcard family): lo fa la CAMPAGNA, fuori da Snakemake
# (change level1-campaign-hoad-capped), perche' non ha una fine fissa:
#   python workflow/scripts/clustering_campaign.py --config config/config.yaml
# in uno screen, ferma con il file <clustering_output_dir>/level1/STOP. Il checkpoint
# interface_selection controlla che la campagna abbia scritto kept.json e ne fa una
# copia, kept_snapshot.json: Snakemake cancella l'output di un job prima di
# rieseguirlo, e non deve poter cancellare kept.json della campagna.
# Livello 2 per interfaccia tenuta (wildcard interface = <famiglia>__I<indice>): le
# interfacce si conoscono solo dopo il livello 1, da qui il checkpoint. Le rule
# *_simulation sono client di lunga durata: lanciarle dentro tmux/screen.
CLU = config["clustering_output_dir"]
CLU_SCRIPT = "python workflow/scripts/clustering_pipeline.py"

wildcard_constraints:
    family = r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*",
    interface = r"[A-Za-z0-9_]+__I\d{3}"


def _family_of(interface):
    return interface.split("__I")[0]


checkpoint interface_selection:
    output:
        kept = f"{CLU}/level1/{{family}}/kept_snapshot.json",
    shell:
        CLU_SCRIPT + " level1-check --family {wildcards.family}"


rule level1_report:
    input:
        kept = expand(f"{CLU}/level1/{{family}}/kept_snapshot.json", family=config["CLUSTERING_FAMILIES"]),
    output:
        report = f"{CLU}/level1_cross_branch_report.json",
    params:
        families = " ".join(config["CLUSTERING_FAMILIES"]),
    shell:
        CLU_SCRIPT + " level1-report --families {params.families}"


rule mutant_candidates:
    input:
        kept = lambda w: f"{CLU}/level1/{_family_of(w.interface)}/kept_snapshot.json",
    output:
        candidates = f"{CLU}/level2/{{interface}}/candidates.json",
    shell:
        CLU_SCRIPT + " mutant-candidates --interface {wildcards.interface}"


rule mutant_simulation:
    input:
        candidates = f"{CLU}/level2/{{interface}}/candidates.json",
        protocols = config["online_protocols_file"],
    output:
        simulated = f"{CLU}/level2/{{interface}}/simulated.json",
    shell:
        CLU_SCRIPT + " mutant-simulation --interface {wildcards.interface}"


rule mutant_selection:
    input:
        simulated = f"{CLU}/level2/{{interface}}/simulated.json",
    output:
        kept = f"{CLU}/level2/{{interface}}/kept.json",
    shell:
        CLU_SCRIPT + " mutant-selection --interface {wildcards.interface}"


def _level2_interfaces(wildcards):
    """Interfacce tenute dalle famiglie in lista (in ordine), filtrate da CLUSTERING_LEVEL2_INTERFACES."""
    import json
    wanted = config.get("CLUSTERING_LEVEL2_INTERFACES", "all")
    out = []
    for fam in config["CLUSTERING_FAMILIES"]:
        kept_path = checkpoints.interface_selection.get(family=fam).output.kept
        with open(kept_path) as f:
            for itf in json.load(f)["kept"]:
                if wanted == "all" or itf in wanted:
                    out.append(itf)
    return out


rule clustered_pool:
    input:
        level1_report = f"{CLU}/level1_cross_branch_report.json",
        kept = lambda w: expand(f"{CLU}/level2/{{interface}}/kept.json", interface=_level2_interfaces(w)),
    output:
        pool = directory(config["clustered_pool_dir"]),
        report = f"{CLU}/level2_cross_branch_report.json",
    params:
        interfaces = lambda w: " ".join(_level2_interfaces(w)),
    shell:
        CLU_SCRIPT + " clustered-pool --interfaces {params.interfaces}"


# Reproducibility test del clustering a due livelli: esegue due volte la catena
# completa (livello 1, livello 2, pool) con un simulatore finto e un HPC locale
# su una configurazione ridotta, e confronta tutto; controlla anche che con un
# altro REPLICATE_SEED i conteggi cambino. Nessun dato persistente.
rule reproducibility_test:
    shell:
        "python workflow/scripts/reproducibility_test.py --config config/config.yaml"
