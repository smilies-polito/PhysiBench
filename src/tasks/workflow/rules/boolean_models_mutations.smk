# Boolean model generation
# -----------------------------------------------------
# Le rule base_pool (make_model_generic.py, 12 interfacce casuali per famiglia)
# e pool (create_boolean_variants.py, accettazione online su MIN_DISTANCE) sono
# state rimosse dal change repo-cleanup-src-data-output: le sostituiscono le
# rule del clustering a due livelli (change two-level-signature-clustering).

# Clustering a due livelli (change two-level-signature-clustering)
# -----------------------------------------------------
# Livello 1 per famiglia (wildcard family), livello 2 per interfaccia tenuta
# (wildcard interface = <famiglia>__I<indice>). Le interfacce del livello 2 si
# conoscono solo dopo la selezione del livello 1: interface_selection e' un
# checkpoint. Le rule *_simulation sono client di lunga durata (sottomettono i
# chunk sull'HPC e aspettano): lanciarle dentro tmux/screen.
CLU = config["clustering_output_dir"]
CLU_SCRIPT = "python workflow/scripts/clustering_pipeline.py"

wildcard_constraints:
    family = r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*",
    interface = r"[A-Za-z0-9_]+__I\d{3}"


def _family_of(interface):
    return interface.split("__I")[0]


rule interface_candidates:
    input:
        reference = config["source_boolean_models_dir"],
    output:
        candidates = f"{CLU}/level1/{{family}}/candidates.json",
    shell:
        CLU_SCRIPT + " interface-candidates --family {wildcards.family}"


rule interface_simulation:
    input:
        candidates = f"{CLU}/level1/{{family}}/candidates.json",
        protocols = config["online_protocols_file"],
    output:
        simulated = f"{CLU}/level1/{{family}}/simulated.json",
    shell:
        CLU_SCRIPT + " interface-simulation --family {wildcards.family}"


checkpoint interface_selection:
    input:
        simulated = f"{CLU}/level1/{{family}}/simulated.json",
    output:
        kept = f"{CLU}/level1/{{family}}/kept.json",
    shell:
        CLU_SCRIPT + " interface-selection --family {wildcards.family}"


rule level1_report:
    input:
        kept = expand(f"{CLU}/level1/{{family}}/kept.json", family=config["CLUSTERING_FAMILIES"]),
    output:
        report = f"{CLU}/level1_cross_branch_report.json",
    params:
        families = " ".join(config["CLUSTERING_FAMILIES"]),
    shell:
        CLU_SCRIPT + " level1-report --families {params.families}"


rule mutant_candidates:
    input:
        kept = lambda w: f"{CLU}/level1/{_family_of(w.interface)}/kept.json",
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
