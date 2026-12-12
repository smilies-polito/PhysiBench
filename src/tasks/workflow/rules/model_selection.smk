# Selezione dei modelli: fasi interface e mutation (change interface-mutation-selection)
# -----------------------------------------------------
# Un solo driver, selection_driver.py, per le due fasi:
#   interface  per modello di base: le interfacce, N/B/M = INTERFACE (prese tutte se valide <= 12)
#   mutation   per interfaccia tenuta: i mutanti, N/B/M = MUTATION
# Ogni unita' si ferma da sola (f < SELECTION_STOP_F o tetto M). Il driver dura giorni: si lancia
# la rule in uno screen; un nuovo avvio riprende da cio' che c'e' su disco. Se ogni unita' e' gia'
# ferma e nulla e' in volo, il driver fa solo il controllo e scrive done.json (nessun ssh).
#
# Snakemake cancella gli output dichiarati prima di rieseguire un job e dopo un job fallito: per
# questo le rule dichiarano solo file marcatori, mai le cartelle dei dati, e done.json e' protected()
# (una riesecuzione forzata si ferma sul file protetto). parents.json non e' dichiarato: lo scrive
# il driver prima di done.json, e un fallimento fra i due non deve poterlo cancellare.
SEL_SCRIPT = "python workflow/scripts/selection_driver.py"
SEL_CONFIG = "--config config/config.yaml"
INTERFACE_DIR = config["interface_output_dir"]
MUTATION_DIR = config["mutation_output_dir"]


rule interface_selection:
    output:
        done = protected(f"{INTERFACE_DIR}/done.json"),
    shell:
        SEL_SCRIPT + " run --phase interface " + SEL_CONFIG


# Nodo sorgente di ogni ruolo per le interfacce tenute (change release-interface-assignment,
# rebuttal R3.3.a): ricostruito dall'estrazione seedata e controllato byte per byte contro i
# modelli salvati dalla fase interface (che legge soltanto). selected_pool lo copia nel pool.
rule interface_assignment:
    input:
        done = f"{INTERFACE_DIR}/done.json",
    output:
        assignment = f"{INTERFACE_DIR}/interface_assignment.jsonl",
    shell:
        SEL_SCRIPT + " interface-assignment " + SEL_CONFIG


# Cosa cambia l'assegnazione dell'interfaccia (change interface-effect-quantification, R3.3.a):
# A) grafo regolatorio del modello sorgente contro quello con interfaccia, per le 57 interfacce
# (archi tolti al nodo di input, nessun altro cambiamento); B) distanze sui 48 protocolli della
# fase 1 fra le interfacce della stessa famiglia, con la distanza della selezione usata com'e'.
# Solo lettura di output/interface; nessuna simulazione, nessuna casualita'.
rule interface_effect:
    input:
        done = f"{INTERFACE_DIR}/done.json",
        assignment = f"{INTERFACE_DIR}/interface_assignment.jsonl",
        script = "workflow/scripts/interface_effect.py",
        graph = "workflow/scripts/regulatory_graph.py",
        distance = "workflow/scripts/selection_maxmin.py",
    output:
        input_cut = config["interface_effect_dir"] + "/input_cut.csv",
        distances = config["interface_effect_dir"] + "/interface_distances.csv",
        pairs = config["interface_effect_dir"] + "/interface_pairs.csv.gz",
        figure = config["interface_effect_dir"] + "/figure_interface_distances.pdf",
        run_info = config["interface_effect_dir"] + "/run_info.json",
    params:
        reference_dir = config["source_boolean_models_dir"],
        out = config["interface_effect_dir"],
    shell:
        """
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/interface_effect.py \
            --interface-dir "{INTERFACE_DIR}" --reference-dir "{params.reference_dir}" --out "{params.out}"
        """


rule mutation_selection:
    input:
        interface_done = f"{INTERFACE_DIR}/done.json",
    output:
        done = protected(f"{MUTATION_DIR}/done.json"),
    shell:
        SEL_SCRIPT + " run --phase mutation " + SEL_CONFIG


# Pool finale per offline sampling: si rifa' da kept.json e draw.json delle unita' (il driver
# rifiuta di toccare una cartella che non ha scritto lui). Scrive anche il report fra rami
# della fase mutation.
rule selected_pool:
    input:
        mutation_done = f"{MUTATION_DIR}/done.json",
        interface_assignment = f"{INTERFACE_DIR}/interface_assignment.jsonl",
    output:
        pool = directory(config["selected_pool_dir"]),
        report = f"{MUTATION_DIR}/cross_branch_report.json",
    shell:
        SEL_SCRIPT + " pool " + SEL_CONFIG


# Test della selezione (spec model-selection-workflow, "Selection reproducibility is tested at
# three levels"). Nessuno tocca output/interface, output/mutation o il pool: lavorano in
# output/tests/.
# 1. Riproducibilita': interface -> mutation -> pool due volte con un simulatore finto e un HPC
#    locale su una configurazione ridotta; poi ogni chiave di seed cambiata a turno deve cambiare
#    l'uscita.
rule selection_reproducibility_test:
    shell:
        "python workflow/scripts/selection_reproducibility_test.py " + SEL_CONFIG


# 2. Equivalenza: il driver, fase interface, con un simulatore che rilegge i conteggi registrati;
#    deve chiedere solo simulazioni registrate e dare le stesse scelte di parents.json.
rule selection_equivalence_test:
    input:
        done = f"{INTERFACE_DIR}/done.json",
    params:
        reference = config["selection_equivalence_reference_dir"],
    shell:
        "python workflow/scripts/selection_equivalence_test.py " + SEL_CONFIG
        + " --recorded " + INTERFACE_DIR + " --reference {params.reference} --compare-root " + INTERFACE_DIR


# 3. Risimulazione: 42 simulazioni dei modelli tenuti rifatte in locale con lo stesso container
#    (sha256 controllato contro la copia sull'HPC); conteggi e settori identici frame per frame.
rule selection_resimulation_test:
    input:
        interface_done = f"{INTERFACE_DIR}/done.json",
        mutation_done = f"{MUTATION_DIR}/done.json",
    shell:
        "python workflow/scripts/selection_resimulation_test.py " + SEL_CONFIG
