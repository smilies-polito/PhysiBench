# Model selection: interface and mutation phases (change interface-mutation-selection)
# -----------------------------------------------------
# A single driver, selection_driver.py, for the two phases:
#   interface  per base model: the interfaces, N/B/M = INTERFACE (all taken if valid <= 12)
#   mutation   per kept interface: the mutants, N/B/M = MUTATION
# Each unit stops by itself (f < SELECTION_STOP_F or cap M). The driver runs for days: launch
# the rule in a screen; a new start resumes from what is on disk. If every unit has already
# stopped and nothing is in flight, the driver only does the check and writes done.json (no ssh).
#
# Snakemake deletes the declared outputs before rerunning a job and after a failed job: for
# this reason the rules declare only marker files, never the data folders, and done.json is
# protected() (a forced rerun stops on the protected file). parents.json is not declared: the
# driver writes it before done.json, and a failure between the two must not be able to delete it.
SEL_SCRIPT = "python workflow/scripts/selection_driver.py"
SEL_CONFIG = "--config config/config.yaml"
INTERFACE_DIR = config["interface_output_dir"]
MUTATION_DIR = config["mutation_output_dir"]


# Released online protocol set (change protocol-set-generator, rebuttal R3.4.a): regenerated from
# PROTOCOL_SEED into the output folder and compared byte by byte with the released file, which
# it never overwrites. Not in `all`: a check, not a pipeline step.
rule protocol_set_check:
    input:
        released = config["online_protocols_file"],
    output:
        regenerated = "../../output/protocol_set/online_protocols.json",
        check = "../../output/protocol_set/check.json",
    params:
        seed = config["PROTOCOL_SEED"],
    shell:
        "python workflow/scripts/generate_protocol_set.py --seed {params.seed} "
        "--out {output.regenerated} --check {input.released} --report {output.check}"


rule interface_selection:
    output:
        done = protected(f"{INTERFACE_DIR}/done.json"),
    shell:
        SEL_SCRIPT + " run --phase interface " + SEL_CONFIG


# Source node of each role for the kept interfaces (change release-interface-assignment,
# rebuttal R3.3.a): rebuilt from the seeded extraction and checked byte by byte against the
# models saved by the interface phase (which it only reads). selected_pool copies it into the pool.
rule interface_assignment:
    input:
        done = f"{INTERFACE_DIR}/done.json",
    output:
        assignment = f"{INTERFACE_DIR}/interface_assignment.jsonl",
    shell:
        SEL_SCRIPT + " interface-assignment " + SEL_CONFIG


# What the interface assignment changes (change interface-effect-quantification, R3.3.a):
# A) regulatory graph of the source model against the one with the interface, for the 57 interfaces
# (edges removed at the input node, no other change); B) distances on the 48 phase 1 protocols
# between the interfaces of the same family, with the selection distance used as it is.
# Read-only on output/interface; no simulation, no randomness.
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


# Final pool for offline sampling: it is rebuilt from kept.json and draw.json of the units (the driver
# refuses to touch a folder that it did not write). It also writes the cross-branch report
# of the mutation phase.
rule selected_pool:
    input:
        mutation_done = f"{MUTATION_DIR}/done.json",
        interface_assignment = f"{INTERFACE_DIR}/interface_assignment.jsonl",
    output:
        pool = directory(config["selected_pool_dir"]),
        report = f"{MUTATION_DIR}/cross_branch_report.json",
    shell:
        SEL_SCRIPT + " pool " + SEL_CONFIG


# Selection tests (spec model-selection-workflow, "Selection reproducibility is tested at
# three levels"). None of them touches output/interface, output/mutation or the pool: they work in
# output/tests/.
# 1. Reproducibility: interface -> mutation -> pool twice with a fake simulator and a local HPC
#    on a reduced configuration; then each seed key changed in turn must change
#    the output.
rule selection_reproducibility_test:
    shell:
        "python workflow/scripts/selection_reproducibility_test.py " + SEL_CONFIG


# 2. Equivalence: the driver, interface phase, with a simulator that rereads the recorded counts;
#    it must ask only for recorded simulations and give the same choices as parents.json.
rule selection_equivalence_test:
    input:
        done = f"{INTERFACE_DIR}/done.json",
    params:
        reference = config["selection_equivalence_reference_dir"],
    shell:
        "python workflow/scripts/selection_equivalence_test.py " + SEL_CONFIG
        + " --recorded " + INTERFACE_DIR + " --reference {params.reference} --compare-root " + INTERFACE_DIR


# 3. Resimulation: 42 simulations of the kept models redone locally with the same container
#    (sha256 checked against the copy on the HPC); counts and sectors identical frame by frame.
rule selection_resimulation_test:
    input:
        interface_done = f"{INTERFACE_DIR}/done.json",
        mutation_done = f"{MUTATION_DIR}/done.json",
    shell:
        "python workflow/scripts/selection_resimulation_test.py " + SEL_CONFIG
