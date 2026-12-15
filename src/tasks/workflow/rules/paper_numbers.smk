# Ground-truth summary of the numbers used in the paper and in the rebuttal.
# Reads outputs that already exist (nothing is simulated or recomputed) and writes
# output/paper_numbers/paper_numbers.md and paper_numbers.json.
# Not part of rule all: run it by name (snakemake paper_numbers).
import os as _os

_PAPER_NUMBERS_FILES = [
    "../../output/filtering/final_pool.csv",
    "../../output/filtering/offline_filter_report.json",
    "../../output/filtering/model_selection.json",
    "../../output/filtering/model_selection_report.json",
    "../../output/filtering_figures/supp_thresholds_table.csv",
    "../../data/boolean_models/benchmark_suite/variant_models_manifest.json",
    "../../output/resource_characterization/models.csv",
    "../../output/resource_characterization/summary.csv",
    "../../output/resource_characterization/node_degrees.csv.gz",
    "../../output/resource_characterization/offline_outputs.csv.gz",
    "../../output/static_distances/within_between.csv",
    "../../output/static_distances/control/control_summary.csv",
    "../../output/static_distances_subsets/within_between_subsets.csv",
    "../../output/static_distances_subsets/subset_models.csv",
    "../../output/static_distances_test/toy_results.csv",
    "../../output/interface_effect/input_cut.csv",
    "../../output/interface_effect/interface_distances.csv",
    "../../output/interface/interface_assignment.jsonl",
    "../../output/interface/parents.json",
    "../../output/interface/cross_branch_report.json",
    "../../output/mutation/campaign.json",
    "../../output/behavioral_levels/suite_levels.csv",
    "../../output/behavioral_levels/dataset_levels.csv",
    "../../output/behavioral_levels/dataset_levels_per_configuration.csv",
    "../../output/behavioral_levels/rank_comparison.csv",
    "../../output/behavioral_levels/rank_comparison_per_configuration.csv",
    "../../output/behavioral_levels/per_model.csv",
    "../../output/variance_decomposition/components.csv",
    "../../output/variance_decomposition/run_info.json",
    "../../output/offline_metrics/per_simulation.csv.gz",
    "../../output/offline_metrics/parameters.json",
    "../../output/reuse_test/reuse_test.json",
    "../../data/simulation_dataset/extraction_contexts.json",
    "../../data/simulation_dataset/initial_conditions.json",
    "config/config.yaml",
]


rule paper_numbers:
    input:
        files = [p for p in _PAPER_NUMBERS_FILES if _os.path.exists(p)],
        script = "workflow/scripts/paper_numbers.py",
    output:
        directory("../../output/paper_numbers"),
    shell:
        "python workflow/scripts/paper_numbers.py --out {output}"
