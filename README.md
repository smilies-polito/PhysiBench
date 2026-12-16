# PhysiBench: A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology

* PhysiBench open resource (benchmark suite and trajectory dataset, Zenodo): https://doi.org/10.5281/zenodo.25215429

* PhysiBench code (this repository, archived on Zenodo; DOI of all releases): https://doi.org/10.5281/zenodo.25300682

* PhysiBench preprint: Masera, M., Smeriglio, R., Bardini, R., Savino, A., & Di Carlo, S. (2026). A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology. [arXiv:2606.18215v1 \[cs.DB\] 16 Jun 2026](https://arxiv.org/abs/2606.18215)



The development of computational methodologies for analyzing biological dynamics is constrained by the limited availability and complexity of time-resolved datasets. Acquiring longitudinal data is costly, and its downstream use is often complicated by missing observations or irregular sampling. While large-scale simulation benchmark datasets exist for physical systems, they do not capture the emergent, stochastic, and hybrid multiscale nature of biological systems.

**PhysiBench (A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology)** addresses this gap by providing a curated dataset of simulation-ready intracellular models embedded in a uniform multiscale framework. Designed to accelerate data-driven method development, surrogate modeling, and comparative benchmarking, this resource allows researchers to generate, compare, and analyze multiscale biological simulations under consistent conditions.

Derived from seven open biological reference models, the dataset features:
* **A benchmark suite of 1,995 MaBoSS regulatory networks** (57 common interfaces × 35 mutants), selected for behavioural diversity from a mutation-based pipeline; 944 of them are recommended by the offline sensitivity screening. All models are provided with the files required for direct execution within the shared PhysiBoSS/PhysiCell framework.
* **1,800,000 precomputed time-resolved multiscale simulations:** 60 selected models × 2,000 simulation contexts × 5 initial cell configurations × 3 replicates, lowering the computational barrier to immediate reuse.

By coupling diverse intracellular Boolean networks with a consistent agent-based multicellular environment, PhysiBench retains key biological features, such as nonlinearity, stochasticity, feedback, and multiscale coupling, enabling robust, large-scale studies across a broad spectrum of bio-inspired systems.


<br>
<br>


# Table of Contents
- [Usage](#usage)
  - [Project Structure](#project-structure)
  - [Environment Setup](#environment-setup)
  - [Running the Workflow](#running-the-workflow)
  - [Remote Execution (HPC)](#remote-execution-hpc)
- [Examples](#examples)
- [Pipeline Steps](#pipeline-steps)
  - [1–2. Selection of diverse models (`rule selected_pool`)](#12-selection-of-diverse-models-rule-selected_pool)
  - [3. Offline screening simulations (`rule sampling`)](#3-offline-screening-simulations-rule-sampling)
  - [4. Model screening and dataset selection (`rule offline_metrics`, `rule filtering`)](#4-model-screening-and-dataset-selection-rule-offline_metrics-rule-filtering)
  - [5. Structural distances (`rule static_distances`)](#5-structural-distances-rule-static_distances)
  - [6. Trajectory dataset (`rule data_extraction_hpc`)](#6-trajectory-dataset-rule-data_extraction_hpc)
  - [7. Resource characterization (`rule resource_characterization`)](#7-resource-characterization-rule-resource_characterization)
  - [8. Interface effect (`rule interface_effect`)](#8-interface-effect-rule-interface_effect)
  - [9. Variance decomposition (`rule variance_decomposition`)](#9-variance-decomposition-rule-variance_decomposition)
  - [10. Release](#10-release-rule-release_suite_files-rule-export_dataset_files-rule-data_extraction_generate_manifest)
  - [11. Behavioral levels (`rule behavioral_levels`)](#11-behavioral-levels-rule-behavioral_levels)

<br>
<br>
<br>

# Usage

This project follows the standard Snakemake workflow structure, organizing configurations, rules, and scripts into dedicated directories. 

All workflow executions should be run from the root of the Snakemake pipeline, which is located in `src/tasks`. 

## Project Structure

The repository is organized as follows:

```text
.
├── examples/                   # Usage examples for the released suite and dataset
├── data/
│   ├── reference_models/       # Initial reference models to mutate
│   ├── boolean_models/
│   │   ├── online_protocols.json  # Released set of the 48 evaluation protocols (input)
│   │   ├── selected_pool/      # Pool produced by the selection (V0, V1, ... per family)
│   │   ├── benchmark_suite/    # RELEASED: the 1,995 models, manifest and screening files
│   │   └── filtered/           # The same models, one folder per family (input of the extraction)
│   ├── simulation_dataset/     # RELEASED: trajectory dataset (manifest, contexts, configurations, per-simulation files)
│   └── simulation_work/        # Working files of the extraction (stores, times), not released
├── output/
│   ├── interface/              # Selection, interface phase (per reference model)
│   ├── mutation/               # Selection, mutation phase (per interface): candidates,
│   │                           # replicate counts, distance matrices, selections, reports
│   ├── sampling/               # Raw data (sensitivity analysis)
│   ├── filtering/              # Statistics for the sampling step (sensitivity analysis)
│   ├── filtering_figures/      # Supplementary figure of the screening thresholds
│   ├── static_distances/       # Regulatory graphs, distance matrices, control set and figures
│   ├── static_distances_subsets/ # The same figures on the recommended and the dataset models
│   ├── static_distances_partial/ # Row blocks of the distance matrices (resume)
│   ├── static_distances_test/  # Test on small networks (table for the supplementary materials)
│   ├── resource_characterization/ # Descriptive tables and figures of the released suite (R1.2.a)
│   ├── interface_effect/       # What the interface assignment changes (R3.3.a)
│   ├── variance_decomposition/ # Variance components of the dataset outputs (R3.5.a)
│   ├── release/                # Records of the release steps (copies, export summary)
│   └── behavioral_levels/      # Behavioral statistics at four levels (R3.6.a, R1.2.b)
├── singularity/
│   └── container.def           # Definition file to build the Singularity container
└── src/
    ├── bin/
    │   ├── PhysiBench/          # PhysiBench Project directory
    │   └── physiboss/           # (created by src/bin/physiboss rule)
    └── tasks/     # Root directory to run the Snakemake pipeline
        ├── config/
        │   └── config.yaml     # All configurable hyperparameters and remote settings
        └── workflow/
            ├── env/
            │   └── env.yml     # Conda environment definition
            ├── rules/          # Directory containing all Snakemake rules (.smk)
            ├── scripts/        # Python scripts called by the rules
            └── Snakefile       # Main Snakemake orchestration file
```

## Environment Setup
You can set up the environment in two ways: using a **Singularity container** (recommended) or **manually via Conda**.

### Using Singularity (Recommended)
A Makefile is provided in the root directory to easily build and launch the container with the correct volume bindings.

The simulator version is pinned: the build checks out PhysiCell commit `69a23dbe` (release 1.14.2, 2025-01-31), which ships PhysiBoSS 2.2.3 and downloads MaBoSS v2.5.6. Every build therefore produces the same simulator used to generate the benchmark (`PHYSICELL_COMMIT` in the `makefile`).

To build the container (container.sif):

```bash
make container.sif
```

To launch the interactive shell inside the container:

```bash
make launch_container
```
Note: This automatically binds the necessary PhysiCell configuration directories and your current working directory. From the container shell:
```bash
conda activate PhysiBench
cd src/tasks
```

### Manual Setup (Conda)
If you prefer to work outside Singularity, you can create the environment with Conda using the provided YAML file:

```bash
conda env create -f src/tasks/workflow/env/env.yml
conda activate <env_name>
```

And manually build PhysiCell
```bash
make src/bin/physiboss
```

### Pipeline Configuration
All hyperparameters and pipeline settings are centralized in src/tasks/config/config.yaml. This file dictates the behavior of the entire workflow. 

The specific hyperparameters of individual steps of the pipeline will be documented below.

### Simulation settings (all stages)
Every stage simulates with the same settings: base-pool generation, selection, offline sampling and dataset extraction. The settings are defined once, in `SimulationParameters.get_defaults()` (`src/tasks/workflow/scripts/simulation_model_protocol.py`). Dataset extraction copies them from there (`data_extraction_hpc.extraction_sim_params`). The input threshold is set in the XML template (`src/bin/PhysiBench/config/PhysiCell_settings.xml`), which is copied into the container.

| Setting | Value |
|---|---|
| Duration (`max_time`) | 2160 min, one frame saved every 60 min (37 frames) |
| Diffusion step (`dt_diffusion`) | 1.0 min (it must divide the 60-min save interval) |
| Mechanics step (`dt_mechanics`) | 0.152 min configured, 1 min effective |
| Phenotype step (`dt_phenotype`) | 5.718 min configured, 6 min effective |
| Network calls (`intracellular_dt`, `scaling`) | about every 120 min (log-normal jitter, σ = 0.5); 1 MaBoSS unit = 1 min, so each call advances the network by 120 units |
| `input_sub` threshold | 20: substrate internalised since the last call, divided by the cell volume |
| Simulator switches (`write_live_counts`, `stop_on_extinction`, `cell_cap_live_only`) | on in the selection only (see the selection section), off in every other stage |

PhysiCell advances in diffusion steps. It runs mechanics (or phenotype) when the time elapsed since the last run exceeds that step minus half a diffusion step, and integrates over the elapsed time. That is why the effective steps differ from the configured ones. The diffusion step and the threshold were changed together on 2026-11-10 (OpenSpec change `diffusion-dt-1-threshold-20`). The diffusion step went from 0.256 to 1.0 min, to cut the time per simulation, and the threshold from 10 to 20. The threshold was retuned so that the fraction of cells with the input on matches the 0.256-min reference.

<br>


## Running the Workflow
To execute the pipeline, first navigate to the workflow root directory:

```bash
cd src/tasks
snakemake -j<n> all
```

Individual steps of the pipeline can be run using specific rule names:

* `snakemake -j1 selected_pool`: the selection, interface phase then mutation phase, then the pool in `data/boolean_models/selected_pool`. The simulations run on the HPC (see below). The phases are long-running clients, so launch them inside `screen` or `tmux`.
* `snakemake -j1 selection_reproducibility_test`, `selection_equivalence_test`, `selection_resimulation_test`: the three tests of the selection (see the selection section).
* `python workflow/scripts/seed_variation_check.py --container ../../remote_container.sif --model-dir <models dir> --model <model id>` (from `src/tasks`): run one protocol with the real simulator and several seeds, and check that different seeds give different simulations and that a seed above `2³¹ − 1` is refused. The fake simulator of the selection reproducibility test never reads the XML, so it cannot catch a seed the simulator ignores.
* `snakemake -j<n> sampling`: extract sampling of multiscale simulation outputs from the pool of models. Note: this step is time-consuming.
* `snakemake -j<n> filtering`: use the output of the sampling step to run the sensitivity analysis and filter the models pool.
* `snakemake -j<n> static_distances`: compute the structural distances between the released models (`structural_distance_test` runs the test on small networks).
* `snakemake -j<n> data_extraction_generate_manifest`: extract the multi-scale simulation dataset.
* `snakemake -j1 ../../output/simulations_run/by_id/<model_ID>` (rule `run_physiboss_by_id`) and `snakemake -j1 ../../output/simulations_run/by_name/<family>/<variant_ID>` (rule `run_physiboss_by_name`): run one local PhysiBoSS simulation of one released model, chosen by its `model_ID` in `variant_models_manifest.json` or by family and variant, with the protocol and initial population of the `protocol_*` and `ip_*` keys of `config.yaml`; the PhysiBoSS output is copied to the target folder. The model files are read from `data/boolean_models/filtered` (rule `filtered_flattened`).


## Remote Execution (HPC)
The simulation-heavy stages run on a Slurm cluster reached over SSH: the selection (`rule selected_pool`), offline screening (`rule sampling`) and the dataset (`rule reuse_test`, `rule data_extraction_hpc`). The machine running Snakemake (the client) packs the simulations into chunks, submits each chunk with `sbatch`, fetches the results and resubmits what is missing; an interrupted run resumes from what is on disk.

**On the cluster**, for each account used, one base directory containing:
- the sbatch script of the stage, from `hpc_setup_helper/`: `selection_pool_job.sh`, `sampling_pool_job.sh` or `extraction_pool_job.sh`, with `base=` set to that directory and the Slurm options (partition, time, memory) of your cluster;
- `container.sif`, built from `hpc_setup_helper/remote_container.def`, and a sandbox of it (`apptainer build --sandbox container_sandbox container.sif`), used on nodes without `squashfuse`; rebuild it whenever `container.sif` changes;
- `config_template/`, copied from `/opt/physibench_config_template` inside the container, and `tools/`, the Python files of `hpc_setup_helper/tools`;
- empty `jobs/`, `results/` and `logs/`.

SSH access must work with keys, without password prompts. Each simulation runs in a working directory on the node-local disk: on a network file system PhysiCell's own I/O makes it several times slower. At start the client checks every account over SSH (directories, scripts, tools and container identical across accounts).

**In `config.yaml`**: `remote_url` (user@host of the default account), `selection_remote_base` (base directory of the selection), and the blocks `OFFLINE_HPC` and `EXTRACTION_HPC`, one per stage:

```YAML
OFFLINE_HPC:
  remote_base: "/home/your-user/PhysiBench"      # base directory of the default account (remote_url)
  max_chunks: 15                                   # chunks in flight on this account at most
  extra_accounts:                                  # optional further accounts
    - name: second
      remote_url: "second-user@your-HPC-server-URL"
      remote_base: "/home/second-user/PhysiBench"
      max_chunks: 15
```

`execution_backend: "local-pool"` is the backend used for the released resource. The older backend `remote-per-job` (`hpc_setup_helper/run_job.sh`, `run_job_data_extraction.sh` and the keys `use_remote`, `remote_*_path`, `hpc_script_name`, `max_jobs_*`, `extraction_remote_*`) is still selectable but was not used.

# Examples

Two short scripts in `examples/` show how to use the released files. Both read only released files, with paths relative to the released folders.

- **Benchmark suite** (`examples/suite_models.py`): loads `variant_models_manifest.json` and `final_pool.csv` of the benchmark-suite folder, selects models by reference family (optionally only the recommended ones), and launches one PhysiBoSS simulation of a chosen model.
  ```
  # list the recommended EGF/TNF models (Python standard library only)
  python examples/suite_models.py --suite data/boolean_models/benchmark_suite --family EGFTNF --recommended
  # run model_ID 79: inside the container opened by `make launch_container` (it binds the PhysiCell
  # config and output folders the simulation writes to), from src/tasks
  cd src/tasks
  python ../../examples/suite_models.py --suite ../../data/boolean_models/benchmark_suite \
      --run 79 --out ../../output/examples/model_79 [--context 1000]
  ```
  The simulation uses the `protocol_*` and `ip_*` keys of `config.yaml`, as the rule `run_physiboss_by_id`; with `--context N` the stimulation of context `N` of the trajectory dataset (`extraction_contexts.json`) is used instead.
- **Trajectory dataset** (`examples/dataset_trajectories.py`, Python standard library only): reads `multiscale_simulations_manifest.json` and `extraction_contexts.json` of the dataset folder, filters simulations by model, initial configuration and stimulation period, loads the paired input-parameter and cell-data files, and writes the number of live and apoptotic cells at every saved time, with a summary per context (final live cells over initial cells, mean over the replicates).
  ```
  python examples/dataset_trajectories.py --dataset data/simulation_dataset \
      --model-id 79 --initial-condition 1 --min-period 300 --max-period 500 \
      --max-simulations 30 --out trajectories.csv
  ```
  Loading the manifest (1,800,000 records) takes a few seconds and about 3.5 GB of memory.

# Pipeline Steps

Each step is a Snakemake rule, run from `src/tasks` (inside the container). The methods are described in the paper; this section says what each rule does in the pipeline, how to run it, what it reads and writes, and which `config.yaml` keys control it. Every random operation is seeded from `config.yaml`; the seeds are listed at the end of section 1–2.

## 1–2. Selection of diverse models (`rule selected_pool`)
Builds the 1,995 benchmark models in two phases: first the interfaces of each reference model, then the mutants of each kept interface. In both phases candidates are drawn with a seed, simulated on the HPC on the 48 online-selection protocols, and the most distant ones are kept with the batch max-min rule (paper, Methods).

```bash
snakemake -j1 interface_selection     # phase 1: selects the interfaces of each reference model
snakemake -j1 interface_assignment    # writes output/interface/interface_assignment.jsonl (which source node took each interface role)
snakemake -j1 mutation_selection      # phase 2: selects the mutants of each kept interface
snakemake -j1 selected_pool           # writes the 1,995 models to data/boolean_models/selected_pool
```
The phases last days. A restart resumes from what is on disk, with the same draw and seeds. The rules declare only marker files (`done.json`), so Snakemake never removes selection data.

**Inputs**: `data/reference_models`, `data/boolean_models/online_protocols.json` (the 48 protocols, a released input; `rule protocol_set_check` regenerates it from `PROTOCOL_SEED` and checks it is byte-identical).
**Outputs**: `output/interface/`, `output/mutation/` (simulated counts, distances, kept candidates, reports), `data/boolean_models/selected_pool/` (per reference model `V<i>.bnd`, `V<i>.cfg`, `V<i>_mutations.json`, and `pool_index.json`), `output/interface/interface_assignment.jsonl` (released in this repository).
**Config**: `INTERFACE` and `MUTATION` blocks (batch rule `N`, `B`, `M`, HPC load), `SELECTION_STOP_F`, `SELECTION_HOAD_*` and `SELECTION_MAX_REPLICATES` (replicates per candidate), `SELECTION_ZERO_FRACTION`, `MIN_MUTATIONS`, `MAX_MUTATIONS`, `MAX_CREATED_NODES`, `MUTATION_P` (mutation operators), `online_protocols_file`, `selection_remote_base`.

**Tests**:
```bash
snakemake -j1 selection_reproducibility_test   # whole pipeline twice on a small config, fake simulator
snakemake -j1 selection_equivalence_test       # interface phase replayed on the recorded counts
snakemake -j1 selection_resimulation_test      # 42 real simulations, local container vs recorded counts
```
- **Reproducibility.** Runs interface, assignment, mutation and pool twice on a small configuration, with a fake simulator and a local stand-in for the HPC. Every output must be identical; each seed changed alone must change the outputs, and a changed `PROTOCOL_SEED` must be refused.
- **Equivalence.** Replays the interface phase on the recorded counts; it must give the same selections and records as the recorded run.
- **Re-simulation.** Simulates again, in the local container, the first parent and the first kept mutant of each reference model on 3 protocols; live and sector counts must be identical frame by frame.
- The tests work under `output/tests/` and never touch the selection outputs.

**Seeds** (`config.yaml`, none with a default in the code): `PROTOCOL_SEED` 41 (online-selection protocols and their initial configurations), `INTERFACE_SEED` 42 (interface candidates), `MUTATION_SEED` 43 (mutant candidates), `SAMPLING_SEED` 44 (offline-screening contexts and initial configurations), `EXTRACTION_GRID_SEED` 46 (shared 2,000-context grid), `REPLICATE_SEED` 47 (selection replicates), `SELECTION_RANDOM_BASELINE_SEED` 48 (random baseline of the selection reports), `INITIAL_CONDITIONS_SEED` 49 (the 5 initial configurations shared by offline screening and the dataset), `STATIC_DISTANCE_SEED` 42 (static distances).

## 3. Offline screening simulations (`rule sampling`)
Simulates every model of the pool on the 215 offline-screening contexts, 3 replicates each (1,286,775 simulations), on the HPC.

**Run**: `snakemake -j1 sampling` (takes days).
**Inputs**: `data/boolean_models/selected_pool`, `data/simulation_dataset/initial_conditions.json`, `data/simulation_dataset/extraction_contexts.json` (contexts 1–215).
**Outputs**: `output/sampling`, `output/sampling.done`.
**Config**: `sampling_number_of_contexts` (215), `REPLICATES` (3; the PhysiCell seed of a simulation is its replicate number minus one), `OFFLINE_HPC`.

The shared definitions are written by two rules: `initial_conditions` (the 5 initial configurations, `INITIAL_CONDITIONS_SEED`) and `extraction_contexts` (the 2,000 contexts, a seeded covering array of strength 3, of which the first 215 are the offline-screening contexts). Both files are released in `data/simulation_dataset/`.

## 4. Model screening and dataset selection (`rule offline_metrics`, `rule filtering`)
`offline_metrics` measures every offline simulation at its final frame. `filtering` computes the four screening metrics of each model (population, position, fragmentation, shape), marks the recommended models (at least one metric passed: 944 of 1,995) and selects the 60 models of the trajectory dataset. No model is removed: all 1,995 are released with their metric values.

**Run**: `snakemake -j1 filtering`; `snakemake -j1 screening_threshold_figure` (supplementary Figure S1).
**Outputs**:
- `output/offline_metrics/per_simulation.csv.gz`: one row per offline simulation (released in the suite)
- `output/filtering/final_pool.csv`: one row per model, metric values and `recommended` (released in the suite)
- `output/filtering/model_selection.json`: the 60 dataset models with their selection metric, criterion and score (released in the suite)
- `output/filtering/recommended_models.csv`, `offline_filter_report.json`, `sensitivity_analysis_output.ipynb` (executed notebook; the copy of the released run is `docs/sensitivity_analysis_output.ipynb`)
- `output/filtering_figures/`: supplementary Figure S1 and its table
- `data/boolean_models/benchmark_suite`: the model files and `variant_models_manifest.json`; `rule filtered_flattened` copies them to `data/boolean_models/filtered` (one folder per family), the layout read by the simulation rules

**Config**: the `offline_filter` block (thresholds and measurement) and the `dataset_selection` block. No random operation.

## 5. Structural distances (`rule static_distances`)
Builds the signed, directed regulatory graph of every released model from its `.bnd` rules (`regulatory_graph.py`) and computes three distances between every pair of models, with the libraries' default parameters:
- Ipsen-Mikhailov (formula of `netrd` 0.3.0 `IpsenMikhailov`, hwhm 0.08, function `ipsen_mikhailov`): each spectral density is normalized by the number of nodes of its own graph. `netrd` 0.3.0 uses the count of the first graph for both; for graphs of equal size the two values are the same.
- Portrait Divergence (`netrd` 0.3.0 `PortraitDivergence`).
- Network Gromov-Wasserstein (`POT` 0.9.7.post1, `ot.batch.solve_gromov_batch`, loss `sqeuclidean`, `symmetric=False`).

A control set (each reference model and node-permuted copies of it) is computed with the suite.

**Run**: `snakemake -j1 static_distances`; `snakemake -j1 structural_distance_test` (small networks with known arcs, and the Ipsen-Mikhailov normalization: equal to `netrd` on graphs of equal size, independent of the argument order otherwise; the rule fails on any mismatch); `snakemake -j1 structural_distance_subsets` (the same figures and table for the 944 recommended and the 60 dataset models, from the saved matrices).
**Outputs**: `output/static_distances/` (`regulatory_graphs.csv` with one row per arc of every model, `models.csv`, the three distance matrices `distances_<measure>.npy`, `within_between.csv`, `control/`, `figures/`, `run_info.json`), `output/static_distances_test/toy_results.csv|md`, `output/static_distances_subsets/`.
**Config**: `STATIC_DISTANCE_MEASURES`, `STATIC_DISTANCE_CONTROL_COPIES` (8), `STATIC_DISTANCE_SEED` (42), `STATIC_DISTANCE_MAX_PER_FAMILY` (-1 = all models), `STATIC_DISTANCE_NUM_PROCESSES`.

## 6. Trajectory dataset (`rule data_extraction_hpc`)
Simulates the 60 dataset models on the 2,000 shared contexts × 5 initial configurations × 3 replicates (1,800,000 trajectories), on the HPC. The chain is: `reuse_test` (14 offline simulations redone with the dataset code; they must be identical) → `convert_sampling_to_dataset` (the offline simulations of the 60 models are reused) → `data_extraction_hpc` (simulates only what is missing) → `data_extraction_generate_manifest` (section 10).

**Run**: `snakemake -j1 data_extraction_generate_manifest`.
**Inputs**: `output/filtering/model_selection.json`, `data/simulation_dataset/initial_conditions.json`, `data/simulation_dataset/extraction_contexts.json`.
**Outputs**: working files in `data/simulation_work` (`extraction_work_dir`, not released); the released files are written by section 10.
**Config**: `extraction_number_of_contexts` (2000), `extraction_grid_size`, `extraction_save_time` (60), `OFFLINE_EXTRACTION_MAX_LIVE_CELLS`, `EXTRACTION_HPC`, `local_pool_extraction_time_limit*`.

- **Seeds.** The PhysiCell random seed of a simulation is its replicate number minus one (0, 1, 2), as in offline screening. It is the same for every model, context and initial condition, and it is recorded in the simulation manifest.
- **Stimulation minutes.** PhysiCell reads `treatment_period` and `treatment_duration` as whole minutes and drops the decimals. All periods of the 2,000 contexts are whole minutes. The duration loses its decimals in 1,275 contexts, by less than 1 minute (e.g. 172.8 becomes 172). `extraction_contexts.json` gives the values before this truncation.
- **Cell cap.** Offline screening and the dataset stop a simulation above `OFFLINE_EXTRACTION_MAX_LIVE_CELLS` (20,000) live cells. The simulation is kept; `stop` and `n_frames` in the manifest record it.
- **Failures.** A failed simulation is resubmitted once; if it fails again it is listed in `abandoned_simulations.csv` and the stage does not write its completion file.
- **Other models.** Any model of the suite can be simulated on the same contexts. Set `extraction_models` in `config.yaml` to a list of `model_ID` of `final_pool.csv`, e.g. `[0, 1817]`, and run `snakemake data_extraction_generate_manifest`. The model files are read from `selected_pool`. The model list, working files, completion files and exported dataset go to `extraction_models_dir` (default `data/simulation_other_models`), so the released dataset is not touched. Contexts, initial conditions, replicates and seeds are the same as for the 60 dataset models. With `extraction_models: null` (default) the workflow simulates the 60 models of `model_selection.json`.

## 7. Resource characterization (`rule resource_characterization`)
Descriptive statistics of the 1,995 released models: network size, node degrees, mutation operations and changed rules with respect to the parent interface, and offline outputs, for the suite, per family and for recommended versus not recommended models. No random operation.

**Run**: `snakemake -j1 resource_characterization`.
**Outputs**: `output/resource_characterization/` (`models.csv`, `node_degrees.csv.gz`, `offline_outputs.csv.gz`, `summary.csv`, `figures/`, `run_info.json`).

## 8. Interface effect (`rule interface_effect`)
What the interface assignment changes in each source model: the regulatory arcs removed or added by the assignment (57 parent interfaces), and the behavioral distances between the interface candidates of each family. No random operation.

**Run**: `snakemake -j1 interface_effect`.
**Outputs**: `output/interface_effect/` (`input_cut.csv`, `interface_distances.csv`, `interface_pairs.csv.gz`, `figure_interface_distances.pdf|png`, `run_info.json`).

## 9. Variance decomposition (`rule variance_decomposition`)
Splits the variance of the dataset outputs (live cells over initial cells, live cells per sector, aggregates, at the final frame) into model, context, initial configuration, their interactions and the stochastic replicates, with a random-effects ANOVA (method of moments). No random operation.

**Run**: `snakemake -j1 variance_decomposition`.
**Outputs**: `output/variance_decomposition/` (`per_simulation.csv.gz`, `components.csv`, `run_info.json`).

## 10. Release (`rule release_suite_files`, `rule export_dataset_files`, `rule data_extraction_generate_manifest`)
Writes the two released folders, unzipped, with the directory organization of the paper (Data Records). Packing into zip files and the upload to Zenodo are not part of the pipeline.

```
data/boolean_models/benchmark_suite/
|-- variant_models_manifest.json
|-- final_pool.csv
|-- per_simulation.csv.gz
|-- model_selection.json
`-- <reference_model>_<variant_ID>_<model_ID>/{model.bnd, model.cfg}

data/simulation_dataset/
|-- multiscale_simulations_manifest.json
|-- initial_conditions.json
|-- extraction_contexts.json
|-- <reference_model>/{<variant_ID>.bnd, <variant_ID>.cfg}
`-- <reference_model>_<variant_ID>_<model_ID>/data/
    |-- input_parameters/input_parameters_<IC>_<context>_<replicate>.json
    `-- cell_data/cell_data_<IC>_<context>_<replicate>.json.gz
```

**Run**: `snakemake -j1 release_suite_files data_extraction_generate_manifest`.
- `release_suite_files` copies `final_pool.csv`, `model_selection.json` and `per_simulation.csv.gz` into the suite folder.
- `export_dataset_files` writes the two files of each simulation from the working files. It can be stopped and restarted.
- `data_extraction_generate_manifest` writes the manifest, one entry per simulation, and fails on missing or extra simulations.
- **Model files.** Every `model.cfg` contains `seed_pseudorandom=37;`. PhysiBoSS ignores it: the MaBoSS engine of each cell receives its seed from the PhysiCell random generator. It is kept because the released files are those that were simulated; users who run the models with MaBoSS alone start from seed 37 and can change that line.

## 11. Behavioral levels (`rule behavioral_levels`)
Variability, outlier strength and mean absolute correlation of the four screening metrics, with the definitions of the dataset selection, at four levels: all 1,995 models; recommended versus not recommended; the 60 dataset models on the 215 screening contexts; the same models on the 1,785 held-out contexts, with the rank comparison between the two context sets. It also checks that the recommended flags and the selection scores of the 60 models are reproduced. No random operation.

**Run**: `snakemake -j1 behavioral_levels` (after `data_extraction_hpc`).
**Outputs**: `output/behavioral_levels/` (`suite_levels.csv`, `dataset_levels.csv`, `dataset_levels_per_configuration.csv`, `per_model.csv`, `rank_comparison.csv`, `tables.tex`, `run_info.json`).
**Config**: the `offline_filter` and `dataset_selection` blocks, `behavioral_levels_dir`.
