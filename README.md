# PhysiBench: A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology

* PhysiBench open resource (benchmark suite and trajectory dataset, Zenodo): https://doi.org/10.5281/zenodo.25215429

* PhysiBench preprint: Masera, M., Smeriglio, R., Bardini, R., Savino, A., & Di Carlo, S. (2026). A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology. [arXiv:2606.18215v1 \[cs.DB\] 16 Jun 2026](https://arxiv.org/abs/2606.18215)



The development of computational methodologies for analyzing biological dynamics is constrained by the limited availability and complexity of time-resolved datasets. Acquiring longitudinal data is costly, and its downstream use is often complicated by missing observations or irregular sampling. While large-scale simulation benchmark datasets exist for physical systems, they do not capture the emergent, stochastic, and hybrid multiscale nature of biological systems.

**PhysiBench (A benchmark suite of intracellular Boolean model variants and multiscale simulations for computational biology)** addresses this gap by providing a curated dataset of simulation-ready intracellular models embedded in a uniform multiscale framework. Designed to accelerate data-driven method development, surrogate modeling, and comparative benchmarking, this resource allows researchers to generate, compare, and analyze multiscale biological simulations under consistent conditions.

Derived from seven open biological reference models, the dataset features:
* **A benchmark suite of 1,995 MaBoSS regulatory networks** (57 common interfaces × 35 mutants), selected for behavioural diversity from a mutation-based pipeline; 944 of them are recommended by the offline sensitivity screening. All models are provided with the files required for direct execution within the shared PhysiBoSS/PhysiCell framework.
* **1,800,000 precomputed time-resolved multiscale simulations:** 60 selected models × 2,000 simulation contexts × 5 initial cell configurations × 3 replicates, lowering the computational barrier to immediate reuse.

By coupling diverse intracellular Boolean networks with a consistent agent-based multicellular environment, PhysiBench retains key biological features—such as nonlinearity, stochasticity, feedback, and multiscale coupling—enabling robust, large-scale studies across a broad spectrum of bio-inspired systems.


<br>
<br>


# Table of Contents
- [Overview](#overview)
- [Usage](#usage)
  - [Project Structure](#project-structure)
  - [Environment Setup](#environment-setup)
  - [Running the Workflow](#running-the-workflow)
  - [Remote Execution (HPC)](#remote-execution-hpc)
- [Examples](#examples)
- [Pipeline Steps](#pipeline-steps)
  - [1–2. Budget-driven selection of diverse models (`rule selected_pool`)](#12-budget-driven-selection-of-diverse-models-rule-selected_pool)
  - [3. Sensitivity Analysis & Sampling (`rule sampling`)](#3-sensitivity-analysis--sampling-rule_sampling)
  - [5. Static Distance Validation (`rule static_distances`)](#5-static-distance-validation-rule_static_distances)
  - [6. Multiscale Simulation Extraction (`rule data_extraction_hpc`)](#6-multiscale-simulation-extraction-rule_data_extraction_hpc)

<br>
<br>
<br>

# Overview

![PhysiBench pipeline: construction of the benchmark suite (source models, common interface, mutation, online selection, offline screening) and generation of the trajectory dataset (model selection, multiscale simulation)](docs/figures/Pipeline.png)

*Figure 2 of the paper: the PhysiBench pipeline.*

The workflow consists of several key stages designed to generate and validate a structurally diverse dataset of Boolean models and their multiscale simulations:

1. **Interfaces** (interface phase): each source reference model receives a minimal, consistent interface (one input node and three output nodes). Candidate interfaces are kept only if the input reaches all three outputs in the regulatory graph. They are drawn and simulated per reference model, and the 10 that are farthest apart are kept with a budget-driven batch rule (below). All of them are kept when a model has 12 valid interfaces or fewer. This gives 57 parent interfaces.

2. **Mutants** (mutation phase): for each parent interface, mutants are drawn (each one is the interface plus a log-uniform number of mutations, kept only if the mutation touches the input-to-output path, the input still reaches all three outputs, and it is not logically equal to the interface or to an earlier mutant), simulated, and the 35 that are farthest apart are kept with the same batch rule. The result is the pool of 57 × 35 = 1,995 candidate models.

   In both phases every candidate is simulated on the 48 released evaluation protocols with a run-time number of replicates (Hoad's rule in blocks of 2, capped at 15). Candidates that die in almost every protocol are removed after the first 2 replicates. Candidates are compared with the energy distance between their sets of replicate signatures. Only effective (complete) candidates count. The pool grows by batches, and the `N` farthest-apart models are picked by max-min. A phase stops when fewer than 5 % of a new batch are farther than `r` (the smallest distance among the picks) from every pick, or at a cap.

3. **Sensitivity Analysis & Sampling** (rule `sampling`): Conducts an off-line sensitivity evaluation by simulating the variant models across hundreds of biological contexts. This step uses the PhysiBoSS multiscale framework to evaluate each model under distinct combinations of stimulation and spatial parameters.

4. **Offline Sensitivity Screening** (rules `offline_metrics`, `filtering`): Measures, on the offline simulations, four properties of the live cells at the final frame (population per sector, position, fragmentation, shape) and flags as recommended the models whose response varies enough across contexts for at least one of them. No model is removed: all 1,995 models are released with their metric values.

5. **Static Distance Validation** (rules `static_distances`, `structural_distance_test`): Converts each released model into its signed, directed regulatory graph and computes three library distances on every pair of models: Ipsen-Mikhailov (structure only), Portrait Divergence (structure and direction) and network Gromov-Wasserstein (structure, direction and sign). A control set of permuted reference models and a test on small networks with known arcs come with it.

6. **Multiscale Simulation Extraction** (rule `data_extraction_hpc`): Executes the final, large-scale dataset generation across High-Performance Computing (HPC) resources. It runs a massive grid of parameterizations to extract and save precomputed, time-resolved simulation trajectories for downstream analysis.

7. **Resource Characterization** (rule `resource_characterization`): Describes the released suite: network size and node degrees, how the rules of each model differ from its parent interface model, and the offline outputs, per family and for recommended versus non-recommended models.

8. **Interface Effect** (rule `interface_effect`): Measures what the interface assignment changes in each source model: the arcs removed at the input node, and the distances between interfaces of the same family on the 48 phase-1 protocols.

9. **Variance Decomposition** (rule `variance_decomposition`): Splits the variance of the dataset outputs at the final frame into the parts due to the model, the context, the initial configuration, their interactions and the stochastic replicates, with a classical random-effects ANOVA on the complete, balanced design.

10. **Release** (rules `release_suite_files`, `export_dataset_files`, `data_extraction_generate_manifest`): Writes the released benchmark suite and trajectory dataset, unzipped, with the directory organization declared in the paper.

11. **Behavioral Levels** (rule `behavioral_levels`): Reports the variability, outlier strength and mean absolute correlation of the four offline-screening metrics at four levels (suite, recommended and not recommended models on the screening contexts; the dataset models on the screening and on the held-out contexts, per initial configuration), with the definitions of the dataset selection, and compares the order of the dataset models between the two context sets.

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
For computationally intensive tasks (sampling and data extraction), the workflow natively supports remote execution on HPC systems.

Configuring remote execution requires:
* Configuring specific fields in the `config.yaml` file.
* Configuring the HPC server to accept and run incoming jobs.

### Configuring the HPC server

Communication between the machine running the pipeline and the remote HPC server happens through SSH. The pipeline:
* Sends the JOBs data to a specific HPC Server directory though *scp*.
* Runs the job by executing a shell script through SSH.
* Checks for completed and failed jobs by checking specific remote directories.

In order to set up the HPC server:
* Ensure the remote server is accessible through SSH, with SSH keys set up to prevent login prompts.
* Create directories for `running jobs` (temp directory), for `completed jobs` and for `failed jobs`.
* Create a `submission script` in the HPC server. This scripts must:
  * Accept a CLI argument *job_name*
  * Look for job data in the temp directory.
  * Schedule the job on a SLURM Queue.
  * Move results to the completed job directory, and move failed jobs to the failed jobs directory.

#### Submission Script and Singularity Container

Two models for submission scripts are available in the hpc_setup_helper directory:
 * `run_job.sh`: Used to execute Physiboss simulations, and preserve the entire simulation output. This is the behavior expected by the simulation and filtering pipeline.
  * `run_job_data_extraction.sh`: Used to execute Physiboss simulations, and produce a synthetic and compressed JSON output. This is the behavior expected by the data_extraction pipeline, and is preferred as it reduces the size of the generated data.


The scripts use a Singularty container to actually execute the jobs. The definition for the container is provided in `hpc_setup_helper/remote_container.def`.


The script must be personalized:
* Set the machine-specific SLURM configuration.
* Set the desired paths for the input and output directories.
* Set the path to the image of the singularity container built with `hpc_setup_helper/remote_container.def`.

#### Selection on the HPC

The selection uses its own sbatch script, `hpc_setup_helper/selection_pool_job.sh`. Each job takes a chunk of candidates and runs all their replicates on the node itself, with the failure rule, so no round trip to the client is needed. Everything lives in one base directory on the HPC (`selection_remote_base` in `config.yaml`):

```text
BASE/
├── selection_pool_job.sh    # the client submits it as: cd BASE && sbatch selection_pool_job.sh <chunk>
├── container.sif            # remote_container.sif
├── container_sandbox/       # apptainer build --sandbox container_sandbox container.sif (once)
├── config_template/         # /opt/physibench_config_template copied out of the container
├── tools/                   # selection_chunk_worker.py, replicate_rule.py, local_pool_backend.py,
│                            # physiboss.py, simulation_model_protocol.py, initial_positions.py,
│                            # sector_counts.py, postprocess.py
├── jobs/  results/  logs/   # created empty; logs/ must exist before the first submission
```

Build the sandbox once: on nodes without `squashfuse`, apptainer otherwise converts the whole `.sif` at every `exec` (measured: a 5 s simulation waiting about 25 min). The sbatch script uses `container_sandbox/` when it exists. The filtering and extraction pool scripts (`sampling_pool_job.sh`, `extraction_pool_job.sh`) use the same logic and need the same sandbox in their base directory; the `remote-per-job` scripts (`run_job.sh`, `run_job_data_extraction.sh`) still start the `.sif` directly. Rebuild the sandbox whenever `container.sif` changes.

Each simulation runs in its own working directory on the node-local disk, `/tmp/physibench_<SLURM job id>/`, not under `BASE/jobs` (Legion does not set `$TMPDIR`). Only its 37 live counts and its sector counts (live cells in each of the 9 sectors of a 3 × 3 grid, at each of the 37 frames) reach `BASE/jobs/<chunk>/counts/`, next to `state/`, and that is all a resubmitted chunk needs to resume. Measured on one Legion node on 2026-11-10, dt 1.0, real time per simulation:

| case | node-local disk | BeeGFS (`/mnt/beegfs`) | NFS (`/home`) |
|---|---|---|---|
| about 1000 cells (cell_cycle__I069, protocol 0) | 5.0 s | 7.9 s | 12.6 s |
| about 3000 cells (cell_cycle__I090, protocol 22) | 12.4 s | 19.4 s | 35.6 s |

NFS stays slow even when no frame is saved, so the cost is the I/O PhysiCell does on its working directory while it runs. The sbatch script removes the local root on every exit path, including the walltime `SIGTERM`, after stopping the worker and writing `clustering.tar`. For a simulation that fails (`error`, `early_termination`, `cell_cap`), the last 64 KB of its stdout and stderr are kept in `failed_logs/<candidate>__r<replicate>_p<protocol>.stdout|.stderr`. They travel in `clustering.tar` and end up in the set directory on the client. Offline filtering and extraction still write under their base directory.

#### Offline filtering and extraction on the HPC

Both stages (`rule sampling`, `rule data_extraction_hpc` and `rule reuse_test`) use the `local-pool` backend. Each stage has its own accounts block in `config.yaml`, `OFFLINE_HPC` and `EXTRACTION_HPC`, with the same shape:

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

Every account has its own base directory, laid out like the selection's:

```text
BASE/
├── sampling_pool_job.sh  extraction_pool_job.sh   # with base="BASE" set in each script
├── container.sif  container_sandbox/
├── config_template/  tools/                       # the same files on every account
├── jobs/  results/  logs/
```

- **Submission.** The client runs `cd BASE && sbatch <pool script> <attempt>`, so the script is found and its Slurm logs stay in `BASE`.
- **Choice of the account.** Each new attempt goes to the account with the most free places (cap minus attempts in flight), ties broken by config order. With no free place it waits on the client. An attempt stays on its account until it is fetched; the next attempt of the same chunk may go elsewhere, because it carries only the missing simulations.
- **Extraction queue.** One chunk is one model on one block of 500 contexts, with all conditions and replicates, minus the simulations already present. All models share one queue: contexts 1-500 of every model first, then 501-1000, and so on. A free place takes the next chunk without waiting for the earlier blocks to end.
- **Records.** After `sbatch` the client writes `chunk_logs/<attempt>/submitted.json` (account, Slurm job id, simulations), and closes it after the fetch. A restarted client adopts the open records: it follows those attempts to the end instead of submitting them again, and counts them against the caps. An open record on an account no longer in the config stops the client, naming it. `max_chunks: 0` drains an account.
- **Preflight.** At start the client checks every account over ssh: the directories exist; `base=` in the stage's pool script equals the account's `remote_base`; the sha256 of the script (without its `base=` line), `tools/`, `config_template/` and `container.sif` equal those of the default account. `--no-preflight` skips it (tests only).

#### Python tools on the HPC

The remote execution script also look for two python scripts: postprocess_time.py and postprocess.py. These scripts can be moved into any directory of the HPC, and their path can be specified in the `hpc_setup_helper/run_job_data_extraction.sh` script under the variable `PYTHON_TOOLS_PATH`

### Config.yaml fields

You can configure this by editing the dedicated HPC sections in config.yaml.

Standard HPC execution fields:

```YAML
# Remote execution settings
use_remote: false           # Set to true to enable HPC for the sampling/filtering step
remote_user: "your-user"   # Remote user on HPC
remote_host: "your-HPC-server-URL" # Host address on HPC
remote_url: "your-user@your-HPC-server-URL" # Combination of user and host
remote_results_path: "/home/your-user/.../results" # Where HPC stores results
remote_failed_path: "/home/your-user/.../failed_jobs"      # Where HPC stores failed jobs
remote_temp_path: "/home/your-user/.../masera/jobs"               # Temp dir on the HPC where jobs are sent
hpc_script_name: "your-user/.../run_job.sh"                           # Script on the HPC to launch jobs
max_jobs_stop: 480          # Threshold to stop sending new jobs
max_jobs_resume: 210        # Threshold to resume sending new jobs
```

Data Extraction HPC fields:

```YAML
# Remote execution settings for the data extraction step
extraction_remote_base: "/home/your-user/..."           # Base directory on the HPC
extraction_remote_results: "/home/your-user/.../results" # Directory for extraction results
extraction_remote_script: "/home/your-user/.../run_job.sh" # Remote script for this specific task
```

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

## 1–2. Budget-driven selection of diverse models (`rule selected_pool`)
**Description**: Builds the candidate pool in two phases with the same procedure:
1. draw structurally valid candidates (seeded, without repetition);
2. simulate each one with a run-time number of replicates (Hoad's rule in blocks of 2, capped at 15);
3. compare candidates with the energy distance between their sets of replicate signatures;
4. keep the `N` candidates that are farthest apart, with the batch rule below.

One driver, `selection_driver.py`, runs both phases. The **interface** phase works per reference model on its interfaces. The **mutation** phase works per kept interface on its mutants. Each unit (a reference model, or an interface) stops by itself. The driver applies the batch rule online: it checks a unit as soon as its first `2B`, `3B`, … effective candidates are known, and sends a stopped unit no new chunk.
- **Structural filter.**
  - In the regulatory graph (edge X→Y when X appears in the logic or rates of Y), an interface is a candidate only if its input reaches the three outputs `Survival`, `Apoptosis` and `NonACD`.
  - A mutant is a candidate only if a node whose rule changed lies on the input-to-output path of the interface or of the mutant, and the input still reaches the three outputs.
  - For mutants the comparison is **logical** (draw `filter_version` 2):
    - each rule is reduced to its essential variables and its truth table, evaluated with MaBoSS semantics (`+ − * /` in double precision, non-zero means true, NaN and inf included);
    - a rewrite such as `B & A` for `A & B` is not a change, and a mutant logically equal to its interface or to an earlier mutant is rejected;
    - graph edges come only from variables that change the result.
  - Rules with more than `CANON_MAX_VARS` (16) variables are compared as text, and this is counted as `canon_fallback`.
- **Signature.** One replicate is the 48 protocols × 36 frames of `z = ln((N + 1) / (N0 + 1))`, with N the live cells and N0 the cells placed by the protocol. N0 is the same for every model under a protocol, so distances equal those computed on `ln(1 + N)`.
- **Replicates.** Hoad, Robinson and Davies (2007), with the jackknife standard error of the noise `S²` (mean per-cell variance across replicates). The precision is `d_n = z·SE_n/S²_n`.
  - Replicates come in blocks of 2. The first check is at 4, because with 2 the jackknife does not exist.
  - At the first `n` with `d_n ≤ e`, one more block confirms. If `d_{n+2} ≤ e`, the candidate stops.
  - At most 15 replicates. A candidate that reaches 15 stops with the flag `cap_reached` and is used like the others.
  - The precision `e` (`SELECTION_HOAD_E`) is 0.20, chosen with a pilot run (15 replicates for 30 candidates of cell_cycle and EGFTNF): 91–96 % of the candidates stop before the cap, against 64–81 % with 0.15.
  - Each replicate has its own seed, derived from `REPLICATE_SEED`, the candidate and the replicate number, and kept in `[0, 2³¹ − 1]`: PhysiCell reads `random_seed` as a signed 32-bit integer and saturates larger values.
- **Zero-signature filter.** After the first block, a candidate whose mean signature has 0 live cells in at least 70 % of its 1,728 entries (`SELECTION_ZERO_FRACTION`) is removed, with reason `zero_signature`. Such a model does not respond to the protocols. It costs no further replicate and is not selected, but its counts are kept.
- **Failures.** A candidate is discarded if any of its simulations fails after one retry with the same seed: simulator error, early termination, or the cell cap of 3,500 (`user_parameters/max_live_cells`; `MAX_ALIVE_CELLS` in `main.cpp` when the node is absent), reported separately as `cell_cap`. In the selection the cap counts live cells only.
- **Simulator switches (selection only).** The selection turns on three switches of the simulator (`write_live_counts`, `stop_on_extinction`, `cell_cap_live_only`, in `<user_parameters>`). No other stage turns them on: they are off in the XML template, and absent means off.
  - PhysiCell writes the live-cell count of each saved frame (cycle phase code 14, the rule `postprocess.py` uses for "alive") to `output/live_counts.txt`. The node worker reads the counts from there and does not run `postprocess.py`, so each selection simulation starts the container once.
  - When a saved frame has no live cell, PhysiCell prints an extinction marker and stops. The worker fills the remaining frames with 0. This is exact: dead cells do not revert and nothing adds cells, so the count cannot leave 0. A run that ends early without the marker is still an early termination.
  - **Sector counts** (switch `sectors` of each phase: off for interface, on for mutation). The worker also stores `"sectors"`: the live cells in each of the 9 sectors of a 3 × 3 grid over `[−206, 206]²`, at each of the 37 frames. The index is `row·3 + column`, with rows from the bottom, as in the initial-position coverage check.
    - They are read by `sector_counts.py` (standard library only) from the output PhysiCell already writes, before the working directory is deleted, and padded with zero rows after an extinction stop.
    - Each row must sum to that frame's live count, otherwise the simulation is an environment error and is rerun.
    - They are not used by the selection: they are kept for the offline filtering stage. Count lines written before 2026-11-15 have no sectors.
- **Distance.** `D = √ℰ`, where `ℰ` is the energy distance (V-statistic) between the empirical distributions of the replicate signatures of two candidates, with the RMS distance over the 1,728 values as base distance. It is an exact metric on the data.
- **Batch rule** (`selection_maxmin.batch_maxmin`). The rule counts only **effective** candidates, that is complete ones, in draw order.
  1. The pool is the first `B` effective candidates. Max-min picks `N` of them: first the candidate with the largest sum of distances, then always the one farthest from the picks so far, with ties to the earliest drawn.
  2. `r` is the distance of the last pick to the earlier ones, so any two picks are at least `r` apart. `cover` is the largest distance of a pool candidate to its nearest pick.
  3. The next `B` effective candidates are the batch, and `f` is the share of the batch farther than `r` from every pick.
  4. **Stop if `f < 0.05`** (`SELECTION_STOP_F`, strict). Otherwise the batch joins the pool and the steps repeat, up to the cap `M`.
  5. At the stop the checked batch joins the pool, and the `N` picks over the whole pool are kept.

  There are no clusters and no medoids. The final record also gives a random baseline: the median, minimum and maximum of the smallest distance among `N` candidates drawn at random from the same pool (`SELECTION_RANDOM_BASELINE_SEED`, `SELECTION_RANDOM_BASELINE_DRAWS`). The cross-branch report lists the minimum, the percentiles and the 50 closest pairs of kept models, with no threshold.
- **Interface phase** (`INTERFACE`: `N` 10, `B` 100, `M` 1000).
  - cell_cycle stops at 300 effective candidates (5/100 beyond `r` at 200, then 0/100), and EGFTNF, drosophila, gastric_cancer and prostate_cancer stop at 200.
  - Reference models with at most `NUM_GENERICS_BY_FAMILY` (12) valid interfaces (macrophage 6, tnf_cell_fate 1) are not selected: every interface that completes is kept (`take_all`).
  - `parents.json` holds the 57 parents.
- **Mutation phase** (`MUTATION`: `N` 35, `B` 350, `M` 1050, so 57 × 35 = 1,995 models). An interface is checked when its first 700 and 1,050 effective mutants are known and every earlier mutant has finished.

### Rules
```bash
# from src/tasks, in a screen on the client (inside the PhysiBench container): the phases last days
snakemake -j1 interface_selection     # output/interface/done.json (protected)
snakemake -j1 interface_assignment    # output/interface/interface_assignment.jsonl
snakemake -j1 mutation_selection      # output/mutation/done.json (protected)
snakemake -j1 selected_pool           # data/boolean_models/selected_pool, output/mutation/cross_branch_report.json
```
The rules call `selection_driver.py run --phase interface|mutation`, `interface-assignment` and `pool`. Snakemake removes a job's declared outputs before rerunning it and after a failed job, so the rules declare only marker files (`done.json`, protected), never the data directories. `parents.json` is not declared either: the driver writes it just before `done.json`.
- **Resume.** A restart resumes from what is on disk, with the same draw and the same seeds. If every unit has stopped and no chunk is in flight, the driver only checks the selection files and writes `done.json`, with no ssh.
- **Manual brakes.** `<phase root>/STOP` stops new submissions for the phase (chunks in flight finish). `<phase root>/stop_list` stops the listed units or reference models, one per line.
- **`--no-simulation`.** Any simulation request is an error. Used to rebuild the selection files from recorded data.
- **Load on the HPC.**
  - At most `SELECTION_TOTAL_MAX_CHUNKS` (15) chunks in flight on the default account, over both phases, counted from disk under a shared lock.
  - Interface phase: `INTERFACE.max_chunks` (6) open chunks, `chunk_size` 30, SLURM limit `time_limit` 2 h.
  - Mutation phase: `MUTATION.chunk_size` 180 (`chunk_size_by_family`: 90 for prostate_cancer and macrophage), SLURM limits per reference model (`time_limit_by_family`), free slots to the faster reference models first (`family_priority`), at most `max_open_per_unit` chunks per interface.
  - A chunk stopped by its SLURM limit is resubmitted and resumes. `extra_accounts` lists further HPC accounts, each with its own base directory and cap; it is empty.
- **Mutant draw guard.** Mutants are drawn in blocks of `draw_block` (60), each with at most `draw_attempts_factor` (100) × block attempts. The first short block marks the interface as exhausted (`exhausted.json`).
- **Data are never deleted.** The counts of every replicate are append-only, including those of removed and discarded candidates. They live in the unit's `sim/` directory and in the chunk archives on the HPC (`BASE/results/`). Every state records the rule parameters it ran with. Any other selection method can later be applied to the same signatures without new simulations. The size is about 200 bytes per simulation without sectors and about 1.4 KB with them.

### Outputs
- `output/interface/<reference model>/`: `models/`, `sim/` (`counts/`, `state/`, `chunks/`, `failed_logs/`), `checks.jsonl` (one line per check), `D.npy`, `kept.json`, `stopped.json`, `report.json` and `report.jsonl`. At the root: `parents.json`, `cross_branch_report.json`, `interface_assignment.jsonl`, `done.json`.
  - The interface data come from the level-1 campaign of 2026-11-10/12, moved here unchanged (only the chunks that hold the candidates used by the selection). `sim/chunks/chunks.json` holds their original chunk records, and `MIGRATION.json` next to it says where they come from.
- `output/mutation/<interface>/`: `draw.json`, `models/`, `sim/`, `checks.jsonl`, `D.npy`, `kept.json`, `stopped.json`, `report.json` and `report.jsonl`. At the root: `cross_branch_report.json` and `done.json`.
- At the root of each phase, once the driver has run with simulations: `STATUS.md` (a readable summary in Italian) and `campaign.json` (the settings of every start).
- `data/boolean_models/selected_pool/`: per reference model `V0 … V(K−1)` (`.bnd`, `.cfg`, `V<i>_mutations.json`) and `pool_index.json` (for each model: interface, mutant, draw index, replicates); at the root `mutation_counts.jsonl` and `interface_assignment.jsonl`.
- `interface_assignment.jsonl`: one line per parent interface with the source-model node of each role (`input_sub`, `Survival`, `Apoptosis`, `NonACD`), whether it was reused or drawn at random, the seeds, the number of admissible interfaces of the family and how the interface became a parent. Rule `interface_assignment` rebuilds it from the seeded draw and checks every rebuilt model byte for byte against the models of the interface phase.

### Tests
```bash
snakemake -j1 selection_reproducibility_test   # whole pipeline twice on a small config, fake simulator
snakemake -j1 selection_equivalence_test       # interface phase replayed on the recorded counts
snakemake -j1 selection_resimulation_test      # 42 real simulations, local container vs recorded counts
```
- **Reproducibility.** Runs interface → assignment → mutation → pool twice on a small configuration, with a fake simulator that depends on the model and the protocol, and a local stand-in for the HPC. Every output must be identical. Each seed key changed alone must change the outputs, and a changed `PROTOCOL_SEED` must be refused.
- **Equivalence.** Runs the interface phase with a simulator that reads back the recorded counts. It must ask only for recorded simulations (or for candidates discarded in the campaign), and give the same checks, picks, `r`, `cover`, baseline, distance block and `parents.json` as the level-1 record (`selection_equivalence_reference_dir`).
- **Re-simulation.** For each reference model, the first parent and the first kept mutant of that interface are simulated again on 3 protocols with replicate 1, in the local container. The container's sha256 is checked against the copy on the HPC (read only). Live and sector counts must be identical frame by frame.
- All three work under `output/tests/` and never touch `output/interface`, `output/mutation` or the pool.

### Legacy
The previous code (level-1 and level-2 campaigns, phase-1 replay, pilot and its report, old reproducibility test) is outside the repository, in `../../legacy/code/selection_replay/` relative to the repository root, and in the git history (last changed in commit `cc1270d`). The level-1 data not used by the selection, the pilots and older runs are in `../../legacy/data/clustering/`. The equivalence test reads its reference from there. The HPC result archive of a chunk keeps its old name, `clustering.tar`.

**Inputs**: `data/reference_models`, `data/boolean_models/online_protocols.json`
**Outputs**: `output/interface/`, `output/mutation/`, `data/boolean_models/selected_pool/`
**Config Hyperparameters**:
- `INTERFACE` `{N: 10, B: 100, M: 1000}`, `MUTATION` `{N: 35, B: 350, M: 1050}`, `SELECTION_STOP_F` 0.05 (strict): the batch rule of both phases
- `INTERFACE.families`, `MUTATION.units`: which reference models and interfaces to run
- `SELECTION_RANDOM_BASELINE_SEED` 48, `SELECTION_RANDOM_BASELINE_DRAWS` 100: the random baseline in the reports
- `CANON_MAX_VARS` 16: largest rule compared by truth table in the mutant filter
- `NUM_GENERICS_BY_FAMILY`: 12 (reference models with at most this many valid interfaces are taken in full)
- `SELECTION_HOAD_E` 0.20, `SELECTION_HOAD_Z` 1.96, `SELECTION_FIRST_CHECK` 4, `SELECTION_BLOCK` 2, `SELECTION_LOOKAHEAD` 2, `SELECTION_MAX_REPLICATES` 15: the replicate rule; `SELECTION_ZERO_FRACTION` 0.70: the zero-signature filter; `REPLICATE_SEED` 47 (replicate seeds differ between candidates, 31-bit)
- `SELECTION_TOTAL_MAX_CHUNKS` 15 and, per phase, `chunk_size`, `time_limit`, `max_chunks`, `max_open_per_unit`, `extra_accounts` (plus, for mutation, `chunk_size_by_family`, `time_limit_by_family`, `family_priority`, `draw_block`, `draw_attempts_factor`): HPC load
- `selection_remote_base`, `selection_pool_script_name`, `selection_remote_jobs_path`, `selection_remote_results_path`: HPC execution
- `interface_output_dir`, `mutation_output_dir`, `selected_pool_dir`, `selection_equivalence_reference_dir`: paths
- `MAX_CREATED_NODES`: 45 (max new nodes addable per mutant, via the `add_new_node` operator)
- `MIN_MUTATIONS` / `MAX_MUTATIONS`: 10 / 2,000 (range of the log-uniform number of mutations per mutant)
- `MUTATION_P`: probability of each mutation operator per step -- `[0.15, 0.26, 0.228, 0.25, 0.01, 0.002, 0.1, 0.00]`, respectively for `switch_nodes_logic`, `replace_logical_operator`, `replace_node_inside_logic`, `negate_subexpression`, `add_input_to_logic`, `add_new_node`, `randomize_node_logic`, `randomize_parameter`
- `online_protocols_file`: released JSON holding the exact 48 online-evaluation protocols and their initial cell configurations. It is a pipeline **input**: the selection reads it and never regenerates it; a missing file aborts the run. The set was drawn once from `PROTOCOL_SEED` (`random.seed(PROTOCOL_SEED)`, then one `Protocols.get_random()` per protocol, in order), and `workflow/scripts/generate_protocol_set.py` repeats that draw: `python workflow/scripts/generate_protocol_set.py --seed 41 --out <file>` (from `src/tasks`). The rule `protocol_set_check` (not in `all`) writes the regenerated set to `output/protocol_set/online_protocols.json`, compares it byte by byte with the released file and records both checksums in `output/protocol_set/check.json`; it fails on any difference, naming the protocol and the field. It never overwrites the released file. The submitted pipeline also ran each drawn protocol once in the simulator and redrew the ones that failed; that step replaced no protocol of the released set (the regeneration without it is byte-identical) and is not repeated, so the set does not depend on the simulator build.
  The file records `format_version`, `protocol_seed` and `n_protocols` alongside the protocols; a mismatch against the running configuration aborts the run naming the offending field, rather than silently reusing a stale set. Increment `PROTOCOL_FILE_FORMAT_VERSION` in `simulation_model_protocol.py` whenever the `Protocols` or `InitialPosition` dataclasses change shape.
- Workflow seeds (`config.yaml`), none of them with a default in the code: `PROTOCOL_SEED` 41 (evaluation protocols and their initial configurations), `INTERFACE_SEED` 42 (interface candidates), `MUTATION_SEED` 43 (mutant candidates), `SAMPLING_SEED` 44 (sampling subjects/contexts), `EXTRACTION_GRID_SEED` 46 (shared 2,000-context grid), `REPLICATE_SEED` 47 (selection replicates), `SELECTION_RANDOM_BASELINE_SEED` 48 (random baseline of the selection reports), `INITIAL_CONDITIONS_SEED` 49 (the 5 initial configurations shared by offline screening and the dataset), `STATIC_DISTANCE_SEED` 42 (static distances)
- `REPLICATES`: 3 stochastic replicates per (model, context) in the sampling stage, each with a distinct PhysiCell random seed

## 3. Sensitivity Analysis & Sampling (`rule sampling`)
**Description**: Conducts an off-line sensitivity evaluation by simulating the variant models across hundreds of biological contexts. Uses the PhysiBoSS multiscale framework to evaluate each model under distinct combinations of stimulation and spatial parameters.
**Inputs**: `data/boolean_models/selected_pool`
**Outputs**: `output/sampling`
**Config Hyperparameters**:
- `sampling_number_of_contexts`: 215
- the subjects are all the models of the pool (1,995); their number is not a configuration key
- `max_jobs_stop`: 480
- `max_jobs_resume`: 210
- `sampling_subject_start` / `sampling_subject_end`: `null` -- see below

#### Splitting the filtering run across two clusters

Filtering is the expensive stage (1,995 x 215 x 3 = 1,286,775 simulations), so it can
be divided between two HPC sites. **Do not divide the pool directory between them.** A
subject's index is its position in the sorted listing of the pool, so each half would
number its models from zero: job names and per-subject output files would collide when
the results are merged. Both sites keep the whole pool, enumerate all of it, and submit
only their own range of subjects. Numbering stays global, so nothing collides and the
merge is a plain union.

A model's initial cell configuration (one of the 5 shared configurations of
`initial_conditions.json`) is assigned per interface: the 35 mutants of an interface, in
`V` order, receive the labels 1 to 5 seven times each, shuffled with a stream seeded by
`(SAMPLING_SEED, interface)`. It depends only on the interface and the mutant, not on the
position in the enumeration, so it is the same on both sites.

1. **Each site** runs with its own range, and computes no scores:

   ```
   # site A
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> \
       --subject-start 0 --subject-end 998 ...
   # site B
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> \
       --subject-start 998 --subject-end 1995 ...
   ```

   Ranges are half-open, so `[0, 998)` and `[998, 1995)` are complementary.

2. **Before merging**, compare the assigned initial configurations. Two sites running
   different code or a different `--sampling-seed` produce different assignments for the
   same models, and once the results are merged the difference is invisible:

   ```
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> \
       --initial-positions-digest siteA.json          # on each site
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> \
       --compare-digests siteA.json siteB.json        # exits non-zero if they differ
   ```

3. **Merge** the two sampling result directories into one (a union: job names are unique),
   then check that nothing was lost between the ranges:

   ```
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> --check-merged
   ```

4. **Compute the scores once**, over the merged results. A partial run deliberately
   does not write them:

   ```
   python3 workflow/scripts/offline_sampling.py 215 <pool> <work> --scores-only
   ```

Trajectory extraction needs none of this: it is split by handing each site a trimmed
`model_selection.json` (`--selected-models`; each entry keeps its `model_ID`) and merging
the per-model directories, because nothing in it is positional. The manifest is then
generated once, on the merged dataset, with the full list.

#### 4. Model Filtering (`rule offline_metrics`, `rule filtering`)
**Description**: `offline_metrics` measures every offline simulation at its final frame, on the live cells. `filtering` computes four metrics per model, flags the models and selects those of the trajectory dataset. No model is removed: all 1,995 candidates are released with their metric values.

For each context the replicates are averaged; σ is the standard deviation across the 215 contexts.

| Metric | Value | Passes if |
|---|---|---|
| population | in each of the 9 sectors of the domain, σ of live cells / (initial cells / 9) | ≥ 0.15 in at least 8 sectors |
| position | standard distance of the centroid, over the contexts with at least 9 live cells (at least 30 needed) | ≥ 33.64 µm (2 cell diameters) |
| fragmentation | σ of the number of aggregates (at least 6 cells in contact) | ≥ 1 |
| shape | σ of the elongation 1 − b²/a² of the cells in aggregates, over the contexts with an aggregate (at least 30 needed) | ≥ 0.20 |

`recommended` marks the models that pass at least one metric (944). `passes_all_metrics` marks those that pass all four (63) and is information only.

`filtered_flattened` (rule) copies the released suite into `data/boolean_models/filtered`, one folder per family with `<variant_ID>.bnd` and `<variant_ID>.cfg` (`workflow/scripts/make_benchmark_suite_flat.py`): the layout read by the dataset extraction and by the single-simulation rules.

**Dataset models**: 60 recommended models, 15 per metric: 8 with the largest σ and 7 with the largest outlier strength, among the models that pass that metric. A model already selected is skipped. So is a model with |r| above 0.85, on that metric, with one already selected for it; models with fewer than 30 contexts in common are not compared.

**Inputs**: `output/sampling` (plus the selected pool)
**Outputs**:
- `output/offline_metrics`: `per_simulation.csv.gz` (one row per simulation) and `parameters.json`
- `output/filtering`: `final_pool.csv` (one row per model), `recommended_models.csv`, `all_metrics_models.csv`, `offline_filter_report.json`
- `output/filtering/sensitivity_analysis_output.ipynb`: the executed copy of `workflow/scripts/sensitivity_analysis.ipynb` written by the rule. The copy of the run that produced the released suite is kept in the repository as `docs/sensitivity_analysis_output.ipynb`
- `output/filtering/model_selection.json`: for each dataset model, `reference_model`, `variant_ID`, `model_ID`, `selection_metric`, `selection_criterion` (`standard_deviation` or `outlier_strength`) and `selection_score`; `model_selection_report.json` says how each list was filled
- `output/filtering_figures` (`rule screening_threshold_figure`, supplementary Figure S1): `supp_thresholds.pdf|png`, the distribution of each of the four metrics with its threshold (values above the 99th percentile left out of the range), and `supp_thresholds_table.csv` (panel, rule, unit, evaluable, pass, shown, above the 99th percentile, the percentile). Made only from `final_pool.csv` and `offline_filter_report.json`: thresholds and counts are read from the report, and the step stops if the pass counts recomputed from `final_pool.csv` differ. It does not rerun `filtering`. Command, from `src/tasks`: `python workflow/scripts/screening_threshold_figure.py --final-pool "../../output/filtering/final_pool.csv" --report "../../output/filtering/offline_filter_report.json" --out "../../output/filtering_figures"`
- `data/boolean_models/benchmark_suite`: the model files and their manifest

**Config Hyperparameters**: the `offline_filter` block (thresholds and measurement) and the `dataset_selection` block. Every key is required. No step uses random numbers.

## 5. Static Distance Validation (`rule static_distances`)
**Description**: Measures the structural diversity of the released models. Each model becomes its regulatory graph (Richard 2019), computed from the logical rules of its `.bnd` without rewriting them (`regulatory_graph.py`): node j has a positive arc to node i if, in some state, switching j from 0 to 1 raises the value of the update function of i, and a negative arc if it lowers it; a regulator that does both has both arcs. The graph has exactly the nodes of the model. It is stored as two 0/1 matrices P and N, rows = targets, columns = regulators, self-regulation on the diagonal. Three distances are computed on every pair of models, with default parameters:
- Ipsen-Mikhailov (formula of `netrd` 0.3.0 `IpsenMikhailov`, hwhm 0.08, function `ipsen_mikhailov`): undirected, unsigned graph, i and j connected if either regulates the other (P|N). Ignores direction and sign. Each spectral density is normalized by the number of nodes of its own graph; `netrd` 0.3.0 uses the count of the first graph for both, which leaves the second density unnormalized when the sizes differ. For graphs of equal size the value is that of `netrd`.
- Portrait Divergence (`netrd` 0.3.0, `PortraitDivergence`, as implemented there): directed, unsigned graph, arcs regulator → target. Uses direction, ignores sign.
- Network Gromov-Wasserstein (`POT` 0.9.7.post1, `ot.batch.solve_gromov_batch`, loss `sqeuclidean`, `symmetric=False`): each ordered pair of nodes carries the vector (P, N), so direction and sign are both used. Value as returned by POT (one node coupling, local solver).

No measure matches nodes by name. All three are deterministic. Library warnings are not silenced. The control set is the reference model of each family plus `STATIC_DISTANCE_CONTROL_COPIES` copies with node order permuted (seeded); its values are reported as they come out. Row blocks of the suite matrices are kept in `static_distance_partial_dir`, so an interrupted run resumes without recomputing them.

The rule `structural_distance_test` runs the test on small networks with known signed, directed arcs: activation, inhibition, dual regulator, self-regulation, regulator without effect, arcs in both triangles of the matrix (the rule fails on any mismatch), and the response of each distance to a reversed arc, a changed sign, an added opposite sign and renamed nodes. It also checks that Ipsen-Mikhailov equals `netrd` on graphs of equal size and does not depend on the argument order on graphs of different size.

**Inputs**: `data/boolean_models/benchmark_suite`, `data/reference_models`
**Outputs**: `output/static_distances`:
- `regulatory_graphs.csv`: one row per arc of every released model, columns `model`, `regulator`, `target`, `sign` (`+`/`-`); a dual regulator has two rows
- `models.csv`: row order of the matrices (`index`, `model`, `family`, `nodes`, `arcs`, `dual_regulations`)
- `distances_<IpsenMikhailov|PortraitDivergence|NetworkGW>.npy`: full symmetric matrices, zero diagonal; figures on any subset of models are made from these, by model id
- `within_between.csv`: per set (suite, control) and measure, mean within-family and between-family distance and their ratio
- `control/`: matrices, `models.csv` and `control_summary.csv` (largest reference-to-copy distance next to the mean and median within-family distance of the released models)
- `figures/`: heatmaps ordered by family and within- versus between-family distributions with the ratio of means, for suite and control
- `run_info.json`: library versions, seed, sizes, time

`output/static_distances_test`: `toy_results.csv` and `toy_results.md` (case, expected, obtained, library versions), for the supplementary materials.

**Config Hyperparameters**:
- `STATIC_DISTANCE_NUM_PROCESSES`: 28
- `STATIC_DISTANCE_MAX_PER_FAMILY`: -1 (all models; otherwise a seeded subsample per family, for tests)
- `STATIC_DISTANCE_CONTROL_COPIES`: 8
- `STATIC_DISTANCE_SEED`: 42 (control permutations and subsampling)
- `STATIC_DISTANCE_MEASURES`: IpsenMikhailov, PortraitDivergence, NetworkGW

**Subsets** (`rule structural_distance_subsets`): the same heatmaps and within/between-family distributions, with the ratio of means, for the 944 models recommended by offline screening (`final_pool.csv`) and the 60 models of the trajectory dataset (`model_selection.json`). The values are read from the saved matrices: no distance is recomputed, and the suite rows of the table equal `within_between.csv`. The step stops, naming the models, if a model of a subset is not in the matrices.
`output/static_distances_subsets`: `within_between_subsets.csv` (suite, recommended, dataset × three distances: pairs, means, ratio), `subset_models.csv` (subset, row in the full matrix, model, family), `figures/<subset>_heatmaps.png`, `figures/<subset>_within_between.png`, `run_info.json`. Config key: `static_distance_subsets_dir`. Run: `snakemake structural_distance_subsets` (part of `rule all`), or from `src/tasks`:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/structural_distance_subsets.py --static-dir "../../output/static_distances" --final-pool "../../output/filtering/final_pool.csv" --selection "../../output/filtering/model_selection.json" --out "../../output/static_distances_subsets"`

## 6. Multiscale Simulation Extraction (`rule data_extraction_hpc`)
**Description**: Generates the dataset on the HPC for the 60 selected models: the first `extraction_number_of_contexts` contexts × 5 initial conditions × 3 replicates, i.e. 1,800,000 time-resolved trajectories with all 2,000 contexts. The chain is `reuse_test` (14 offline runs re-simulated through the extraction path, which must be identical) → `convert_sampling_to_dataset` (offline runs of the selected models, under their assigned condition, copied into the dataset) → `data_extraction_hpc` (simulates only what is missing) → `data_extraction_generate_manifest` (fails on missing or extra simulations).
**Inputs**: `model_selection.json` (from `rule filtering`), `initial_conditions.json` (`rule initial_conditions`), `extraction_contexts.json` (`rule extraction_contexts`)
**Outputs**: `data/simulation_work` (working files, not released, config `extraction_work_dir`): per model one compact store per chunk attempt in `<model>/data/store/` (store file and index, simulations named `<condition>_<context>_<replicate>`); per-simulation compute times in `times/` (one row per simulation, reused offline runs included; the manifest checks it). The model files go to the released folder `data/simulation_dataset/<reference_model>/`; the per-simulation files and the manifest of the release are written by the steps of section 10.
**Config Hyperparameters**:
- `extraction_number_of_contexts`: 2000 (allowed: 500, 1000, 1500, 2000; raising it simulates only the new contexts; to stop earlier, lower it and restart the client)
- `local_pool_extraction_time_limit`, `local_pool_extraction_time_limit_slow`, `local_pool_extraction_slow_families`, `local_pool_extraction_signal_margin`: Slurm time limit of a chunk by family and walltime notice
- `extraction_grid_size`: 2000
- `extraction_max_concurrent`: 90
- `extraction_save_time`: 60
- `extraction_max_retries`: 1
- `extraction_stale_minutes`: 1500
- **Seeds.** The PhysiCell random seed of a simulation is its replicate number minus one (0, 1, 2), as in offline screening. It is the same for every model, context and initial condition, and it is recorded in the simulation manifest.
- **Stimulation minutes.** PhysiCell reads `treatment_period` and `treatment_duration` as whole minutes and drops the decimals. All periods of the 2,000 contexts are whole minutes. The duration loses its decimals in 1,275 contexts, by less than 1 minute (e.g. 172.8 becomes 172). `extraction_contexts.json` gives the values before this truncation.
- **Other models.** Any model of the suite can be simulated on the same contexts. Set `extraction_models` in `config.yaml` to a list of `model_ID` of `final_pool.csv`, e.g. `[0, 1817]`, and run `snakemake data_extraction_generate_manifest`. The model files are read from `selected_pool`. The model list, working files, completion files and exported dataset go to `extraction_models_dir` (default `data/simulation_other_models`), so the released dataset is not touched. Contexts, initial conditions, replicates and seeds are the same as for the 60 dataset models. With `extraction_models: null` (default) the workflow simulates the 60 models of `model_selection.json`.

#### Failed simulations, cell cap and completion files

These rules apply to offline filtering (`rule sampling`) and to the extraction (`rule data_extraction_hpc`).

- **Failures.** A simulation fails in a chunk when its final `.err` marker is written, after the retries inside the chunk. A failed simulation is resubmitted in one more chunk; if it fails there too, it is abandoned. A chunk stopped at the walltime, or a simulation that never ran, is not a failure. The client finishes every other chunk and model, writes `abandoned_simulations.csv` (model, simulation, chunk attempts, reason) and exits 1. Offline then computes no scores, and neither stage writes its completion file. The csv is in the offline work directory or in `times/`.
- **Retrying an abandoned simulation.** Failures are counted from the chunk records kept on the client, `chunk_logs/<chunk>/markers/<simulation>.err`. To retry, move the records that hold its `.err` marker out of `chunk_logs/` and run the rule again. Keep `chunk_logs/chunk_attempts.json`: it numbers the chunks (`_a<n>`), so a new chunk never reuses an old name.
- **Cell cap.** Offline and extraction stop a simulation above `OFFLINE_EXTRACTION_MAX_LIVE_CELLS` (20,000) live cells. A stopped simulation is kept. Its row in the store index (and `stop` and `n_frames` in the manifest) records `stop: cell_cap` and the number of frames written, which is fewer than 37; missing frames are not padded. In offline its scores are NaN, and `output/sampling/cell_cap_report.csv` counts, per model, completed and stopped simulations.
- **HPC directories of a chunk.** They are deleted once the HPC holds no cell file that is missing locally. With the chunk archive fetched, this needs no extra request; without it (job killed before its harvest), one request per chunk lists what is left. Otherwise they are kept and the client logs it.
- **Completion files.** The two rules declare only `output/sampling.done` and `data/simulation_work/extraction.done` as outputs; the result directories are parameters. Snakemake therefore never removes results, after a failed rule or with `--rerun-incomplete`. A completion file is written last, only when nothing is missing or abandoned.

## 7. Resource Characterization (`rule resource_characterization`)
**Description**: Descriptive statistics of the 1,995 released models, with no statistical test and no randomness.
- **Structure.** The regulatory graph of section 5 (`regulatory_graph.py`), with A = P | N: nodes, arcs (a regulator acting both ways on a target counts once), dual pairs, self-loops, and for every node the in-degree (number of regulators) and out-degree (number of targets).
- **Rules.** `n_mutations` is the number of mutation operations applied along the lineage, as recorded by the generation step (`mutation_counts.jsonl`); it includes `randomize_parameter`, which changes no rule. Each rule is also compared with the same node of the parent interface model. A rule counts as changed only if its Boolean function differs: a rule is active when its value is non-zero (MaBoSS semantics). Exact steps: no rule in both models = unchanged, in one only = changed; same text without whitespace = unchanged; different essential variables (the regulators with an arc in the regulatory graph) = changed; same essential variables = all their states are compared, equal = rewritten (written differently, same function), otherwise changed; more than 22 essential variables = error. Added and removed nodes are counted apart. Rules may contain arithmetic operators, so no Boolean rewriting is used.
- **Offline outputs.** Live cells at the final frame divided by the cells at frame 0, mean over the 3 replicates of each of the 215 offline-screening contexts (`output/offline_metrics/per_simulation.csv.gz`).
- **Groups.** Recommended by offline screening (passes at least one metric) versus no metric passed (`recommended` in `output/filtering/final_pool.csv`).

**Inputs**: `output/filtering/final_pool.csv`, `data/boolean_models/benchmark_suite` (and its manifest), `output/interface/<family>/models`, `data/boolean_models/selected_pool/mutation_counts.jsonl`, `output/offline_metrics/per_simulation.csv.gz`. The step stops, naming the model IDs, if a released model lacks any of them.
**Outputs**: `output/resource_characterization`:
- `models.csv`: one row per model (family, group, structure, degree summaries, rule counts, mutation count, offline output summaries)
- `node_degrees.csv.gz`: one row per node of every model (in-degree, out-degree)
- `offline_outputs.csv.gz`: one row per model and offline context (replicates, mean live/initial cells)
- `summary.csv`: n, mean, std, min, quartiles, max of every per-model quantity, for the suite, per family, per group and per family × group
- `figures/`: network size, node degrees, rule changes, offline outputs, recommended versus no metric (PDF and PNG)
- `run_info.json`: inputs, counts, rule-comparison note, time, library versions

**Config Hyperparameters**:
- `resource_characterization_dir`: `../../output/resource_characterization`
- `RESOURCE_CHARACTERIZATION_NUM_PROCESSES`: 4

Run: `snakemake resource_characterization` (part of `rule all`).

## 8. Interface Effect (`rule interface_effect`)
**Description**: What the interface assignment changes in each source model, with no randomness. Assigning an interface renames the four role nodes and sets the input rule to itself (`input_sub = input_sub`) so that the simulator can set its value from the substrate. The arcs that entered the input node are therefore removed. Nothing else in the network changes.
- **Structure (57 parent interfaces).** The regulatory graph of section 5 of the source reference model is compared with that of the interface model, arc by arc, after renaming the four source nodes as in `interface_assignment.jsonl`. Arcs carry their sign: a regulator acting both ways on a target gives two arcs. For each interface: arcs entering the input node before the assignment, regulators of the input node, arcs removed, arcs added (the self-regulation of the input), and arcs removed or added elsewhere.
- **Behaviour (per family).** Pairwise distances between the interface candidates of the same source network on the 48 phase-1 protocols, with the distance of the batch max-min selection used as it is (square root of the energy distance between replicate signatures). The candidates are the selection pool: complete candidates in draw order, the rows of `output/interface/<family>/D.npy`. A fixed set of pairs (first, last, kept interfaces) is recomputed from the signatures and must match `D.npy`. Families whose interfaces were all taken (macrophage) are computed from their phase-1 signatures with the same function. `tnf_cell_fate` has one interface and no distance. The kept interfaces are marked. No other reference scale is included.

**Inputs**: `output/interface/interface_assignment.jsonl`, `output/interface/<family>/models`, `D.npy`, `kept.json` and `sim/` (states and counts), `data/reference_models/<family>/<family>.bnd|.cfg`. The step stops, naming the interface, if a model or record is missing.
**Outputs**: `output/interface_effect`:
- `input_cut.csv`: one row per interface (role source nodes, reused or drawn, arc counts, removed and added arcs)
- `interface_distances.csv`: one row per family (candidates, pairs, min, quartiles and max of the distances, for all pairs and for the pairs of kept interfaces)
- `interface_pairs.csv.gz`: one row per pair of candidates (family, the two IDs, both kept, distance)
- `figure_interface_distances.pdf|png`: distances per family, kept pairs marked
- `run_info.json`: inputs with sha256, check of the recomputed distances, library versions

**Config Hyperparameters**:
- `interface_effect_dir`: `../../output/interface_effect`

Run: `snakemake interface_effect` (part of `rule all`). The same command, from `src/tasks`, without Snakemake:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/interface_effect.py --interface-dir "../../output/interface" --reference-dir "../../data/reference_models" --out "../../output/interface_effect"`

## 9. Variance Decomposition (`rule variance_decomposition`)
**Description**: How much of the variance of the dataset outputs comes from the model, the context, the initial configuration and the stochastic replicates. No randomness.
- **Design.** Balanced, fully crossed random-effects design: model × context × initial configuration, with the replicates as residual. Only models with all their simulations are used (60 models × 2,000 contexts × 5 initial configurations × 3 replicates when complete). Incomplete models are listed and left out.
- **Outputs measured** on the live cells of the final frame, with the functions of `offline_metrics.py`: live cells over initial cells, live cells in each of the 9 sectors, number of aggregates (same contact distance and minimum size as the screening). The centroid is decomposed only if it is defined in every simulation. Elongation is not decomposed: it is undefined without aggregates, so the design would not be balanced. Both are stated in `components.csv`.
- **Method.** Classical ANOVA method of moments (NIST/SEMATECH e-Handbook, section 7.4.4): sums of squares from the group means, observed mean squares set equal to their expected values. Each component is reported as a share of the sum of the components. A negative estimate is flagged and counted as 0 in the shares, as in the default of the R package VCA (`NegVC = FALSE`). The sums of squares must add up to the total sum of squares.
- **Data.** The per-model stores `data/simulation_work/<model>/data/store/*_extract_c*_a*.jsonl.gz` and `offline_reuse.jsonl.gz` (the simulations reused from the screening). Each record is checked against its index row (`live_last`, `s0`…`s8`).

**Inputs**: the dataset stores, `output/filtering/model_selection.json`, `data/simulation_dataset/initial_conditions.json`.
**Outputs**: `output/variance_decomposition`:
- `per_simulation.csv.gz`: one row per simulation (model, initial configuration, context, replicate, initial and live cells, live cells per sector, centroid, aggregates)
- `components.csv`: one row per output and term (degrees of freedom, sum of squares, mean square, variance component, negative flag, share %, note)
- `run_info.json`: models included and excluded, input files with sha256, parameters, library versions

**Config Hyperparameters**:
- `variance_decomposition_dir`: `../../output/variance_decomposition`
- `VARIANCE_DECOMPOSITION_NUM_PROCESSES`: 16

Run: `snakemake variance_decomposition` (part of `rule all`). The same command, from `src/tasks`, without Snakemake:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/variance_decomposition.py --work-dir "../../data/simulation_work" --model-selection "../../output/filtering/model_selection.json" --initial-conditions "../../data/simulation_dataset/initial_conditions.json" --n-contexts 2000 --replicates 3 --contact-um 16.82 --min-cells 6 --workers 16 --out "../../output/variance_decomposition"`

## 10. Release (`rule release_suite_files`, `rule export_dataset_files`, `rule data_extraction_generate_manifest`)
**Description**: Writes the two released folders, unzipped, with the directory organization declared in the paper (Data Records). Zip archives and the upload to a data repository are not part of the pipeline: the folders below are the release, and can be packed and deposited with any tool.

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

- **Model files.** Every `model.cfg` contains `seed_pseudorandom=37;`, written by the interface step (`make_generic` in `boolean_model_mutation.py`). PhysiBoSS ignores it: the MaBoSS engine of each cell receives its seed from the PhysiCell random generator, so the simulations of the suite and of the dataset do not depend on it. It is kept because the released files are those that were simulated. Users who run the models with MaBoSS alone start from seed 37 and can change that line.
- **Suite files** (`rule release_suite_files`). Copies `final_pool.csv` and `model_selection.json` (`output/filtering`) and `per_simulation.csv.gz` (`output/offline_metrics`, the measurements of every offline-screening simulation) into the suite folder. Each copy is checked against the sha256 of its source; the sources stay in `output/`. Record: `output/release/benchmark_suite_files.json`.
- **Per-simulation export** (`rule export_dataset_files`). Writes, from the stores, two files per simulation: the cell data (positions at 0.01 µm, as stored) and the input-parameter file (the stored text). Run records are not released: `stop` and `n_frames` are in the manifest. Only models with all their simulations are exported; incomplete models are skipped and listed. Files already present with the same content are skipped, so the export can be stopped and restarted. Summary: `output/release/dataset_export.json`.
- **Manifest** (`rule data_extraction_generate_manifest`). One entry per simulation with the fourteen fields of the paper. `stop` and `n_frames` are read from the store index, and `n_frames` is checked against the exported cell file.
- **Working files.** The stores, `converted.json`, `times/` and `extraction.done` are not part of the release. They are kept in `data/simulation_work` (config `extraction_work_dir`), with the same layout per model (`<model>/data/store/`, `<model>/converted.json`), and every reader takes them from there. A dataset produced before this layout is converted once with `workflow/scripts/move_working_files.py` (renames on the same file system, index rows counted before and after):
  ```
  python workflow/scripts/move_working_files.py --dataset-root "../../data/simulation_dataset" \
      --work-dir "../../data/simulation_work" --model-selection "../../output/filtering/model_selection.json"
  ```

**Config Hyperparameters**:
- `release_dir`: `../../output/release` (records of the release steps, not released)
- `EXPORT_NUM_PROCESSES`: 16

Run: `snakemake release_suite_files data_extraction_generate_manifest` (part of `rule all`; the manifest rule runs the export first, after `data_extraction_hpc`). The same commands, from `src/tasks`, without Snakemake:
```
python workflow/scripts/release_suite_files.py --suite-dir "../../data/boolean_models/benchmark_suite" \
    --final-pool "../../output/filtering/final_pool.csv" --per-simulation "../../output/offline_metrics/per_simulation.csv.gz" \
    --model-selection "../../output/filtering/model_selection.json" --record "../../output/release/benchmark_suite_files.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python workflow/scripts/export_dataset_files.py \
    --dataset-root "../../data/simulation_dataset" --work-dir "../../data/simulation_work" \
    --model-selection "../../output/filtering/model_selection.json" --initial-conditions "../../data/simulation_dataset/initial_conditions.json" --n-contexts 2000 \
    --replicates 3 --workers 16 --done-file "../../output/release/dataset_export.json"
python workflow/scripts/data_extraction_generate_manifest.py --mnt-root "../../data/simulation_dataset" \
    --work-dir "../../data/simulation_work" --output "../../data/simulation_dataset/multiscale_simulations_manifest.json" \
    --times-dir "../../data/simulation_work/times" --selected-models "../../output/filtering/model_selection.json" \
    --number-of-contexts 2000 --replicates 3 --workers 16
```

## 11. Behavioral Levels (`rule behavioral_levels`)
**Description**: Behavioral statistics of the four offline-screening metrics (population, position, fragmentation, shape), with the definitions and parameters of the dataset selection (`offline_metrics.summarize`, `dataset_selection.scores` and `abs_correlation`): the variability (median over the models of the standard deviation across contexts, standard distance for position), the outlier strength (median over the models of the sum of modified-z excesses over `outlier_z`) and the correlation (mean absolute Pearson correlation between the per-context profiles of the model pairs). A model whose position or shape is not evaluable has no value for that metric, and pairs with fewer than `min_common_contexts` common contexts or a constant profile are left out; every value is written with the number of models or pairs it uses.
- `suite_levels.csv`: from the screening data, each model on its screening configuration, 215 contexts: all 1,995 models, the 944 recommended and the 1,051 not recommended.
- `dataset_levels.csv`: the 60 dataset models, from the dataset, on the 215 screening contexts (dataset contexts 1–215) and on the 1,785 held-out contexts (216–2,000). Every statistic is computed separately for each initial configuration (all models on that configuration) and reported as minimum–maximum over the five, plus the value with each model on its own screening configuration. All values per configuration: `dataset_levels_per_configuration.csv`; per model: `per_model.csv`.
- Outlier strength is a sum over contexts: its absolute values on the 215 and on the 1,785 contexts are not comparable. `rank_comparison.csv` gives the Spearman rank correlation, over the 60 models, between the per-model values on the two context sets (variability and outlier strength, per metric), minimum–maximum over the configurations and value on the screening configuration: it says whether the order of the models holds on the held-out contexts.
- Checks: the recommended flags equal `recommended_models.csv`; the selection scores of the 60 models are reproduced; with the screening configuration on the screening contexts, the per-model values equal those of the screening data.
- The dataset is measured again at the final frame with the measure functions of `offline_metrics` (the variance decomposition does not keep the elongation): one part per store file in `parts/<parameter hash>/`, so an interrupted run resumes. Merged table: `dataset_per_simulation.csv.gz`. `tables.tex` has the three tables as LaTeX rows; `run_info.json` the inputs with sha256, parameters and library versions. No random operation.

**Inputs**: `output/offline_metrics/per_simulation.csv.gz`, `output/filtering/` (`final_pool.csv`, `recommended_models.csv`, `model_selection.json`), the dataset stores, `initial_conditions.json`, `extraction_contexts.json`
**Outputs**: `output/behavioral_levels/`
**Config Hyperparameters**: the `offline_filter` and `dataset_selection` blocks (shared with the screening and the selection); `behavioral_levels_dir`; `BEHAVIORAL_LEVELS_NUM_PROCESSES`: 16

Run: `snakemake behavioral_levels` (after `data_extraction_hpc`). The same command, from `src/tasks`, is printed by `snakemake -n -p behavioral_levels`.
