#!/usr/bin/env python3
"""
reproducibility_test.py
-----------------------
Reproducibility verification script for Boolean model generation rules:
1. Rule base_pool (make_model_generic.py)
2. Rule pool (create_boolean_variants.py)

This test:
- Initializes the protocol pool contexts of both scripts using the configured PROTOCOL_SEED.
- Uses a fixed array of True/False to decide whether each generated protocol is accepted or not
  (mocking the simulator without running any C++ binaries).
- Runs the pipeline twice on shorter target counts in isolated temporary directories.
- Verifies that the outputs of both runs (.bnd, .cfg, _states.csv, mutation_counts.jsonl, .checkpoint.pkl)
  are 100% identical.
- Cleans up all temporary directories after execution (no persistent storage or modification of original data).
"""

import os
import sys
import shutil
import tempfile
import argparse
import random
import pickle
import json
import numpy as np

# Ensure local workflow/scripts directory is in sys.path
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Mock pctk if not present in the environment
if 'pctk' not in sys.modules:
    try:
        import pctk
    except ImportError:
        import types
        pctk_mock = types.ModuleType('pctk')
        multicellds_mock = types.ModuleType('pctk.multicellds')
        pctk_mock.multicellds = multicellds_mock
        sys.modules['pctk'] = pctk_mock
        sys.modules['pctk.multicellds'] = multicellds_mock

import make_model_generic
import create_boolean_variants
import physiboss
from utils import set_log_Path
from boolean_model_mutation import BooleanModel, save_to_file


# Fixed array of True/False to decide protocol acceptance during test_and_fix_test_protocols.
# This exercises both acceptance and failure/resampling (Protocols.get_random()) in a deterministic sequence.
FIXED_PROTOCOL_ACCEPTANCE = [
    True, True, False, True, True, True, False, True,
    True, True, True, False, True, True, True, True,
    False, True, True, True, True, False, True, True,
    True, True, True, True, False, True, True, True,
    True, True, False, True, True, True, True, False,
    True, True, True, True, True, False, True, True,
]


class MockSimulator:
    """
    Mocks physical simulator interactions:
    - Protocol acceptance is decided by the fixed True/False array.
    - Model simulation outputs are deterministically synthesized without consuming
      the main random / np.random RNGs.
    """
    def __init__(self, acceptance_array=FIXED_PROTOCOL_ACCEPTANCE):
        self.acceptance_array = list(acceptance_array)
        self.acceptance_idx = 0
        self.sim_counter = 0

    def reset(self):
        self.acceptance_idx = 0
        self.sim_counter = 0

    def mock_run_local(self, model, protocol, sim_params, pool_path, random_seed=0):
        """
        Mock for LocalPhysiboss.run_local called during test_and_fix_test_protocols.
        Decides acceptance based on FIXED_PROTOCOL_ACCEPTANCE.
        """
        accepted = self.acceptance_array[self.acceptance_idx % len(self.acceptance_array)]
        self.acceptance_idx += 1
        if not accepted:
            raise RuntimeError(f"MockSimulator: Protocol rejected by fixed acceptance schedule (idx={self.acceptance_idx - 1})")
        return "/mock/output/dir"

    def mock_run_protocols_pool(self, model, protocols, sim_params, pool_path, process_fn, workers=None, project_bin=None, max_retries=0):
        """
        Mock for physiboss.run_protocols_pool.
        Invokes process_fn for each protocol with dummy output directory.
        """
        self.sim_counter += 1
        c = self.sim_counter
        for i, p in enumerate(protocols):
            dummy_dir = f"/mock/sim_{c}/protocol_{i}"
            process_fn(i, dummy_dir)

    def mock_alive_cells(self, output_folder):
        """
        Mock for pctk.multicellds alive_cells reader.
        Returns a deterministic, non-zero time series for candidate c and protocol i.
        Orthogonal harmonic signals ensure correlation distance > 0.2 between candidates.
        """
        c = self.sim_counter
        p_idx = 0
        if "protocol_" in str(output_folder):
            try:
                p_idx = int(str(output_folder).split("protocol_")[-1].split("/")[0])
            except Exception:
                p_idx = 0

        t = np.arange(20)
        alive = 100.0 + 40.0 * np.sin(0.3 * t * (c + 1) + 0.1 * p_idx) + 10.0 * np.cos(0.2 * t + c)
        return list(alive)


def apply_mock_simulator(mock_sim: MockSimulator):
    """Patch simulation functions in make_model_generic, create_boolean_variants, and physiboss."""
    make_model_generic.LocalPhysiboss.run_local = mock_sim.mock_run_local
    make_model_generic.run_protocols_pool = mock_sim.mock_run_protocols_pool
    make_model_generic.alive_cells = mock_sim.mock_alive_cells

    create_boolean_variants.LocalPhysiboss.run_local = mock_sim.mock_run_local
    create_boolean_variants.run_protocols_pool = mock_sim.mock_run_protocols_pool
    create_boolean_variants.alive_cells = mock_sim.mock_alive_cells

    physiboss.LocalPhysiboss.run_local = mock_sim.mock_run_local
    physiboss.run_protocols_pool = mock_sim.mock_run_protocols_pool


def prepare_source_models(source_dir, dest_dir):
    """
    Copies reference models if available, or creates a valid synthetic reference model
    under dest_dir/cell_cycle/cell_cycle.bnd and .cfg.
    """
    os.makedirs(dest_dir, exist_ok=True)
    has_cell_cycle = False

    if source_dir and os.path.isdir(source_dir):
        for sub in sorted(os.listdir(source_dir)):
            sub_path = os.path.join(source_dir, sub)
            if os.path.isdir(sub_path) and not sub.startswith("."):
                cfg = os.path.join(sub_path, f"{sub}.cfg")
                bnd = os.path.join(sub_path, f"{sub}.bnd")
                if os.path.isfile(cfg) and os.path.isfile(bnd):
                    out_sub = os.path.join(dest_dir, sub)
                    os.makedirs(out_sub, exist_ok=True)
                    shutil.copyfile(cfg, os.path.join(out_sub, f"{sub}.cfg"))
                    shutil.copyfile(bnd, os.path.join(out_sub, f"{sub}.bnd"))
                    if sub == "cell_cycle":
                        has_cell_cycle = True

    if not has_cell_cycle:
        # Create minimal valid synthetic reference model under cell_cycle
        family = "cell_cycle"
        model_dir = os.path.join(dest_dir, family)
        os.makedirs(model_dir, exist_ok=True)
        bnd_content = """node input_sub
{
\tlogic = input_sub;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node CyclinD
{
\tlogic = input_sub;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node CyclinE
{
\tlogic = CyclinD & !Rb;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node CyclinA
{
\tlogic = CyclinE & E2F;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node Rb
{
\tlogic = !CyclinD & !CyclinE;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node E2F
{
\tlogic = !Rb & (CyclinE | CyclinA);
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node Survival
{
\tlogic = CyclinA & E2F;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node Apoptosis
{
\tlogic = !Survival & Rb;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}

node NonACD
{
\tlogic = !Survival & !Apoptosis;
\trate_up = @logic ? 1.0 : 0.0;
\trate_down = @logic ? 0.0 : 1.0;
}
"""
        cfg_content = """//Nodes states:
input_sub.istate = 1;
CyclinD.istate = 0;
CyclinE.istate = 0;
CyclinA.istate = 0;
Rb.istate = 1;
E2F.istate = 0;
Survival.istate = 0;
Apoptosis.istate = 0;
NonACD.istate = 0;

//Parameters:
$time_tick = 0.01;
$max_time = 1;
$sample_count = 1;
"""
        with open(os.path.join(model_dir, f"{family}.bnd"), "w") as f:
            f.write(bnd_content)
        with open(os.path.join(model_dir, f"{family}.cfg"), "w") as f:
            f.write(cfg_content)


def execute_pipeline_run(source_models_dir, output_root, args, mock_sim):
    """
    Executes one full run of the two pipeline stages:
    1. Base Pool generation (make_model_generic)
    2. Mutated Pool generation (create_boolean_variants)
    """
    base_pool_dir = os.path.join(output_root, "base_pool")
    mutated_dir = os.path.join(output_root, "mutated")
    os.makedirs(base_pool_dir, exist_ok=True)
    os.makedirs(mutated_dir, exist_ok=True)

    # Reset initial seeds for protocol pool context initialization
    random.seed(args.protocol_seed)
    np.random.seed(args.protocol_seed)

    # -----------------------------------------------------
    # Stage 1: Base Pool generation (make_model_generic.py)
    # -----------------------------------------------------
    print(f"\n--- [Stage 1: Base Pool] output={base_pool_dir} ---")
    set_log_Path(os.path.join(base_pool_dir, "make_model_generic.log"))

    # Initialize testing pool of protocols
    print(f"Building pool of {make_model_generic.NUM_TESTING_PROTOCOLS} protocols (seed={args.protocol_seed})")
    protocols_base, _ = make_model_generic.build_pool_of_protocols(args.protocol_seed)
    make_model_generic.POOL_OF_PROTOCOLS = protocols_base

    print("Testing protocols with mock simulator (fixed acceptance array)")
    make_model_generic.test_and_fix_test_protocols(source_models_dir)

    # Seed interface assignment
    random.seed(args.interface_seed)
    np.random.seed(args.interface_seed)

    # Generate generic models for each family
    for model_file in sorted(os.listdir(source_models_dir)):
        model_sub = os.path.join(source_models_dir, model_file)
        if not os.path.isdir(model_sub) or model_file.startswith("."):
            continue
        cfg_file = os.path.join(model_sub, f"{model_file}.cfg")
        bnd_file = os.path.join(model_sub, f"{model_file}.bnd")
        if not (os.path.isfile(cfg_file) and os.path.isfile(bnd_file)):
            continue
        out_model_dir = os.path.join(base_pool_dir, model_file)
        os.makedirs(out_model_dir, exist_ok=True)
        print(f"Creating generic models for family: {model_file} (target={args.num_generics})")
        make_model_generic.create_generics(
            cfg_file,
            bnd_file,
            out_model_dir,
            args.num_generics
        )

    # -----------------------------------------------------
    # Stage 2: Mutated Pool generation (create_boolean_variants.py)
    # -----------------------------------------------------
    print(f"\n--- [Stage 2: Mutated Pool] output={mutated_dir} ---")
    # Initialize testing pool of protocols
    print(f"Building pool of {create_boolean_variants.NUM_TESTING_PROTOCOLS} protocols (seed={args.protocol_seed})")
    protocols_mut, _ = create_boolean_variants.build_pool_of_protocols(args.protocol_seed)
    create_boolean_variants.POOL_OF_PROTOCOLS = protocols_mut

    print("Testing protocols with mock simulator in mutated pool stage")
    create_boolean_variants.test_and_fix_test_proticols(base_pool_dir)

    create_boolean_variants.MUTATION_P = args.mutation_probs

    print("Initializing mutated pool from base models...")
    pool = create_boolean_variants.init_new(mutated_dir, base_pool_dir, args.max_created_nodes)
    set_log_Path(os.path.join(mutated_dir, "logs.txt"))

    total_base_models = sum(len(models) for models in pool.values())
    target_mutated = args.target_mutated
    total_target = total_base_models + target_mutated
    print(f"Base models: {total_base_models}, Mutated target: {target_mutated}, Total target: {total_target}")

    # Seed mutation operator selection
    random.seed(args.mutation_seed)
    np.random.seed(args.mutation_seed)

    create_boolean_variants.run(
        mutated_dir,
        target=target_mutated,
        boolean_models_pool=pool,
        min_dist=args.min_dist,
        max_tested=args.max_tested,
        min_mutations=args.min_mutations,
        max_mutations=args.max_mutations
    )


def compare_runs(run1_dir, run2_dir):
    """
    Deep comparison between Run 1 and Run 2:
    - Directory structure and file list
    - File contents (.bnd, .cfg, .csv, .jsonl, .pkl)
    """
    def collect_rel_files(root_dir):
        files = []
        for root, _, filenames in os.walk(root_dir):
            for f in sorted(filenames):
                if f.endswith(".log") or f.endswith(".txt"):
                    # Exclude log text files from exact byte comparison since they contain paths/timestamps
                    continue
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, root_dir)
                files.append(rel_path)
        return sorted(files)

    files1 = collect_rel_files(run1_dir)
    files2 = collect_rel_files(run2_dir)

    print(f"\nComparing output file lists (Run 1: {len(files1)} files, Run 2: {len(files2)} files)...")
    if files1 != files2:
        diff_1_not_2 = set(files1) - set(files2)
        diff_2_not_1 = set(files2) - set(files1)
        raise AssertionError(
            f"File lists differ between Run 1 and Run 2!\n"
            f"Files only in Run 1: {diff_1_not_2}\n"
            f"Files only in Run 2: {diff_2_not_1}"
        )

    print(f"Comparing contents of {len(files1)} files...")
    for rel_f in files1:
        f1 = os.path.join(run1_dir, rel_f)
        f2 = os.path.join(run2_dir, rel_f)

        if rel_f.endswith(".cfg") or rel_f.endswith(".bnd"):
            c1 = open(f1, "r").read()
            c2 = open(f2, "r").read()
            if c1 != c2:
                raise AssertionError(f"Content mismatch in Boolean model file '{rel_f}' between Run 1 and Run 2!")

        elif rel_f.endswith("_states.csv"):
            arr1 = np.loadtxt(f1, delimiter="\t")
            arr2 = np.loadtxt(f2, delimiter="\t")
            if not np.allclose(arr1, arr2, atol=1e-9):
                raise AssertionError(f"Simulation states mismatch in '{rel_f}' between Run 1 and Run 2!")

        elif rel_f.endswith("mutation_counts.jsonl"):
            lines1 = [json.loads(line) for line in open(f1) if line.strip()]
            lines2 = [json.loads(line) for line in open(f2) if line.strip()]
            if lines1 != lines2:
                raise AssertionError(f"Mutation log records mismatch in '{rel_f}' between Run 1 and Run 2!")

        elif rel_f.endswith(".checkpoint.pkl"):
            with open(f1, "rb") as p1, open(f2, "rb") as p2:
                ckpt1 = pickle.load(p1)
                ckpt2 = pickle.load(p2)
            assert ckpt1["n_iter"] == ckpt2["n_iter"], f"Checkpoint n_iter differs: {ckpt1['n_iter']} vs {ckpt2['n_iter']}"
            assert ckpt1["num_tested"] == ckpt2["num_tested"], f"Checkpoint num_tested differs: {ckpt1['num_tested']} vs {ckpt2['num_tested']}"
            assert ckpt1["target"] == ckpt2["target"], f"Checkpoint target differs: {ckpt1['target']} vs {ckpt2['target']}"
            assert ckpt1["completed"] == ckpt2["completed"], f"Checkpoint completed differs: {ckpt1['completed']} vs {ckpt2['completed']}"
            assert ckpt1["random_state"] == ckpt2["random_state"], f"Checkpoint random_state differs!"
            np1 = ckpt1["np_random_state"]
            np2 = ckpt2["np_random_state"]
            assert np1[0] == np2[0] and np.array_equal(np1[1], np2[1]) and np1[2:] == np2[2:], "Checkpoint np_random_state differs!"

        else:
            b1 = open(f1, "rb").read()
            b2 = open(f2, "rb").read()
            if b1 != b2:
                raise AssertionError(f"Binary file mismatch in '{rel_f}' between Run 1 and Run 2!")

        print(f"  [OK] {rel_f}")

    print("\nAll generated model files, state vectors, mutation logs, and checkpoints match 100% across runs.")


def main():
    parser = argparse.ArgumentParser(description="Run reproducibility test for Boolean model generation rules.")
    parser.add_argument("--source-models", type=str, default="", help="Path to reference models directory")
    parser.add_argument("--protocol-seed", type=int, default=41, help="Seed for the online-evaluation protocol set")
    parser.add_argument("--interface-seed", type=int, default=42, help="Interface assignment seed")
    parser.add_argument("--mutation-seed", type=int, default=43, help="Mutation operator selection seed")
    parser.add_argument("--mutation-probs", type=float, nargs=8,
                        default=[0.15, 0.26, 0.228, 0.25, 0.01, 0.002, 0.1, 0.00],
                        help="Mutation probabilities")
    parser.add_argument("--min-dist", type=float, default=0.15, help="Minimum correlation distance")
    parser.add_argument("--max-created-nodes", type=int, default=45, help="Max created nodes")
    parser.add_argument("--min-mutations", type=int, default=10, help="Min mutations per iter")
    parser.add_argument("--max-mutations", type=int, default=2000, help="Max mutations per iter")
    parser.add_argument("--num-generics", type=int, default=2, help="Number of generics per family for test run")
    parser.add_argument("--target-mutated", type=int, default=3, help="Number of mutated models for test run")
    parser.add_argument("--max-tested", type=int, default=20, help="Max tested candidates for test run")
    args = parser.parse_args()

    # Normalize mutation probabilities
    prob_sum = sum(args.mutation_probs)
    if not (0.99 <= prob_sum <= 1.01):
        args.mutation_probs = [p / prob_sum for p in args.mutation_probs]

    print("=" * 70)
    print("REPRODUCIBILITY TEST: Rules base_pool and pool")
    print(f"  Protocol Seed:       {args.protocol_seed}")
    print(f"  Interface Seed:      {args.interface_seed}")
    print(f"  Mutation Seed:       {args.mutation_seed}")
    print(f"  Generics per family: {args.num_generics}")
    print(f"  Mutated target:      {args.target_mutated}")
    print(f"  Max tested:          {args.max_tested}")
    print("=" * 70)

    mock_sim = MockSimulator()
    apply_mock_simulator(mock_sim)

    # Use a temporary directory for all operations so nothing is stored persistently
    with tempfile.TemporaryDirectory(prefix="reproducibility_test_") as temp_dir:
        src_temp_dir = os.path.join(temp_dir, "reference_models")
        prepare_source_models(args.source_models, src_temp_dir)

        run1_dir = os.path.join(temp_dir, "run1")
        run2_dir = os.path.join(temp_dir, "run2")

        # ------------------- RUN 1 -------------------
        print("\n================== EXECUTING RUN 1 ==================")
        mock_sim.reset()
        execute_pipeline_run(src_temp_dir, run1_dir, args, mock_sim)

        # ------------------- RUN 2 -------------------
        print("\n================== EXECUTING RUN 2 ==================")
        mock_sim.reset()
        execute_pipeline_run(src_temp_dir, run2_dir, args, mock_sim)

        # ------------------- COMPARISON -------------------
        print("\n================== VERIFYING REPRODUCIBILITY ==================")
        compare_runs(run1_dir, run2_dir)

    print("\n" + "=" * 70)
    print("SUCCESS: Pipeline execution is 100% reproducible between independent runs.")
    print("Temporary test workspaces cleaned up successfully. No persistent data modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
