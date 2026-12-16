"""
seed_variation_check.py
-----------------------
Check with the REAL simulator (change three-replicates-kcenter-clustering, spec
replicate-count, "Replicate seeds are fixed in advance and recorded"): different seeds
in the range [0, 2^31 - 1] must give different simulations, and a seed >= 2^31 must
be refused before any simulation starts.

Why it is needed: the 2026-11-07 run used seeds up to 2^32 - 1. PhysiCell reads them
as int with pugixml as_int(), which saturates at 2^31 - 1, and about half of the replicates
were the same simulation. The reproducibility test uses a fake simulator that does
not read the XML, so it could not notice this.

It uses the same path as the clustering worker (prepare_isolated_job ->
run_isolated_simulation -> classification -> postprocess.py -> counts), with a
reduced max_time. Run it from src/tasks:

  python workflow/scripts/seed_variation_check.py --container ../../remote_container.sif \
      --model-dir ../../output/interface/cell_cycle/models --model cell_cycle__I031 --protocol 9 \
      --protocol-seed 41 --replicate-seed 47
"""

import argparse
import dataclasses
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import local_pool_backend as lpb
import physiboss
import replicate_rule as rr
from simulation_model_protocol import ModelParameters, SimulationParameters, load_protocol_set


def run_one(job_dir, model, protocol, sim_params, pool_path, seed, container, runtime, tools, frames):
    physiboss.LocalPhysiboss.prepare_isolated_job(job_dir, model, protocol, sim_params, pool_path, random_seed=seed)
    ok = lpb.run_isolated_simulation(job_dir, container, runtime)
    outcome, reason = rr.classify_simulation(job_dir, 0 if ok else 1, frames)
    if outcome != "ok":
        raise RuntimeError(f"seed {seed}: {outcome} ({reason}), see {job_dir}")
    # postprocess.py (hpc_setup_helper/tools) is mounted explicitly: locally the home is not
    # visible inside the container
    cmd = [runtime, "exec", "--cleanenv", "--env", "PYTHONNOUSERSITE=1", "--bind", f"{job_dir}:/mounted", "--bind", f"{tools}:/tools",
           container, "python3", "/tools/postprocess.py", "--job-dir", "/mounted", "--suffix", "SIM"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return rr.alive_counts_from_post_json(os.path.join(job_dir, "post_json"), frames)


def main():
    ap = argparse.ArgumentParser(description="Different seeds -> different simulations (real simulator)")
    ap.add_argument("--container", required=True)
    ap.add_argument("--model-dir", required=True, help="folder with <model>.bnd/.cfg")
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default=None)
    ap.add_argument("--protocol", type=int, default=0)
    ap.add_argument("--protocols-file", default="../../data/boolean_models/online_protocols.json")
    ap.add_argument("--protocol-seed", type=int, required=True, help="PROTOCOL_SEED del config")
    ap.add_argument("--replicate-seed", type=int, required=True, help="REPLICATE_SEED del config")
    ap.add_argument("--max-time", type=int, default=360)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: 1, 2 and the 3 model seeds from --replicate-seed (two were > INT_MAX before the mask)")
    ap.add_argument("--postprocess-dir", default="../../hpc_setup_helper/tools",
                    help="folder that contains postprocess.py")
    ap.add_argument("--out", default=None, help="JSON file with the results")
    args = ap.parse_args()

    family = args.family or args.model.split("__")[0]
    seeds = args.seeds or [1, 2] + rr.candidate_seeds(args.replicate_seed, args.model, 3)
    tools = os.path.abspath(args.postprocess_dir)
    if not os.path.isfile(os.path.join(tools, "postprocess.py")):
        raise SystemExit(f"postprocess.py not found in {tools}")
    runtime = lpb.detect_container_runtime()
    protocol = load_protocol_set(args.protocols_file, args.protocol_seed, rr.N_PROTOCOLS)[args.protocol]
    sim_params = dataclasses.replace(SimulationParameters.get_test_defaults(), max_time=args.max_time,
                                     num_threads=1)
    frames = args.max_time // sim_params.save_interval + 1
    model = ModelParameters(family, args.model)
    tmp = tempfile.mkdtemp(prefix="seedcheck_")
    pool = os.path.join(tmp, "pool")
    os.makedirs(pool)
    os.symlink(os.path.abspath(args.model_dir), os.path.join(pool, family))

    # 1. an out-of-range seed is refused before any simulation
    refused = False
    try:
        physiboss.LocalPhysiboss.prepare_isolated_job(os.path.join(tmp, "out_of_range"), model, protocol,
                                                      sim_params, pool, random_seed=2 ** 31)
    except ValueError as e:
        refused = True
        print(f"seed 2^31 refused: {e}")
    if not refused:
        raise SystemExit("FAIL: seed 2^31 not refused")

    # 2. different seeds -> different series
    series = {}
    for s in seeds:
        series[s] = run_one(os.path.join(tmp, f"seed_{s}"), model, protocol, sim_params, pool, s,
                            args.container, runtime, tools, frames)
        print(f"seed {s}: {series[s]}", flush=True)
    same = [(a, b) for a, b in itertools.combinations(seeds, 2) if series[a] == series[b]]
    result = {"model": args.model, "protocol": args.protocol, "max_time": args.max_time,
              "seeds": seeds, "series": {str(k): v for k, v in series.items()},
              "identical_pairs": same, "out_of_range_refused": refused, "pass": refused and not same}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS" if result["pass"] else f"FAIL: identical series for seed pairs {same}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
