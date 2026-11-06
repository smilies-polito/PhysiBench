from boolean_model_mutation import *
from distances import CorrelationDistances
from utils import print_and_log, set_log_Path, signature_window
import numpy as np
import math
import os
import json
import random
import sys
import pickle
import shutil
import argparse
from pctk import multicellds
from physiboss import LocalPhysiboss, run_protocols_pool
from simulation_model_protocol import (ModelParameters, Protocols, SimulationParameters,
                                        load_protocol_set, save_protocol_set)
from initial_positions import log_coverage_parameters

NUM_TESTING_PROTOCOLS = 48
# R3.4.a rebuttal (reviewer 3): NON piu' costruito a module import -- vedi
# build_pool_of_protocols(), chiamata esplicitamente in __main__ dopo aver
# seminato random da PROTOCOL_SEED.
POOL_OF_PROTOCOLS = []


def build_pool_of_protocols(seed, protocols_file=None):
    """Carica il set rilasciato se esiste, altrimenti lo genera e lo scrive.

    R3.4.a rebuttal: i 48 protocolli sono un artefatto RILASCIATO, non un
    sottoprodotto rigenerato a ogni run. Quando il file c'e', si salta anche
    test_and_fix_test_protocols(): il set e' gia' stato validato quando e'
    stato scritto, e rieseguire il fix-up reintrodurrebbe la dipendenza dal
    comportamento del simulatore che il file esiste proprio per rimuovere.
    Ritorna (protocolli, caricati_da_file).
    """
    if protocols_file and os.path.isfile(protocols_file):
        print(f"Loading released protocol set from {protocols_file}")
        return load_protocol_set(protocols_file, seed, NUM_TESTING_PROTOCOLS), True
    log_coverage_parameters()
    random.seed(seed)
    return [
        Protocols.get_random() for _ in range(NUM_TESTING_PROTOCOLS)
    ], False

def alive_cells(output_folder):
    # Creating a MCDS reader
    reader = multicellds.MultiCellDS(output_folder=output_folder)
    # Creating an iterator to load a cell DataFrame for each stored simulation time step
    df_iterator = reader.cells_as_frames_iterator()
    step_alive = []
    time_steps = []

    for (t, df_cells) in df_iterator:
        alive = (df_cells.current_phase==14).sum()
        step_alive.append(alive)
        time_steps.append(t)
    return step_alive

"""
This script creates new Boolean model variants by mutating existing models.
"""

# Global variable for mutation probabilities (set via command line)
MUTATION_P = None

MUTATION_TYPES = [
    "switch_nodes_logic",
    "replace_logical_operator",
    "replace_node_inside_logic",
    "negate_subexpression",
    "add_input_to_logic",
    "add_new_node",
    "randomize_node_logic",
    "randomize_parameter",
]

def mutate(file, temp_dir, N_ITER, created_nodes=0, max_created_nodes=45):
    n_added = 0
    mutation_counts = {t: 0 for t in MUTATION_TYPES}
    print(f"Mutating {file}")
    with open(f"{file}.bnd", 'r') as bnd_file:
        with open(f"{file}.cfg", 'r') as cfg_file:
            boolean_model = BooleanModel()
            boolean_model.import_from_bnd(bnd_file, cfg_file)
            for _ in range(N_ITER):
                operation = np.random.choice(
                    [boolean_model.switch_nodes_logic, boolean_model.replace_logical_operator,
                        boolean_model.replace_node_inside_logic, boolean_model.negate_subexpression,
                        boolean_model.add_input_to_logic, boolean_model.add_new_node, boolean_model.randomize_node_logic,
                        boolean_model.randomize_parameter],
                    p=MUTATION_P)
                if operation == boolean_model.add_new_node:
                    if created_nodes+n_added >= max_created_nodes:
                        continue
                    n_added += 1
                operation()
                mutation_counts[operation.__name__] += 1
            save_to_file(boolean_model, temp_dir + "/tmp_boolean_model")
    return n_added, mutation_counts

class OpenedModel:
    def __init__(self, name, out_dir, max_created_nodes):
        self.name = name
        self.out_dir = out_dir
        self.simulation_states = None
        self.created_nodes = 0
        self.max_created_nodes = max_created_nodes
        self.mutation_counts = {t: 0 for t in MUTATION_TYPES}

    def get_mutated_boolean_model(self, N_ITER):
        temp_path = os.path.join(self.out_dir, "temp")
        n_added, step_mutation_counts = mutate(
            os.path.join(self.out_dir, self.name),
            temp_path,
            N_ITER,
            self.created_nodes,
            self.max_created_nodes
        )
        p = OpenedModel("tmp_boolean_model", temp_path, self.max_created_nodes)
        p.created_nodes = self.created_nodes + n_added
        p.max_created_nodes = self.max_created_nodes
        p.mutation_counts = {
            t: self.mutation_counts.get(t, 0) + step_mutation_counts.get(t, 0)
            for t in MUTATION_TYPES
        }
        return p

    def get_physiboss_states(self):
        # Esegue i NUM_TESTING_PROTOCOLS protocolli IN PARALLELO (pool
        # locale nativo, default -- vedi run_protocols_pool in physiboss.py)
        # invece che uno alla volta: era il collo di bottiglia sequenziale
        # piu' lento della pipeline (fino a NUM_TESTING_PROTOCOLS simulazioni
        # per OGNI candidato mutato testato).
        model = ModelParameters(
            self.out_dir.split("/")[-1],
            self.name
        )
        sim_params = SimulationParameters.get_test_defaults()
        pool_path = os.path.dirname(self.out_dir)

        has_errors = [False]
        states = [None] * len(POOL_OF_PROTOCOLS)

        def _process(index, output_dir):
            if output_dir is None:
                print("Failed simulation")
                states[index] = np.array([0] * 20)
                has_errors[0] = True
                return
            try:
                alive = alive_cells(output_dir)
                states[index] = signature_window(alive)
            except Exception:
                print("Failed simulation")
                states[index] = np.array([0] * 20)
                has_errors[0] = True

        run_protocols_pool(model, POOL_OF_PROTOCOLS, sim_params, pool_path, _process)
        self.simulation_states = states
        return has_errors[0]

    def rename(self, base_path, name):
        os.system(f"mv {self.out_dir}/{self.name}.cfg {base_path}/{name}.cfg")
        os.system(f"mv {self.out_dir}/{self.name}.bnd {base_path}/{name}.bnd")
        self.name = name
        self.out_dir = base_path

    def export_simulation_states(self):
        np.savetxt(os.path.join(self.out_dir, self.name + "_states.csv"), self.simulation_states, delimiter="\t")

    def export_mutation_counts(self):
        json_path = os.path.join(self.out_dir, f"{self.name}_mutations.json")
        with open(json_path, "w") as f:
            json.dump(self.mutation_counts, f, indent=2, sort_keys=True)
            f.write("\n")

#Linear distance measure
def linear_distance_single_step(p1, p2):
    # p1, p2 are 1D numpy arrays
    return np.linalg.norm(p1 - p2)
def linear_distance_flattened(p1, p2):
    # p1, p2 are 2D numpy arrays
    return linear_distance_single_step(p1.flatten(), p2.flatten()) / p1.shape[0]

def save_checkpoint(ckpt_path, random_state, np_random_state, n_iter, num_tested, target, completed=False):
    """ckpt_path DEVE stare fuori dagli output della rule Snakemake che invoca
    questo script (vedi --checkpoint-path). Snakemake cancella gli output di una
    rule PRIMA di eseguirla -- Job.prepare() chiama remove_existing_output()
    (snakemake/jobs.py), che per un output dichiarato directory() finisce in
    shutil.rmtree() (snakemake/io/__init__.py). Un checkpoint scritto dentro
    l'output (o dentro la sua .tmp) viene quindi distrutto prima che
    load_checkpoint() possa leggerlo, e il resume non parte mai -- verificato
    sperimentalmente con snakemake 9.14.3. Nessun flag CLI disattiva quella
    rimozione: --keep-incomplete agisce sulla pulizia DOPO un fallimento
    (jobs.py), non su quella prima dell'esecuzione.
    """
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    tmp_path = f"{ckpt_path}.tmp"
    data = {
        "random_state": random_state,
        "np_random_state": np_random_state,
        "n_iter": n_iter,
        "num_tested": num_tested,
        "target": target,
        "completed": completed,
    }
    with open(tmp_path, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(ckpt_path):
    if not os.path.isfile(ckpt_path):
        return None
    try:
        with open(ckpt_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Warning: Failed to load checkpoint from {ckpt_path}: {e}")
        return None


def count_created_nodes(bnd_path):
    if not os.path.isfile(bnd_path):
        return 0
    count = 0
    with open(bnd_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Node ") or line.startswith("node "):
                parts = line.split()
                if len(parts) > 1 and parts[1].startswith("NODE_"):
                    count += 1
    return count


def load_existing_pool(target_path, max_created_nodes=45):
    pool = {}
    for base_pool in sorted(os.listdir(target_path)):
        family_dir = os.path.join(target_path, base_pool)
        if not os.path.isdir(family_dir) or base_pool in ("temp", "tmp") or base_pool.startswith("."):
            continue
        pool[base_pool] = []
        v_indices = []
        for file in os.listdir(family_dir):
            if file.startswith("V") and file.endswith(".cfg"):
                idx_str = file[1:-4]
                if idx_str.isdigit():
                    v_indices.append(int(idx_str))
        v_indices.sort()
        for i in v_indices:
            name = f"V{i}"
            cfg_file = os.path.join(family_dir, f"{name}.cfg")
            bnd_file = os.path.join(family_dir, f"{name}.bnd")
            states_file = os.path.join(family_dir, f"{name}_states.csv")
            if not (os.path.isfile(cfg_file) and os.path.isfile(bnd_file) and os.path.isfile(states_file)):
                print(f"Warning: Incomplete variant files for {base_pool}/{name}")
                continue
            model = OpenedModel(name, family_dir, max_created_nodes)
            model.simulation_states = np.loadtxt(states_file, delimiter="\t")
            model.created_nodes = count_created_nodes(bnd_file)
            mutations_file = os.path.join(family_dir, f"{name}_mutations.json")
            if not os.path.isfile(mutations_file) and os.path.isfile(os.path.join(family_dir, f"{name}.json")):
                mutations_file = os.path.join(family_dir, f"{name}.json")
            if os.path.isfile(mutations_file):
                with open(mutations_file, "r") as f:
                    model.mutation_counts = json.load(f)
            else:
                model.mutation_counts = {t: 0 for t in MUTATION_TYPES}
                model.export_mutation_counts()
            pool[base_pool].append(model)
    return pool


def run(directory, target, boolean_models_pool, min_dist=0.15, max_tested=200000,
        min_mutations=10, max_mutations=2000, start_num_tested=0, start_n_iter=None,
        checkpoint_path=None, stall_restart=0, stall_sampling="log"):
    print("RUN")
    # Uscita dallo stallo del contatore adattivo. La regola dichiarata
    # (x0.75 ad accettazione, x1.5 a scarto, limiti 10-2000) resta identica;
    # in piu', dopo `stall_restart` scarti CONSECUTIVI n_iter viene
    # ricampionato a caso nell'intervallo, verso l'alto o verso il basso.
    # Motivo: la regola presume che uno scarto significhi "troppo simile,
    # serve piu' mutazione". Quando lo scarto e' per estinzione, piu'
    # mutazione peggiora, e il contatore sale fino a 2000 e ci resta: al tetto
    # uno scarto non lo muove (min(3000, 2000)) e una singola accettazione
    # (-> 1500) viene riassorbita dallo scarto successivo. Misurato: 40
    # candidati consecutivi a 2000 con 1 accettazione. stall_restart=0
    # disattiva tutto (comportamento del paper).
    # "log": log-uniforme, mediana ~140, copre 10-100 / 100-1000 / 1000-2000
    # in parti uguali. "uniform": mediana ~1000, sette estrazioni su otto
    # sopra 250. Il generatore e' `random`, seedato da MUTATION_SEED e salvato
    # nel checkpoint: riproducibile. Il conteggio degli scarti consecutivi
    # non va nel checkpoint e riparte da 0 alla ripresa.
    consecutive_rejections = 0
    def _restart_n_iter():
        if stall_sampling == "uniform":
            return random.randint(min_mutations, max_mutations)
        lo, hi = math.log(min_mutations), math.log(max_mutations)
        return int(round(math.exp(random.uniform(lo, hi))))
    # Default coerente con __main__: file FRATELLO di `directory`, mai al suo
    # interno -- vedi save_checkpoint() per il perche' (Snakemake cancella gli
    # output di una rule prima di rieseguirla).
    if checkpoint_path is None:
        checkpoint_path = os.path.abspath(directory).rstrip(os.sep) + ".checkpoint.pkl"
    print(f"Starting run: target={target}, min_dist={min_dist}, max_tested={max_tested}, checkpoint={checkpoint_path}")
    distances = CorrelationDistances()
    for base_pool in sorted(boolean_models_pool.keys()):
        print(f"Adding base pool {base_pool} to distances. {len(boolean_models_pool[base_pool])} models.")
        for boolean_model in boolean_models_pool[base_pool]:
            distances.add_element(boolean_model.simulation_states)

    num_tested = start_num_tested
    n_iter = start_n_iter if start_n_iter is not None else min_mutations
    # R1.4.a rebuttal (reviewer 1): "how many mutations are typically
    # introduced" -- non era registrato da nessuna parte. n_iter e' un
    # contatore adattivo GLOBALE (decade dopo un'accettazione, cresce dopo
    # uno scarto), condiviso fra tutte le famiglie in questo run: quello
    # loggato qui e' il valore usato per produrre QUEL candidato specifico,
    # non una media o un budget fisso. Un file .jsonl (append, non un unico
    # json riscritto ogni volta) per essere resiliente a un'interruzione a
    # meta' run su max_tested=200000 tentativi.
    mutation_log_path = os.path.join(directory, "mutation_counts.jsonl")

    # Save initial checkpoint
    save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=(target <= 0))

    if target <= 0:
        print_and_log(f"Target already satisfied ({target} remaining). Finished.")
        return

    while target > 0 and num_tested < max_tested:
        print(f"Num tested: {num_tested}, Target remaining: {target}")
        num_tested += 1
        print_and_log("Testing new boolean_model - " + str(target) + f" - {n_iter} iterations")
        candidate_pool = np.random.choice(sorted(boolean_models_pool.keys()))
        candidate = np.random.choice(boolean_models_pool[candidate_pool])
        boolean_model = candidate.get_mutated_boolean_model(n_iter)
        try:
            has_errors = boolean_model.get_physiboss_states()
            print(f"Has errors: {has_errors}")
            if has_errors:
                print(f"Simulation errors - num_tested: {num_tested}, target: {target}")
                save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=False)
                continue
        except KeyboardInterrupt:
            save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=False)
            # Exit NON-zero: con exit(0) Snakemake considera la rule riuscita,
            # esegue comunque il "cp -r {output.tmp} {output.mutated_boolean_models}"
            # che segue nello shell block -- promuovendo un pool PARZIALE a output
            # ufficiale -- e marca la rule come completata, cosi' le rule a valle
            # partono su dati incompleti senza alcuna segnalazione. Con exit != 0
            # la rule fallisce, il cp non parte, e --keep-incomplete puo' preservare
            # gli output parziali.
            sys.exit(1)
        except Exception as e:
            print_and_log(f"Error during simulation: {e}")
            save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=False)
            continue

        min_dist_val = distances.test_element(boolean_model.simulation_states)
        print_and_log("Min correlation distance: " + str(min_dist_val))
        # Diagnostica: la sola distanza non dice se il candidato era vivo,
        # estinto o insensibile alla rete. Media di cellule vive sui protocolli
        # e quanti protocolli finiscono a zero.
        _st = np.asarray(boolean_model.simulation_states, dtype=float)
        print_and_log(f"Alive mean: {_st.mean():.1f}  zero-protocols: {int((_st[:, -1] == 0).sum())}/{_st.shape[0]}  "
                      f"mutations: {n_iter}")
        # PHYSIBENCH_SAVE_ALL_STATES=1: salva la firma di OGNI candidato, anche
        # scartato, per poter ricalcolare offline distanze alternative sugli
        # stessi candidati senza risimulare. Nessun effetto sulle decisioni.
        if os.environ.get("PHYSIBENCH_SAVE_ALL_STATES") == "1":
            _all = os.path.join(directory, "_all_candidates")
            os.makedirs(_all, exist_ok=True)
            np.savetxt(os.path.join(_all, f"c{num_tested:05d}.csv"), _st, delimiter="\t")
            with open(os.path.join(_all, "index.jsonl"), "a") as _f:
                _f.write(json.dumps({"i": num_tested, "family": candidate_pool, "parent": candidate.name,
                                     "n_iter": n_iter, "dist": float(min_dist_val),
                                     "alive_mean": float(_st.mean()),
                                     "zero_protocols": int((_st[:, -1] == 0).sum()),
                                     "accepted": bool(not has_errors and min_dist_val > min_dist)}) + "\n")
        #euclidean_distances = EuclideanDistance.test_element([p.simulation_states for p in boolean_models_pool], boolean_model.simulation_states)
        #print_and_log("Euclidean distances: " + str(euclidean_distances))
        if not has_errors and min_dist_val > min_dist:
            variant_id = f"V{len(boolean_models_pool[candidate_pool])}"
            with open(mutation_log_path, "a") as f:
                f.write(json.dumps({"family": candidate_pool, "variant_id": variant_id, "n_mutations": n_iter}) + "\n")
            n_iter = max(int(n_iter * 0.75), min_mutations)
            consecutive_rejections = 0
            print_and_log("Adding to pool")
            boolean_model.rename(os.path.join(directory, candidate_pool), variant_id)
            boolean_model.export_simulation_states()
            boolean_model.export_mutation_counts()
            boolean_models_pool[candidate_pool].append(boolean_model)
            distances.add_element(boolean_model.simulation_states)
            target -= 1
        else:
            print_and_log("Discard")
            n_iter = min(int(n_iter * 1.5), max_mutations)
            consecutive_rejections += 1
            if stall_restart and consecutive_rejections >= stall_restart:
                n_iter = _restart_n_iter()
                consecutive_rejections = 0
                print_and_log(f"Stall: {stall_restart} consecutive rejections, n_iter resampled -> {n_iter}")

        save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=(target <= 0))

    print_and_log(f"Finished. Number of tested boolean_models: {num_tested}, remaining target: {target}")
    save_checkpoint(checkpoint_path, random.getstate(), np.random.get_state(), n_iter, num_tested, target, completed=True)


def init_new(target_path, pool_path, max_created_nodes=45):
    if not os.path.exists(target_path):
        os.makedirs(target_path)
    if not os.path.exists(target_path + "/temp"):
        os.makedirs(target_path + "/temp")
    base_pools = sorted(os.listdir(pool_path))
    pool = {}
    # Create directories corresponding to base pools
    for base_pool in base_pools:
        base_pool_dir = os.path.join(pool_path, base_pool)
        if not os.path.isdir(base_pool_dir):
            print(f"Skipping {base_pool}, not a directory")
            continue
        dest_family_dir = os.path.join(target_path, base_pool)
        os.makedirs(dest_family_dir, exist_ok=True)
        os.makedirs(os.path.join(dest_family_dir, "temp"), exist_ok=True)
        i = 0
        pool[base_pool] = []
        for file in sorted(os.listdir(base_pool_dir)):
            if file.endswith(".cfg"):
                boolean_model_basename = file[:-4]
                cfg_file = os.path.join(base_pool_dir, boolean_model_basename + ".cfg")
                bnd_file = os.path.join(base_pool_dir, boolean_model_basename + ".bnd")
                dest_cfg = os.path.join(dest_family_dir, f"V{i}.cfg")
                dest_bnd = os.path.join(dest_family_dir, f"V{i}.bnd")
                dest_states = os.path.join(dest_family_dir, f"V{i}_states.csv")
                dest_mutations = os.path.join(dest_family_dir, f"V{i}_mutations.json")

                boolean_model = OpenedModel(f"V{i}", dest_family_dir, max_created_nodes)
                boolean_model.max_created_nodes = max_created_nodes

                # Check if this base model is already created and simulated from a previous partial run
                if os.path.isfile(dest_cfg) and os.path.isfile(dest_bnd) and os.path.isfile(dest_states):
                    print(f"Loading already initialized base model {base_pool}/V{i}")
                    boolean_model.simulation_states = np.loadtxt(dest_states, delimiter="\t")
                    boolean_model.created_nodes = count_created_nodes(dest_bnd)
                    if not os.path.isfile(dest_mutations) and os.path.isfile(os.path.join(dest_family_dir, f"V{i}.json")):
                        dest_mutations = os.path.join(dest_family_dir, f"V{i}.json")
                    if os.path.isfile(dest_mutations):
                        with open(dest_mutations, "r") as f:
                            boolean_model.mutation_counts = json.load(f)
                    else:
                        boolean_model.mutation_counts = {t: 0 for t in MUTATION_TYPES}
                        boolean_model.export_mutation_counts()
                else:
                    print(f"Simulating base model: {boolean_model_basename}, file {file}")
                    shutil.copyfile(cfg_file, dest_cfg)
                    shutil.copyfile(bnd_file, dest_bnd)
                    print(f"Created base model {boolean_model_basename}, file {file}, copied in {dest_cfg}")
                    n_errors = 0
                    while True:
                        has_errors = boolean_model.get_physiboss_states()
                        if has_errors:
                            n_errors += 1
                            if n_errors < 3:
                                print(f"Simulation errors in base model {boolean_model_basename}, file {file}, re-trying...")
                            else:
                                print(f"Too many errors with base model {boolean_model_basename}, file {file}")
                                raise Exception("Simulation errors in base model.")
                        else:
                            break
                    boolean_model.export_simulation_states()
                    boolean_model.export_mutation_counts()
                pool[base_pool].append(boolean_model)
                i += 1
    return pool

def test_and_fix_test_proticols(original_path):


    global POOL_OF_PROTOCOLS

    # Find any random model. original_path (base_pool_dir) also contains
    # make_model_generic.log written by the base_pool stage alongside the
    # per-family subdirectories -- os.listdir() order is filesystem-dependent,
    # not alphabetical, so without filtering to directories this could pick
    # the log file and crash with NotADirectoryError (found via the local
    # smoke test, see physibench_pipeline_smoke_test/README.md).
    families = sorted([f for f in os.listdir(original_path) if os.path.isdir(os.path.join(original_path, f))])
    if len(families) == 0:
        print("No models found in the original path.")
        return
    family = families[0]
    models = sorted([f for f in os.listdir(os.path.join(original_path, family)) if f.endswith('.cfg')])
    if len(models) == 0:
        print("No models found in the original path.")
        return
    model_name = models[0][:-4] # remove .cfg or .bnd extension

    def test_protocol(protocol):
        # Run the simulation
        try:
            model = ModelParameters(
                family,
                model_name
            )
            sim_params = SimulationParameters.get_test_defaults()
            _ = LocalPhysiboss.run_local(model, protocol, sim_params, original_path)
        except Exception as e:
            print(e)
            return False
        return True

    for i in range(len(POOL_OF_PROTOCOLS)):
        while True:
            protocol = POOL_OF_PROTOCOLS[i]
            is_working = test_protocol(protocol)
            if is_working:
                break
            else:
                print(f"Protocol {i} is not working, replacing with a new one.")
                POOL_OF_PROTOCOLS[i] = Protocols.get_random()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Create Boolean model variants by mutating existing models.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument('target_directory', type=str,
                        help='Directory where variants will be created')
    parser.add_argument('pool_directory', type=str,
                        help='Directory containing the pool of base models')
    parser.add_argument('target_number', type=int,
                        help='Target number of Boolean models to generate')

    # Optional arguments for configuration
    parser.add_argument('--min-dist', type=float, default=0.15,
                        help='Minimum correlation distance threshold')
    parser.add_argument('--max-tested', type=int, default=200000,
                        help='Maximum number of models to test')
    parser.add_argument('--max-created-nodes', type=int, default=45,
                        help='Maximum number of created nodes allowed')
    parser.add_argument('--min-mutations', type=int, default=10,
                        help='Minimum number of mutations per iteration')
    parser.add_argument('--max-mutations', type=int, default=2000,
                        help='Maximum number of mutations per iteration')

    # Mutation probabilities
    parser.add_argument('--mutation-probs', type=float, nargs=8,
                        default=[0.15, 0.26, 0.228, 0.25, 0.01, 0.002, 0.1, 0.00],
                        metavar=('SWITCH', 'REPLACE_OP', 'REPLACE_NODE', 'NEGATE',
                                'ADD_INPUT', 'ADD_NODE', 'RANDOMIZE_LOGIC', 'RANDOMIZE_PARAM'),
                        help='Mutation probabilities: switch_nodes_logic replace_logical_operator '
                             'replace_node_inside_logic negate_subexpression add_input_to_logic '
                             'add_new_node randomize_node_logic randomize_parameter')
    # R3.4.a rebuttal (reviewer 3): seed dedicati, non un unico master seed.
    parser.add_argument('--protocol-seed', type=int, default=42,
                        help='Seed for the 48 online-evaluation protocols')
    parser.add_argument("--protocols-file", type=str, default=None,
                         help="Released online-evaluation protocol set (JSON). Loaded when present; "
                              "generated from --protocol-seed and written here when absent. "
                              "Delete the file to regenerate deliberately (R3.4.a rebuttal).")
    parser.add_argument('--stall-restart', type=int, default=0,
                        help="Dopo N scarti consecutivi ricampiona n_iter a caso in "
                             "[min-mutations, max-mutations]. 0 = disattivato (regola del paper).")
    parser.add_argument('--stall-sampling', choices=['log', 'uniform'], default='log',
                        help="Distribuzione del ricampionamento: log-uniforme (default) o uniforme.")
    parser.add_argument('--mutation-seed', type=int, default=44,
                        help='Seed for mutation-operator selection during variant generation')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                        help='Path del file di checkpoint per la ripresa (start-and-stop). DEVE stare '
                             'fuori dagli output della rule Snakemake: Snakemake cancella gli output di '
                             'una rule prima di rieseguirla (remove_existing_output -> shutil.rmtree per '
                             'gli output directory()), quindi un checkpoint dentro target_directory o '
                             'dentro la sua .tmp viene distrutto prima di poter essere letto. '
                             'Default: <target_directory>.checkpoint.pkl, cioe\' un file FRATELLO della '
                             'directory di output, non contenuto in essa.')

    args = parser.parse_args()

    # Validate mutation probabilities sum to ~1.0
    prob_sum = sum(args.mutation_probs)
    if not (0.99 <= prob_sum <= 1.01):
        print(f"Warning: Mutation probabilities sum to {prob_sum}, not 1.0. Normalizing...")
        args.mutation_probs = [p / prob_sum for p in args.mutation_probs]

    print(f"Building pool of {NUM_TESTING_PROTOCOLS} protocols with seed {args.protocol_seed}")
    POOL_OF_PROTOCOLS, loaded_from_file = build_pool_of_protocols(
        args.protocol_seed, args.protocols_file)

    if loaded_from_file:
        # Vedi make_model_generic.py: il set caricato e' gia' validato.
        print("Protocol set loaded from file, skipping protocol validation")
    else:
        test_and_fix_test_proticols(args.pool_directory)
        if args.protocols_file:
            save_protocol_set(args.protocols_file, POOL_OF_PROTOCOLS, args.protocol_seed)
            print(f"Released protocol set written to {args.protocols_file}")

    # Set global MUTATION_P (used by mutate function)
    MUTATION_P = args.mutation_probs

    # Default: file FRATELLO di target_directory (es. ".../mutated.tmp.checkpoint.pkl"),
    # non un file al suo interno -- vedi save_checkpoint() e --checkpoint-path.
    checkpoint_path = args.checkpoint_path or (os.path.abspath(args.target_directory).rstrip(os.sep) + ".checkpoint.pkl")
    print(f"Checkpoint path: {checkpoint_path}")

    ckpt = load_checkpoint(checkpoint_path)
    if ckpt is not None:
        print(f"Existing checkpoint found at {checkpoint_path}. Resuming process...")
        if ckpt.get("completed", False) or ckpt.get("target", 1) <= 0:
            print(f"Target of {args.target_number} models already reached. Nothing to do.")
            exit(0)

        pool = load_existing_pool(args.target_directory, args.max_created_nodes)
        set_log_Path(os.path.join(args.target_directory, "logs.txt"))
        print_and_log(f"Resuming process from checkpoint: {ckpt.get('num_tested', 0)} tested, {ckpt.get('target', 0)} target remaining.")

        # Restore exact RNG states
        random.setstate(ckpt["random_state"])
        np.random.set_state(ckpt["np_random_state"])

        run(
            args.target_directory,
            target=ckpt["target"],
            boolean_models_pool=pool,
            min_dist=args.min_dist,
            max_tested=args.max_tested,
            min_mutations=args.min_mutations,
            max_mutations=args.max_mutations,
            start_num_tested=ckpt.get("num_tested", 0),
            start_n_iter=ckpt.get("n_iter", args.min_mutations),
            checkpoint_path=checkpoint_path,
            stall_restart=args.stall_restart,
            stall_sampling=args.stall_sampling,
        )
    else:
        print("Creating/initializing pool...")
        pool = init_new(args.target_directory, args.pool_directory, args.max_created_nodes)
        set_log_Path(os.path.join(args.target_directory, "logs.txt"))
        print_and_log(f"Starting new process.")

        total_base_models = sum(len(models) for models in pool.values())
        target_mutated = max(0, args.target_number - total_base_models)
        print(
            "Starting process with:\n",
            f"* Target dir: {args.target_directory}\n",
            f"* Target total: {args.target_number}\n",
            f"* Base models: {total_base_models}\n",
            f"* Mutated target remaining: {target_mutated}"
        )
        # Seed dedicato per la fase di mutazione vera e propria (selezione
        # dell'operatore, dei nodi coinvolti, ecc.) -- reseminato qui, dopo
        # test_and_fix_test_proticols()/init_new() (che possono ancora consumare
        # random per i rimpiazzi di protocolli), cosi' l'intero run di mutazione
        # e' riproducibile da questo solo seed.
        random.seed(args.mutation_seed)
        np.random.seed(args.mutation_seed)
        run(
            args.target_directory,
            target=target_mutated,
            boolean_models_pool=pool,
            min_dist=args.min_dist,
            max_tested=args.max_tested,
            min_mutations=args.min_mutations,
            max_mutations=args.max_mutations,
            checkpoint_path=checkpoint_path,
            stall_restart=args.stall_restart,
            stall_sampling=args.stall_sampling,
        )
