import argparse
import json
import numpy as np
import random
import sys
import os
import shutil
from boolean_model_mutation import *
from distances import CorrelationDistances
from utils import print_and_log, set_log_Path, signature_window
from physiboss import LocalPhysiboss, run_protocols_pool
from simulation_model_protocol import (ModelParameters, Protocols, SimulationParameters,
                                        load_protocol_set, save_protocol_set)
from initial_positions import log_coverage_parameters
from pctk import multicellds
MAX_ERRORS = 10

NUM_TESTING_PROTOCOLS = 48
# R3.4.a rebuttal (reviewer 3): NON piu' costruito a module import (era il bug
# segnalato -- rerun diversi generavano protocolli diversi). Costruito
# esplicitamente in __main__ via build_pool_of_protocols(), dopo aver seminato
# random/np.random da PROTOCOL_SEED. Resta un global riassegnabile perche'
# test_and_fix_test_protocols() lo sostituisce elemento per elemento se un
# protocollo generato risulta non eseguibile.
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

def run_simulation_(cfg_filename, bnd_filename, out_dir):
    with open(cfg_filename, 'r') as cfg_file:
        with open(bnd_filename, 'r') as bnd_file:
            boolean_model = BooleanModel()
            boolean_model.import_from_bnd(bnd_file, cfg_file)
            boolean_model.make_generic()
            temp_dir = out_dir + "/_temp_boolean_model"
            save_to_file(boolean_model, temp_dir)

            # Esegue i NUM_TESTING_PROTOCOLS protocolli IN PARALLELO (pool
            # locale nativo, default -- vedi run_protocols_pool in
            # physiboss.py) invece che uno alla volta: era il collo di
            # bottiglia sequenziale piu' lento della pipeline (fino a
            # NUM_TESTING_PROTOCOLS simulazioni per OGNI candidato generico
            # testato). max_retries=2 mantiene lo stesso tetto di tentativi
            # per protocollo (3 in totale) del ciclo while precedente.
            try:
                model = ModelParameters(
                    out_dir.split("/")[-1],
                    "_temp_boolean_model"
                )
                sim_params = SimulationParameters.get_test_defaults()
                pool_path = os.path.dirname(out_dir)

                config_results = [None] * len(POOL_OF_PROTOCOLS)
                failed_indices = []

                def _process(index, output_dir):
                    if output_dir is None:
                        failed_indices.append(index)
                        return
                    try:
                        alive = alive_cells(output_dir)
                        config_results[index] = signature_window(alive)
                    except Exception:
                        failed_indices.append(index)

                run_protocols_pool(model, POOL_OF_PROTOCOLS, sim_params, pool_path, _process, max_retries=2)

                if failed_indices:
                    for i in failed_indices:
                        protocol = POOL_OF_PROTOCOLS[i]
                        print(f"protocol {i} failed after retries:",
                            protocol.treatment_duration,
                            protocol.treatment_period,
                            protocol.xmin,
                            protocol.xmax,
                            protocol.ymin,
                            protocol.ymax,
                            protocol.initial_positions.type,
                            protocol.initial_positions.density,
                            protocol.initial_positions.mode,
                            protocol.initial_positions.center,
                            protocol.initial_positions.length,
                        )
                    raise RuntimeError(f"{len(failed_indices)} protocol(s) failed after retries: {failed_indices}")
                config_results = np.array(config_results)
            except Exception as e:
                print("Exception:", e)
                raise e
            finally:
                os.remove(temp_dir + ".bnd")
                os.remove(temp_dir + ".cfg")
            return boolean_model, config_results

def log_interface_assignment(out_dir, model_name, boolean_model):
    """R3.3.a rebuttal: registra quale nodo del modello sorgente ricopre ciascun
    ruolo di interfaccia in QUESTO base model. L'informazione esiste solo dentro
    make_generic() (dopo la rinomina il nome originale e' perso), quindi va
    salvata al momento in cui il modello viene accettato, altrimenti per
    ricostruirla servirebbe rigenerare l'intero base pool.

    Formato .jsonl in append (non un unico json riscritto) per resistere a
    un'interruzione a meta' generazione, stessa scelta di mutation_counts.jsonl.
    """
    assignment = getattr(boolean_model, "interface_assignment", None)
    if not assignment:
        return
    entry = {"model": model_name, "assignment": assignment}
    with open(os.path.join(out_dir, "interface_assignment.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def create_generics(cfg_filename, bnd_filename, out_dir, target,
                    min_alive_fraction=0.25, max_tries=None):
    distances = CorrelationDistances()
    pool = 0
    errors = 0
    tries = 0
    # Ogni tentativo costa NUM_TESTING_PROTOCOLS simulazioni, quindi il tetto di
    # default (target * 700) vale ~100.000 simulazioni per una famiglia con
    # target 3: termina, ma non entro un tempo utile. max_tries lo rende
    # esplicito per le prove diagnostiche, dove servono i tentativi RESPINTI --
    # le righe "Non vitale" dicono gia' quante cellule sopravvivono.
    limit = max_tries if max_tries is not None else target * 700
    while(pool < target):
        print_and_log(f"Creating generic boolean model {pool+1}/{target} - tries {tries}")
        tries += 1
        if tries > limit:
            print_and_log(f"Too many tries without success ({limit}), giving up.")
            return

        try:
            boolean_model, states = run_simulation_(cfg_filename, bnd_filename, out_dir)
            print(f"States: {states}")
        except KeyboardInterrupt:
            exit()
        except Exception as e:
            print_and_log("Error during simulation - retrying.")
            errors += 1
            if errors > MAX_ERRORS:
                print_and_log("Too many errors, giving up.")
                return
            continue

        errors = 0
        # Criterio di VITALITA'. Prima si chiedeva solo che il 5% dei valori
        # della firma fosse diverso da zero, il che distingue "tutto morto" da
        # "quasi tutto morto" e lascia passare il secondo: misurato, un base
        # model con 0,1 cellule vive di media veniva accettato.
        #
        # Conseguenza: dei 63 base model generati, 6 avevano piu' di 20 cellule
        # vive di media e la mediana era 0,0. Quei base model non vitali
        # diventavano i genitori dei 2122 mutanti, che ereditavano l'estinzione,
        # e il filtraggio offline (std > 30) non poteva poi trovare niente.
        #
        # Si confronta la popolazione superstite con quella INIZIALE dei
        # protocolli, non con una costante: le due scale sono legate, e una
        # soglia assoluta andrebbe ritarata ogni volta che cambia
        # InitialPosition.
        popolazione_iniziale = np.mean([len(p.initial_positions.get_cells())
                                         for p in POOL_OF_PROTOCOLS])
        superstiti = float(np.mean(states))
        if superstiti < min_alive_fraction * popolazione_iniziale:
            print_and_log(f"Non vitale: {superstiti:.1f} cellule vive di media contro "
                          f"{popolazione_iniziale:.1f} iniziali "
                          f"({superstiti / popolazione_iniziale:.1%} < {min_alive_fraction:.0%})")
            continue

        if pool == 0:
            print_and_log("First model, adding to pool without distance check.")
            distances.add_element(states)
            save_to_file(boolean_model, out_dir + f"/P{pool}")
            log_interface_assignment(out_dir, f"P{pool}", boolean_model)
            pool += 1
            continue

        dist = distances.test_element(states)
        if dist >= 0.2:
            print_and_log(f"Distance {dist:.3f} is above threshold, adding model to pool.")
            save_to_file(boolean_model, out_dir + f"/P{pool}")
            log_interface_assignment(out_dir, f"P{pool}", boolean_model)
            pool += 1
            distances.add_element(states)
            continue
        print(f"Distance too small ({dist}), retrying. This was try n. {tries} for model {pool+1}/{target}.")


def test_and_fix_test_protocols(original_path):
    global POOL_OF_PROTOCOLS

    # Find any random model
    family = "cell_cycle"
    models = sorted([f for f in os.listdir(os.path.join(original_path, family)) if f.endswith('.cfg')])
    if len(models) == 0:
        print("No models found in the path: ", os.path.join(original_path, family))
        exit(1)
    model_name = models[0][:-4] # remove .cfg or .bnd extension
    # Make it generic
    # La temp dir vive DENTRO la cartella dei modelli di riferimento, che e'
    # anche l'input su cui main() itera per trovare le famiglie: se un run si
    # interrompe prima del "rm -rf" finale, al giro successivo os.makedirs
    # fallisce e, peggio, "temp_path" verrebbe scambiata per un'ottava famiglia.
    # Si rimuove sempre prima di ricrearla.
    temp_dir_path = os.path.join(original_path, "temp_path")
    shutil.rmtree(temp_dir_path, ignore_errors=True)
    os.makedirs(temp_dir_path, exist_ok=True)
    with open(os.path.join(original_path, family, f"{model_name}.cfg"), 'r') as cfg_file:
        with open(os.path.join(original_path, family, f"{model_name}.bnd"), 'r') as bnd_file:
            boolean_model = BooleanModel()
            boolean_model.import_from_bnd(bnd_file, cfg_file)
            boolean_model.make_generic()
            save_path = os.path.join(temp_dir_path, "test")
            save_to_file(boolean_model, save_path)

    def test_protocol(protocol):
        # Run the simulation
        try:
            model = ModelParameters(
                "temp_path",
                "test"
            )
            sim_params = SimulationParameters.get_test_defaults()
            _ = LocalPhysiboss.run_local(model, protocol, sim_params, original_path)
        except Exception as e:
            print(e)
            return False
        return True

    for i in range(len(POOL_OF_PROTOCOLS)):
        print(f"Testing protocol {i}/{len(POOL_OF_PROTOCOLS)}")
        while True:
            protocol = POOL_OF_PROTOCOLS[i]
            is_working = test_protocol(protocol)
            if is_working:
                break
            else:
                print(f"Protocol {i} is not working, replacing with a new one.")
                POOL_OF_PROTOCOLS[i] = Protocols.get_random()
    os.system(f"rm -rf {temp_dir_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the harmonised base pool of generic Boolean models.")
    parser.add_argument("original_path", help="Path to the original reference models")
    parser.add_argument("output_path", help="Path to the output base pool directory")
    parser.add_argument("target_count", type=int, help="Number of generic models to generate per family")
    parser.add_argument("--max-tries", type=int, default=None,
                        help="Tetto ai tentativi PER FAMIGLIA (default: target*700). "
                             "Ogni tentativo costa 48 simulazioni.")
    parser.add_argument("--min-alive-fraction", type=float, default=0.25,
                        help="Frazione minima della popolazione iniziale che deve restare viva "
                             "perche' un base model sia accettato (default 0.25). Prima si "
                             "chiedeva solo che il 5%% dei valori della firma fosse non nullo, e "
                             "passavano modelli con 0,1 cellule vive di media: 6 base model su 63 "
                             "superavano le 20 cellule, mediana 0,0. Quei modelli non vitali "
                             "diventavano i genitori dei 2122 mutanti.")
    parser.add_argument("--protocol-seed", type=int, default=42,
                         help="Seed for the 48 online-evaluation protocols (R3.4.a rebuttal)")
    parser.add_argument("--protocols-file", type=str, default=None,
                         help="Released online-evaluation protocol set (JSON). Loaded when present; "
                              "generated from --protocol-seed and written here when absent. "
                              "Delete the file to regenerate deliberately (R3.4.a rebuttal).")
    parser.add_argument("--interface-seed", type=int, default=43,
                         help="Seed for the generic-interface node assignment, make_generic() (R3.4.a rebuttal)")
    args = parser.parse_args()

    original_path = args.original_path
    output_path = args.output_path
    target_count = args.target_count

    set_log_Path(os.path.join(output_path, "make_model_generic.log"))

    print(f"Building pool of {NUM_TESTING_PROTOCOLS} protocols with seed {args.protocol_seed}")
    POOL_OF_PROTOCOLS, loaded_from_file = build_pool_of_protocols(
        args.protocol_seed, args.protocols_file)

    if loaded_from_file:
        # Set gia' validato quando e' stato scritto: rieseguire il fix-up
        # rimetterebbe il set in balia del comportamento del simulatore.
        print("Protocol set loaded from file, skipping protocol validation")
    else:
        print("Testing random protocols")
        test_and_fix_test_protocols(original_path)
        print("Random protocols are OK")
        if args.protocols_file:
            save_protocol_set(args.protocols_file, POOL_OF_PROTOCOLS, args.protocol_seed)
            print(f"Released protocol set written to {args.protocols_file}")

    # Seed dedicato per l'assegnazione dell'interfaccia (make_generic(), dentro
    # create_generics()) -- reseminato qui, DOPO aver finito con
    # test_and_fix_test_protocols() (che consuma random per Protocols.get_random()
    # sui rimpiazzi), cosi' l'intera fase "interface assignment" per tutte le
    # famiglie e' riproducibile da questo solo seed, indipendentemente da
    # quante chiamate random ha fatto la fase precedente.
    random.seed(args.interface_seed)
    np.random.seed(args.interface_seed)

    # Iterate over all models in the original path
    all_subdirectories = sorted(os.listdir(original_path))
    print(f"Found {len(all_subdirectories)} models to process:\n\t{', '.join(all_subdirectories)}")
    for model_file in sorted(os.listdir(original_path)):
        print(f"Processing model: {model_file}")
        cfg_file = os.path.join(original_path, model_file, model_file+".cfg")
        bnd_file = os.path.join(original_path, model_file, model_file+".bnd")
        if not os.path.isfile(cfg_file) or not os.path.isfile(bnd_file):
            print(f"Skipping {model_file}: missing .cfg or .bnd file.")
            continue
        output_path_model = os.path.join(output_path, model_file)
        os.makedirs(output_path_model, exist_ok=True)
        print(f"Processing model: {model_file}")
        create_generics(
            cfg_file,
            bnd_file,
            output_path_model,
            target_count,
            min_alive_fraction=args.min_alive_fraction,
            max_tries=args.max_tries,
        )
