import os
import dataclasses
from dataclasses import dataclass
import subprocess
import xml.etree.ElementTree as ET
from simulation_model_protocol import ModelParameters, Protocols, SimulationParameters
import subprocess
import traceback
import time
import shutil
import tempfile
import concurrent.futures
from contextlib import nullcontext
import local_pool_backend as _lpb

#############################################################
#    Physiboss:
#        - Interface to run physiboss simulations with given model and protocol parameters.
#
#    Usage:
#
#        Physiboss.get_job_list() # to get the list of results already present on the HPC server.
#           * Must have specified Physiboss.REMOTE_HPC_RESULTS_PATH correctly
#############################################################
import subprocess
SSH_MULTIPLEX_ARGS = [
    "-o", "ControlMaster=auto ",
    "-o", " ControlPath=/tmp/ssh-%r@%h:%p ",
    "-o", " ControlPersist=10m ",
    "-o", " ServerAliveInterval=60",
]
SSH_MULTIPLEX_ARGS_STRINGIFIED = " ".join(SSH_MULTIPLEX_ARGS)


def run_command(command, path=None, silent=False):
    if path is None:
        path = os.getcwd()
    completed = subprocess.run(command, shell=True, capture_output=True, text=True, cwd=path)
    if completed.returncode == 0:
        return None
    # On failure, print stdout and stderr then raise
    print("Command failed:", command)
    if not silent:
        if completed.stdout:
            print(completed.stdout)
        if completed.stderr:
            print(completed.stderr)
    raise RuntimeError(f"Command failed with exit code {completed.returncode}")

def is_singularity():
    """Check if running inside a Singularity container"""
    return 'SINGULARITY_CONTAINER' in os.environ or \
           'SINGULARITY_NAME' in os.environ


def _prepare_boolean_network_files(network_path: str, boolean_base_name: str, cfg_file: str, bnd_file: str):
    """
    Pulisce network_path e vi copia cfg_file/bnd_file rinominati come
    {boolean_base_name}.cfg/.bnd, senza toccarne il contenuto: il mapping in
    PhysiCell_settings.xml usa direttamente i nomi generici dell'interfaccia
    (input_sub, Survival, Apoptosis, NonACD). Prima qui si faceva
    "TNF"->"TNFOLD" e "input_sub"->"TNF" per adattarsi a un mapping che
    puntava al nodo TNF. Condivisa da LocalPhysiboss, RemotePhysiboss e dal
    backend local-pool.
    """
    run_command("rm -rf " + network_path)
    run_command(f"mkdir -p {network_path}")
    run_command(f"cp {cfg_file} {network_path}/{boolean_base_name}.cfg")
    run_command(f"cp {bnd_file} {network_path}/{boolean_base_name}.bnd")


def _apply_xml_settings(root, model: ModelParameters, protocol: Protocols, sim_params: SimulationParameters, n_cells: int,
                         random_seed: int = 0):
    """
    Applica a un albero ET.parse(PhysiCell_settings.xml) gia' aperto tutte
    le modifiche derivate da model/protocol/sim_params. Funzione pura
    estratta da LocalPhysiboss.run_local/RemotePhysiboss.run_remote_and_not_fetch
    (che erano identiche) cosi' la logica "cosa scrivere nell'XML" e'
    scritta una sola volta e condivisa anche dal backend local-pool
    (prepare_isolated_job piu' sotto).

    random_seed (R3.5.a rebuttal, reviewer 3): il template XML ha
    random_seed=0 hardcoded -- a parita' di configurazione PhysiCell e'
    deterministico, quindi le r repliche stocastiche per (subject, context)
    (vedi run_sampling in offline_sampling.py) devono usare seed diversi.
    """
    # PhysiCell legge random_seed come int (pugixml as_int satura a 2^31 - 1,
    # BioFVM/pugixml.cpp:4411): un seed fuori range farebbe girare piu' repliche con
    # lo stesso seed senza avvisare (bug della run di clustering del 2026-11-07).
    if isinstance(random_seed, bool) or int(random_seed) != random_seed \
            or not 0 <= int(random_seed) <= 2 ** 31 - 1:
        raise ValueError(f"random_seed {random_seed!r} outside [0, 2147483647]")
    # Set configurations from model
    for (name, value) in model.get_XML_parameters():
        elem = root.find(f'.//{name}')
        elem.text = str(value)
    if protocol is not None:
        # Contributions from protocol. absolute=False (default, tutte le fasi:
        # i 48 protocolli online, i 215 contesti dell'offline, change
        # unify-context-ranges): treatment_duration/period sono frazioni,
        # convertite in minuti su sim_params.max_time da stimulation_minutes().
        # absolute=True: gia' minuti, scritti cosi' come sono (nessuna fase lo usa).
        if getattr(protocol, "absolute", False):
            protocol_params = protocol.get_XML_parameters()
        else:
            protocol_params = protocol.get_XML_parameters_corrected(sim_params.max_time)
        for (name, value) in protocol_params:
            elem = root.find(f'.//{name}')
            elem.text = str(value)
        # Set dirichlet conditions
        conditions = protocol.get_conditions()
        dirichlet_elem = root.find('.//Dirichlet_options')
        for (name, value) in conditions:
            boundary = dirichlet_elem.find(f"./boundary_value[@ID='{name}']")
            boundary.text = str(value)
        # number_of_cells DEVE restare 0: in custom.cpp (setup_tissue) governa un
        # ciclo che piazza quel numero di cellule a caso UNIFORMEMENTE SU TUTTO
        # IL DOMINIO, e solo dopo carica il cells.csv. Impostandolo a n_cells si
        # otteneva il doppio delle cellule, meta' dalla geometria campionata e
        # meta' rumore uniforme -- verificato: 24 posizioni condivise su 48 fra
        # due repliche, il resto diverso perche' dipende dal random_seed di
        # PhysiCell, cioe' dall'indice di replica. La popolazione iniziale deve
        # dipendere solo da InitialPosition, cioe' dalla ricetta della condizione
        # iniziale che rilasciamo in initial_conditions.json.
        root.find('.//number_of_cells').text = "0"
        # Difesa in profondita' oltre al clamp in initial_positions.py: se
        # per qualunque motivo (nuove modalita' future, geometrie limite)
        # cells.csv finisce comunque con 0 righe, disabilita il loader CSV
        # invece di lasciare <cell_positions enabled="true"> con un file
        # vuoto -- PhysiCell va in segfault caricando un CSV di posizioni
        # cellulari senza righe.
        if n_cells == 0:
            cell_positions_elem = root.find('.//cell_positions')
            if cell_positions_elem is not None:
                cell_positions_elem.set('enabled', 'false')
    # Update domain size (assume square domain centered at 0)
    half_size = int(sim_params.domain_size)
    root.find('.//x_min').text = str(-half_size)
    root.find('.//x_max').text = str(half_size)
    root.find('.//y_min').text = str(-half_size)
    root.find('.//y_max').text = str(half_size)
    # Update max_time
    root.find('.//max_time').text = str(int(sim_params.max_time))
    # Update time steps
    root.find('.//dt_diffusion').text = str(sim_params.dt_diffusion)
    root.find('.//dt_mechanics').text = str(sim_params.dt_mechanics)
    root.find('.//dt_phenotype').text = str(sim_params.dt_phenotype)
    # Update number of threads
    root.find('.//omp_num_threads').text = str(int(sim_params.num_threads))
    # Update diffusion coefficient
    root.find('.//diffusion_coefficient').text = str(sim_params.diffusion_coefficient)
    # Update motility speed
    root.find('.//motility/speed').text = str(sim_params.speed)
    # Update intracellular_dt
    root.find('.//intracellular_dt').text = str(int(sim_params.intracellular_dt))
    # Update scaling (minuti fisici per 1 unita' di tempo MaBoSS)
    root.find('.//scaling').text = str(sim_params.scaling)
    # Update save interval
    root.find('.//save/full_data/interval').text = str(sim_params.save_interval)
    # Update random seed (replica stocastica)
    root.find('.//random_seed').text = str(int(random_seed))
    # Interruttori del clustering (spec simulator-coupling/run-controls). Un template
    # che non li ha (precedente a clustering-live-counts-early-stop) va bene solo se
    # restano spenti: per main.cpp un interruttore assente vale spento.
    for name in ("write_live_counts", "stop_on_extinction", "cell_cap_live_only"):
        value = bool(getattr(sim_params, name, False))
        node = root.find('.//user_parameters/' + name)
        if node is None:
            if value:
                raise RuntimeError(f"{name} is on but the XML template has no <{name}>: redeploy config_template")
            continue
        node.text = "true" if value else "false"
    # Tetto di cellule (change offline-dataset-failures-cell-cap): scritto solo se dato.
    write_cell_cap(root, getattr(sim_params, "max_live_cells", None))


def write_cell_cap(root, max_live_cells):
    """user_parameters/max_live_cells, se dato. Un template senza il nodo con un tetto
    richiesto e' un errore: main.cpp userebbe 3500 in silenzio."""
    if max_live_cells is None:
        return
    node = root.find('.//user_parameters/max_live_cells')
    if node is None:
        raise RuntimeError("max_live_cells is set but the XML template has no <max_live_cells>: "
                           "redeploy config_template")
    node.text = str(int(max_live_cells))


# I due container non hanno lo stesso layout, e physiboss.py li deve distinguere.
#
#   singularity/container.def (locale):  PhysiCell in /bin/PhysiCell,
#       config e output bind-montati su /virtualconfig e /virtualoutput.
#   hpc_setup_helper/remote_container.def (HPC): PhysiCell in /opt/PhysiCell,
#       config e output sono symlink dentro /mounted, cioe' la job dir montata
#       a run time da run_isolated_simulation.
#
# Nel container HPC /opt/PhysiCell/config punta a una directory che al momento
# della preparazione del job NON esiste ancora, quindi non puo' fare da
# template per prepare_isolated_job: serve una copia separata del config, il
# cui percorso arriva da PHYSIBENCH_CONFIG_TEMPLATE (esportato dagli script
# sbatch) o, per le immagini costruite dopo questo fix, da /opt.
# La sua esistenza e' anche cio' che distingue i due container.
PHYSIBENCH_CONFIG_TEMPLATE = (os.environ.get("PHYSIBENCH_CONFIG_TEMPLATE")
                               or "/opt/physibench_config_template")
IS_HPC_CONTAINER = os.path.isdir(PHYSIBENCH_CONFIG_TEMPLATE)


class LocalPhysiboss:

    NETWORK_BASE_NAME = "cellfate"
    BIN_NAME = "project"

    PHYSICELL_PATH = "../bin/physiboss/PhysiCell/"
    CONFIG_PATH = os.path.join(PHYSICELL_PATH, "config")
    NETWORK_PATH = os.path.join(CONFIG_PATH, "simple_tnf", "boolean_network")
    SIMPLE_TNF_PATH = os.path.join(CONFIG_PATH, "simple_tnf")
    OUTPUT_DIR = os.path.join(PHYSICELL_PATH, "output")

    if IS_HPC_CONTAINER:
        CONFIG_PATH = PHYSIBENCH_CONFIG_TEMPLATE
        NETWORK_PATH = os.path.join(PHYSIBENCH_CONFIG_TEMPLATE, "simple_tnf", "boolean_network")
        SIMPLE_TNF_PATH = os.path.join(PHYSIBENCH_CONFIG_TEMPLATE, "simple_tnf")
        PHYSICELL_PATH = "/opt/PhysiCell"
        OUTPUT_DIR = "/mounted/output"
    elif is_singularity():
        NETWORK_PATH = "/virtualconfig/simple_tnf/boolean_network"
        CONFIG_PATH = "/virtualconfig"
        # Va sovrascritto insieme agli altri: calcolato una volta sola sopra
        # resterebbe il path relativo dell'host, e dentro il container la
        # scrittura del cells.csv finirebbe fuori da /virtualconfig -- senza
        # errore, sulle macchine dove quel path esiste.
        SIMPLE_TNF_PATH = "/virtualconfig/simple_tnf"
        PHYSICELL_PATH = "/bin/PhysiCell"
        OUTPUT_DIR = "/virtualoutput"

    @staticmethod
    def run_local(model: ModelParameters, protocol: Protocols, sim_params: SimulationParameters, pool_path: str,
                   random_seed: int = 0):
        if (protocol is not None):
            protocol.test()
        #Set new boolean network files
        base_path = f"{pool_path}/{model.boolean_family}/{model.boolean_model}"
        _prepare_boolean_network_files(
            LocalPhysiboss.NETWORK_PATH, LocalPhysiboss.NETWORK_BASE_NAME,
            f"{base_path}.cfg", f"{base_path}.bnd",
        )

        #Set initial positions
        initial_position_cells = protocol.initial_positions.get_cells()
        if (protocol is not None):
            # <config>/simple_tnf/cells.csv, lo stesso path usato da
            # prepare_isolated_job e da data_extraction_physiboss: e' li' che
            # PhysiCell lo cerca. Prima veniva scritto in boolean_network/,
            # una cartella piu' in basso, dove non lo legge nessuno.
            cells_path = f"{LocalPhysiboss.SIMPLE_TNF_PATH}/cells.csv"
            with open(cells_path, 'w') as f:
                f.write("x,y,z,type\n")
                for cell in initial_position_cells:
                    f.write(f"{cell[0]},{cell[1]},{cell[2]},{cell[3]}\n")

        #Update the XML configuration file
        tree = ET.parse(f"{LocalPhysiboss.CONFIG_PATH}/PhysiCell_settings.xml")
        root = tree.getroot()
        _apply_xml_settings(root, model, protocol, sim_params, len(initial_position_cells), random_seed=random_seed)
        tree.write(f"{LocalPhysiboss.CONFIG_PATH}/PhysiCell_settings.xml", encoding='utf-8', xml_declaration=True)
        # Clean up local job directory
        run_command(f"rm -rf output/*", path=LocalPhysiboss.PHYSICELL_PATH)
        # Run the simulation
        run_command(f"./{LocalPhysiboss.BIN_NAME}", path=LocalPhysiboss.PHYSICELL_PATH)
        return LocalPhysiboss.OUTPUT_DIR

    @staticmethod
    def prepare_isolated_job(job_dir: str, model: ModelParameters, protocol: Protocols,
                              sim_params: SimulationParameters, pool_path: str,
                              random_seed: int = 0) -> str:
        """
        Come run_local, ma scrive config/network/XML DENTRO job_dir invece
        che nel CONFIG_PATH/NETWORK_PATH condivisi -- usato dal backend
        local-pool (local_pool_backend.py), dove piu' worker preparano ed
        eseguono simulazioni in parallelo e non possono condividere stato
        mutabile. Copia LocalPhysiboss.CONFIG_PATH come template di sola
        lettura (non viene mai scritto qui), poi edita solo la copia
        isolata. Ritorna job_dir stesso (contiene config/ e output/), pronto
        per essere bind-montato su /mounted da
        local_pool_backend.run_isolated_simulation.
        """
        if (protocol is not None):
            protocol.test()

        # La job dir la crea questa funzione, non il chiamante: run_protocols_pool
        # faceva makedirs per conto suo, il worker sull'HPC no, e il "cp -r" del
        # template finiva su un percorso inesistente. Il contratto della funzione
        # e' "prepara QUESTA job dir", quindi la creazione sta qui.
        os.makedirs(job_dir, exist_ok=True)
        config_dir = os.path.join(job_dir, "config")
        run_command(f"rm -rf {config_dir}")
        run_command(f"cp -r {LocalPhysiboss.CONFIG_PATH} {config_dir}")

        network_path = os.path.join(config_dir, "simple_tnf", "boolean_network")
        base_path = f"{pool_path}/{model.boolean_family}/{model.boolean_model}"
        _prepare_boolean_network_files(
            network_path, LocalPhysiboss.NETWORK_BASE_NAME,
            f"{base_path}.cfg", f"{base_path}.bnd",
        )

        initial_position_cells = protocol.initial_positions.get_cells() if protocol is not None else []
        if protocol is not None:
            cells_path = os.path.join(config_dir, "simple_tnf", "cells.csv")
            with open(cells_path, 'w') as f:
                f.write("x,y,z,type\n")
                for cell in initial_position_cells:
                    f.write(f"{cell[0]},{cell[1]},{cell[2]},{cell[3]}\n")

        xml_path = os.path.join(config_dir, "PhysiCell_settings.xml")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        _apply_xml_settings(root, model, protocol, sim_params, len(initial_position_cells), random_seed=random_seed)
        tree.write(xml_path, encoding='utf-8', xml_declaration=True)

        run_command(f"mkdir -p {os.path.join(job_dir, 'output')}")
        return job_dir


def _default_project_bin() -> str:
    return os.path.abspath(os.path.join(LocalPhysiboss.PHYSICELL_PATH, LocalPhysiboss.BIN_NAME))


def run_protocols_pool(model: ModelParameters, protocols, sim_params: SimulationParameters, pool_path: str,
                        process_fn, workers=None, project_bin: str = None, max_retries: int = 0) -> None:
    """
    Esegue una lista di protocolli IN PARALLELO (pool locale nativo, nessun
    container/SSH -- un worker thread per job dir isolata, esecuzione
    diretta del binario PhysiCell/PhysiBoSS gia' compilato, stile
    tubulomodel/local-pool ma senza passare da apptainer), invece che uno
    alla volta con LocalPhysiboss.run_local. Comportamento di DEFAULT (non
    un'opzione): sostituisce il ciclo sequenziale che era il collo di
    bottiglia piu' lento della pipeline locale (i 48 protocolli di test
    online, ripetuti per ogni candidato mutato negli stadi vecchi, oggi
    rimossi, base_pool/pool).

    process_fn(index, output_dir_or_None) e' chiamata una volta per
    protocollo, con l'indice ORIGINALE in `protocols` (non l'ordine di
    completamento) e la job dir isolata (con output/ dentro) se la
    simulazione e' andata a buon fine, altrimenti None dopo max_retries+1
    tentativi. La job dir resta leggibile SOLO dentro process_fn: viene
    ripulita subito dopo (chiamare qui alive_cells()/altre letture, non
    salvare il path per dopo).
    """
    project_bin = project_bin or _default_project_bin()
    workers = _lpb.compute_workers(omp_threads=1, workers_arg=workers)
    # Forza 1 thread OpenMP/simulazione: N worker x 1 thread, non pochi
    # worker x 3 thread (stessa scelta di local_pool_backend.py, gia'
    # verificata empiricamente per tubulomodel).
    sim_params_1t = dataclasses.replace(sim_params, num_threads=1)

    tmp_root = tempfile.mkdtemp(prefix="physiboss_protocols_pool_")

    def _run_one(index, protocol):
        last_reason = None
        for attempt in range(max_retries + 1):
            job_dir = os.path.join(tmp_root, f"protocol_{index}_a{attempt}")
            try:
                os.makedirs(job_dir, exist_ok=True)
                LocalPhysiboss.prepare_isolated_job(job_dir, model, protocol, sim_params_1t, pool_path, random_seed=index)
                if _lpb.run_isolated_simulation_native(job_dir, project_bin):
                    # LocalPhysiboss.run_local ritorna LocalPhysiboss.OUTPUT_DIR
                    # (la sottocartella "output", non la job dir radice) --
                    # process_fn (alive_cells() negli stadi vecchi base_pool/
                    # pool) si aspetta esattamente
                    # quel path per leggere i risultati MultiCellDS. Tornare
                    # job_dir invece della sua sottocartella "output" faceva
                    # fallire *ogni* protocollo con FileNotFoundError dentro
                    # alive_cells(), scambiato per un fallimento della
                    # simulazione (root cause del bug "tutti i 48 protocolli
                    # falliscono sempre", trovato con il debug del 2026-08-14).
                    return index, os.path.join(job_dir, "output")
                err_path = os.path.join(job_dir, "finished.err")
                stderr_path = os.path.join(job_dir, "native_stderr.log")
                reason = open(err_path).read() if os.path.isfile(err_path) else "(no finished.err)"
                tail = open(stderr_path).read()[-500:] if os.path.isfile(stderr_path) else "(no native_stderr.log)"
                last_reason = f"{reason.strip()} | stderr tail: {tail.strip()}"
            except Exception as e:
                last_reason = f"exception in prepare/run: {e}"
        print(f"[run_protocols_pool] protocol {index} failed after {max_retries + 1} attempt(s): {last_reason}")
        return index, None

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, i, p) for i, p in enumerate(protocols)]
            for fut in concurrent.futures.as_completed(futures):
                index, job_dir = fut.result()
                process_fn(index, job_dir)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


class RemotePhysiboss:
    def __init__(
        self,
        boolean_model_pool: str,
        remote_hpc_results_path: str,
        remote_hpc_failed_path: str,
        hpc_temp_path: str,
        hpc_login: str,
        hpc_script_name: str
    ):
        self.BOOLEAN_MODEL_POOL = boolean_model_pool
        self.PHYSIBOSS_PATH = LocalPhysiboss.PHYSICELL_PATH
        self.CONFIG_PATH = LocalPhysiboss.CONFIG_PATH
        self.NETWORK_PATH = LocalPhysiboss.NETWORK_PATH
        self.BOOLEAN_NAME = LocalPhysiboss.NETWORK_BASE_NAME
        self.REMOTE_HPC_RESULTS_PATH = remote_hpc_results_path
        self.REMOTE_HPC_FAILED_PATH = remote_hpc_failed_path
        self.HPC_TEMP_PATH = hpc_temp_path
        self.HPC_LOGIN = hpc_login
        self.HPC_SCRIPT_NAME = hpc_script_name

    def get_job_list(self):
        try:
            # Execute SSH command
            result = subprocess.run(
                ["ssh"] + SSH_MULTIPLEX_ARGS + [self.HPC_LOGIN, "ls -1", self.REMOTE_HPC_RESULTS_PATH],
                capture_output=True,
                text=True,
                check=True
            )

            # Parse output into list of filenames
            filenames = result.stdout.strip().split('\n')

            # Filter out empty strings if any
            filenames = [f for f in filenames if f.strip()]
            return set(filenames)

        except subprocess.CalledProcessError as e:
            print(f"SSH command (get job list) failed with return code {e.returncode}")
            print(f"Error: {e.stderr}")
            return set()
        except Exception as e:
            print(f"An error occurred: {e}")
            return []

    def retrieve_all_remote_jobs(self, local_output_path: str, delete_after_retrieval=False):
        try:
            jobs = self.get_job_list()
            print(f"Retrieving {len(jobs)} jobs from the HPC server...")
            system_command = f"scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} -r  {self.HPC_LOGIN}:{self.REMOTE_HPC_RESULTS_PATH}/* {local_output_path}"
            run_command(system_command)
        except Exception as e:
            print("Error retrieving job list from the HPC:", e)

    def get_failed_job_list(self):
        try:
            # Execute SSH command
            result = subprocess.run(
                ["ssh", self.HPC_LOGIN, "ls -1", self.REMOTE_HPC_FAILED_PATH],
                capture_output=True,
                text=True,
                check=True
            )

            # Parse output into list of filenames
            filenames = result.stdout.strip().split('\n')

            # Filter out empty strings if any
            filenames = [f for f in filenames if f.strip()]
            return set(filenames)

        except subprocess.CalledProcessError as e:
            print(f"SSH command (failed job list) failed with return code {e.returncode}")
            print(f"Error: {e.stderr}")
            return set()
        except Exception as e:
            print(f"An error occurred: {e}")
            return []

    def run_remote_with_polling(
        self,
        model: ModelParameters,
        protocol: Protocols,
        job_name: str,
        sim_params: SimulationParameters,
        local_output_path: str,
        POLLING_ATTEMPTS: int,
        POLLING_INTERVAL_SECONDS: int,
        PHYSIBOSS_DIR_LOCK=None,
        random_seed: int = 0,
    ):

        try:
            self.run_remote_and_not_fetch(
                model, protocol, job_name, sim_params, PHYSIBOSS_DIR_LOCK, random_seed=random_seed
            )
        except Exception as e:
            print("Error submitting job to HPC - ", job_name, ":", e)
            traceback.print_exc()
            return None
        try:
            # Polling to retrieve the result
            for _ in range(POLLING_ATTEMPTS):
                time.sleep(POLLING_INTERVAL_SECONDS)
                jobs = self.get_job_list()

                # Check if job completed successfully
                if job_name in jobs:
                    try:
                        remote_hpc_job = os.path.join(self.REMOTE_HPC_RESULTS_PATH, job_name, "output")
                        local_job = os.path.join(local_output_path, job_name)
                        system_command = f"scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} -r  {self.HPC_LOGIN}:{remote_hpc_job} {local_job}"
                        run_command(system_command)
                        return local_job

                    except Exception as e:
                        print("Error retrieving job from the HPC - ", job_name, ":", e)
                        return None

                    finally:
                        try:
                            run_command(f"ssh {self.HPC_LOGIN} {SSH_MULTIPLEX_ARGS_STRINGIFIED} rm -rf {os.path.join(self.REMOTE_HPC_RESULTS_PATH, job_name)}")
                        except Exception as e:
                            print("Cannot clean up job files for", job_name)

                # Check if job failed
                failed_jobs = self.get_failed_job_list()
                if job_name in failed_jobs:
                    print("Error running the job from the HPC - ", job_name, "Job has been left in failed_jobs.")
                    return None

            print(f"Job {job_name} did not complete within the polling time. Giving up and freeing the subprocess.")
            return None
        except Exception as e:
            print("Error submitting job", job_name, ":", e)
            traceback.print_exc()
            return None


    def run_remote_and_not_fetch(
        self,
        model: ModelParameters,
        protocol: Protocols,
        job_name: str,
        sim_params: SimulationParameters,
        LOCK,
        random_seed: int = 0,
    ):

        safe_lock = LOCK or nullcontext()

        with safe_lock:
            #Set new boolean network files
            base_path = f"{self.BOOLEAN_MODEL_POOL}/{model.boolean_family}/{model.boolean_model}"
            _prepare_boolean_network_files(
                self.NETWORK_PATH, self.BOOLEAN_NAME,
                f"{base_path}.cfg", f"{base_path}.bnd",
            )

            #Set initial positions
            initial_position_cells = protocol.initial_positions.get_cells()
            if (protocol is not None):
                cells_path = f"{self.CONFIG_PATH}/simple_tnf/cells.csv"
                with open(cells_path, 'w') as f:
                    f.write("x,y,z,type\n")
                    for cell in initial_position_cells:
                        f.write(f"{cell[0]},{cell[1]},{cell[2]},{cell[3]}\n")

            #Update the XML configuration file
            tree = ET.parse(f"{self.CONFIG_PATH}/PhysiCell_settings.xml")
            root = tree.getroot()
            _apply_xml_settings(root, model, protocol, sim_params, len(initial_position_cells), random_seed=random_seed)
            tree.write(f"{self.CONFIG_PATH}/PhysiCell_settings.xml", encoding='utf-8', xml_declaration=True)

            # Prepare the job directory that will be sent to the HPC server
            run_command(f"mkdir {job_name}")
            run_command(f"cp -r {self.CONFIG_PATH} {job_name}/")
            if os.path.exists(f"{job_name}/virtualconfig"):
                run_command(f"mv {job_name}/virtualconfig {job_name}/config")
            run_command(f"mkdir {job_name}/output")

        # Send the job to the HPC server and run it
        run_command(f"echo $PWD && scp {SSH_MULTIPLEX_ARGS_STRINGIFIED} -r {job_name} {self.HPC_LOGIN}:{self.HPC_TEMP_PATH}")
        run_command(f"ssh {self.HPC_LOGIN} {SSH_MULTIPLEX_ARGS_STRINGIFIED} sbatch {self.HPC_SCRIPT_NAME} {job_name}")

        # Clean up local job directory
        run_command(f"rm -rf {job_name}")
