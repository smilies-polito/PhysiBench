# physiboss.py
import os
import time
from dataclasses import dataclass
import subprocess
import xml.etree.ElementTree as ET
from typing import Tuple, List, Optional

from initial_positions import InitialPosition

PRJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def is_singularity():
    """Check if running inside a Singularity container"""
    return 'SINGULARITY_CONTAINER' in os.environ or \
           'SINGULARITY_NAME' in os.environ

# ssh/scp options to avoid interactive prompts and host key issues
SSH_OPTS = "-o BatchMode=yes -o StrictHostKeyChecking=accept-new"

def _ssh(cmd: str, remote_user: str, remote_host: str) -> int:
    """Run a command on the remote HPC via ssh with safe options."""
    return os.system(f"ssh {SSH_OPTS} {remote_user}@{remote_host} '{cmd}'")

def _scp(local: str, remote_subdir: str, remote_user: str, remote_host: str, remote_base: str) -> int:
    """Copy a local path to HPC REMOTE_BASE/remote_subdir via scp with safe options."""
    return os.system(
        f"scp -r {SSH_OPTS} {local} {remote_user}@{remote_host}:{remote_base}/{remote_subdir}"
    )

@dataclass
class SimParams:
    max_time: int
    domain_size: int
    dt_diffusion: float
    dt_mechanics: float
    dt_phenotype: float
    diffusion_coefficient: float
    speed: float
    intracellular_dt: float
    scaling: float  # minuti fisici per 1 unita' di tempo MaBoSS
    num_threads: int = 3
    save_time: int = 60  # used by Physiboss to write XML -- NON leggere qui il default a SAVE_TIME
    # (il global viene risolto al momento dell'IMPORT del modulo, quando SAVE_TIME e' ancora
    # None: passare sempre save_time=SAVE_TIME esplicitamente).
    # Tetto di cellule (change offline-dataset-failures-cell-cap): come l'offline, sulle
    # sole vive e al valore del config (20000). None = non scritto (3500 del template).
    cell_cap_live_only: bool = False
    max_live_cells: Optional[int] = None


@dataclass
class ModelParameters:
    boolean_family: str
    boolean_model: str
    def test(self):
        bnd = f"{PRJ_ROOT}/protocols/v1/pool/{self.boolean_family}/{self.boolean_model}.bnd"
        cfg = f"{PRJ_ROOT}/protocols/v1/pool/{self.boolean_family}/{self.boolean_model}.cfg"
        if not (os.path.exists(bnd) and os.path.exists(cfg)):
            raise ValueError(f"Model {self.boolean_family}/{self.boolean_model} does not exist.")

    def get_XML_parameters(self) -> List[Tuple[str, float]]:
        # se servono parametri globali del modello, aggiungili qui
        return []

@dataclass
class Protocols:
    # *** ASSOLUTI, NIENTE NORMALIZZAZIONE ***: minuti gia' convertiti dalle frazioni della
    # griglia con stimulation_minutes (data_extraction_hpc._row_minutes, change unify-context-ranges)
    treatment_duration: float  # minuti
    treatment_period: float    # minuti
    xmin: float                # 0..10
    xmax: float                # 0..10
    ymin: float                # 0..10
    ymax: float                # 0..10
    initial_positions: InitialPosition

    def get_XML_parameters(self) -> List[Tuple[str, float]]:
        # scrivi i valori direttamente (assoluti)
        return [
            ("treatment_duration", self.treatment_duration),
            ("treatment_period", self.treatment_period),
        ]

    def get_conditions(self) -> List[Tuple[str, float]]:
        return [
            ("xmin", self.xmin),
            ("xmax", self.xmax),
            ("ymin", self.ymin),
            ("ymax", self.ymax),
        ]

def _prepare_boolean_network_files(network_path: str, boolean_base_name: str, cfg_file: str, bnd_file: str) -> None:
    """
    Pulisce network_path e vi copia cfg_file/bnd_file rinominati come
    {boolean_base_name}.cfg/.bnd, applicando il rename dei nodi richiesto
    dal progetto. Estratta da Physiboss._prepare_boolean_files cosi' e'
    riusabile anche da prepare_isolated_job (backend local-pool), che
    scrive dentro una job dir isolata invece che nel NETWORK_PATH condiviso.
    """
    os.system("rm -rf " + network_path)
    os.system(f"mkdir -p {network_path}")
    os.system(f"cp {cfg_file} {network_path}/{boolean_base_name}.cfg")
    os.system(f"cp {bnd_file} {network_path}/{boolean_base_name}.bnd")
    # Nessun rename dei nodi: il mapping XML usa i nomi generici (input_sub, ...).


def _apply_xml_settings(root, model: ModelParameters, protocol: Protocols, sim_params, n_cells: int,
                         random_seed: int = 0) -> None:
    """
    Funzione pura estratta da Physiboss._prepare_local_config (era inline
    li') cosi' la logica "cosa scrivere nell'XML" e' scritta una sola volta
    e condivisa anche da prepare_isolated_job (backend local-pool).

    max_time, i tre dt, intracellular_dt, scaling e save_time vengono presi da
    sim_params (SimParams). I campi condivisi con le altre fasi sono copiati da
    SimulationParameters.get_defaults() in data_extraction_hpc.extraction_sim_params()
    (change diffusion-dt-1-threshold-20). In passato le due pipeline avevano
    tempi diversi (4030 min qui, 1700 in sampling), poi SimParams e' rimasta a
    dt 0.256 e intracellular_dt/scaling 10/10 dopo il passaggio delle altre
    fasi a 120/1: ora c'e' una sola definizione.

    random_seed (R3.5.a rebuttal, reviewer 3): il template XML ha
    random_seed=0 hardcoded per ogni simulazione -- a parita' di
    configurazione, PhysiCell e' deterministico, quindi ripetere la stessa
    combo con lo stesso seed darebbe risultati identici. Le r repliche
    stocastiche per contesto (vedi submit_one/run_for_one_model in
    data_extraction_hpc.py) devono usare seed DIVERSI per ottenere
    realizzazioni stocastiche effettivamente diverse dello stesso contesto.
    """
    # PhysiCell legge random_seed come int (pugixml as_int satura a 2^31 - 1,
    # BioFVM/pugixml.cpp:4411): un seed fuori range farebbe girare piu' repliche con
    # lo stesso seed senza avvisare (bug della run di clustering del 2026-11-07).
    if isinstance(random_seed, bool) or int(random_seed) != random_seed \
            or not 0 <= int(random_seed) <= 2 ** 31 - 1:
        raise ValueError(f"random_seed {random_seed!r} outside [0, 2147483647]")
    # model-level params (se ce ne sono)
    for (name, value) in model.get_XML_parameters():
        elem = root.find(f'.//{name}')
        if elem is not None:
            elem.text = str(value)

    # protocol-level params ASSOLUTI
    if protocol is not None:
        for (name, value) in protocol.get_XML_parameters():
            elem = root.find(f'.//{name}')
            if elem is not None:
                elem.text = str(value)

        # Dirichlet conditions
        dirichlet_elem = root.find('.//Dirichlet_options')
        if dirichlet_elem is not None:
            for (name, value) in protocol.get_conditions():
                boundary = dirichlet_elem.find(f"./boundary_value[@ID='{name}']")
                if boundary is not None:
                    boundary.text = str(value)

    # dominio e run-time settings
    half_size = int(sim_params.domain_size)
    root.find('.//x_min').text = str(-half_size)
    root.find('.//x_max').text = str(half_size)
    root.find('.//y_min').text = str(-half_size)
    root.find('.//y_max').text = str(half_size)
    root.find('.//max_time').text = str(int(sim_params.max_time))
    root.find('.//dt_diffusion').text = str(sim_params.dt_diffusion)
    root.find('.//dt_mechanics').text = str(sim_params.dt_mechanics)
    root.find('.//dt_phenotype').text = str(sim_params.dt_phenotype)
    root.find('.//omp_num_threads').text = str(int(sim_params.num_threads))
    root.find('.//diffusion_coefficient').text = str(sim_params.diffusion_coefficient)
    root.find('.//motility/speed').text = str(sim_params.speed)
    root.find('.//intracellular_dt').text = str(int(sim_params.intracellular_dt))
    root.find('.//scaling').text = str(sim_params.scaling)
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
    root.find('.//random_seed').text = str(int(random_seed))

    # save interval (eventuale override esplicito da sim_params.save_time)
    interval_node = root.find('.//save/full_data/interval')
    if interval_node is None:
        interval_node = root.find('.//full_data/interval')
    if interval_node is not None and getattr(sim_params, "save_time", None) is not None:
        interval_node.text = str(sim_params.save_time)

    # Tetto di cellule, come physiboss.py per l'offline (stesso XML, stessa simulazione:
    # lo richiede il test di riuso). Template senza i nodi + valore richiesto = errore.
    if getattr(sim_params, "cell_cap_live_only", False):
        node = root.find('.//user_parameters/cell_cap_live_only')
        if node is None:
            raise RuntimeError("cell_cap_live_only is on but the XML template has no <cell_cap_live_only>: "
                               "redeploy config_template")
        node.text = "true"
    max_live_cells = getattr(sim_params, "max_live_cells", None)
    if max_live_cells is not None:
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


class Physiboss:
    PHYSIBOSS_PATH = "../bin/physiboss/PhysiCell/"
    CONFIG_PATH = os.path.join(PHYSIBOSS_PATH, "config")
    NETWORK_PATH = os.path.join(CONFIG_PATH, "simple_tnf", "boolean_network")
    BIN_NAME = "project"
    BOOLEAN_NAME = "cellfate"
    OUTPUT_DIR = os.path.join(PHYSIBOSS_PATH, "output")

    if IS_HPC_CONTAINER:
        CONFIG_PATH = PHYSIBENCH_CONFIG_TEMPLATE
        NETWORK_PATH = os.path.join(PHYSIBENCH_CONFIG_TEMPLATE, "simple_tnf", "boolean_network")
        PHYSIBOSS_PATH = "/opt/PhysiCell"
        OUTPUT_DIR = "/mounted/output"
    elif is_singularity():
        NETWORK_PATH = "/virtualconfig/simple_tnf/boolean_network"
        CONFIG_PATH = "/virtualconfig"
        PHYSIBOSS_PATH = "/bin/PhysiCell"
        OUTPUT_DIR = "/virtualoutput"
    

    @staticmethod
    def _prepare_boolean_files(model: ModelParameters, pool_dir) -> None:
        base_path = f"{pool_dir}/{model.boolean_family}/{model.boolean_model}"
        _prepare_boolean_network_files(
            Physiboss.NETWORK_PATH, Physiboss.BOOLEAN_NAME,
            f"{base_path}.cfg", f"{base_path}.bnd",
        )

    @staticmethod
    def _write_initial_positions(protocol: Protocols) -> int:
        initial_position_cells = protocol.initial_positions.get_cells()
        cells_path = f"{Physiboss.CONFIG_PATH}/simple_tnf/cells.csv"
        os.makedirs(os.path.dirname(cells_path), exist_ok=True)
        with open(cells_path, 'w') as f:
            f.write("x,y,z,type\n")
            for cell in initial_position_cells:
                f.write(f"{cell[0]},{cell[1]},{cell[2]},{cell[3]}\n")
        return len(initial_position_cells)

    @staticmethod
    def _prepare_local_config(model: ModelParameters, protocol: Protocols, job_name: str, sim_params, base_path,
                               random_seed: int = 0) -> None:
        """
        Prepara la cartella locale del job:
        - aggiorna boolean network
        - scrive positions
        - aggiorna XML con parametri del modello/protocollo
        - setta dominio, max_time, dts, omp, diffusion, motility, intracellular_dt
        - setta save_time (interval)
        - copia config/ nel job folder
        """

        # Boolean network
        Physiboss._prepare_boolean_files(model, base_path)

        # Initial positions
        n_cells = Physiboss._write_initial_positions(protocol)

        # Update the XML configuration file
        tree = ET.parse(f"{Physiboss.CONFIG_PATH}/PhysiCell_settings.xml")
        root = tree.getroot()
        _apply_xml_settings(root, model, protocol, sim_params, n_cells, random_seed=random_seed)
        tree.write(f"{Physiboss.CONFIG_PATH}/PhysiCell_settings.xml", encoding='utf-8', xml_declaration=True)

        # prepara cartella job
        os.system(f"rm -rf {job_name}")
        os.system(f"mkdir {job_name}")
        os.system(f"cp -r {Physiboss.CONFIG_PATH} {job_name}/")
        if (is_singularity()):
            os.system(f"mv {job_name}/virtualconfig {job_name}/config")
        os.system(f"mkdir {job_name}/output")

    @staticmethod
    def prepare_isolated_job(job_dir: str, model: ModelParameters, protocol: Protocols, sim_params, base_path: str,
                              random_seed: int = 0) -> str:
        """
        Come _prepare_local_config, ma scrive config/network/XML DENTRO
        job_dir invece che nel CONFIG_PATH condiviso -- usato dal backend
        local-pool (local_pool_backend.py), dove piu' worker preparano ed
        eseguono simulazioni in parallelo e non possono condividere stato
        mutabile. Copia Physiboss.CONFIG_PATH come template di sola
        lettura (non viene mai scritto qui), poi edita solo la copia
        isolata. Ritorna job_dir stesso (contiene config/ e output/), pronto
        per essere bind-montato su /mounted da
        local_pool_backend.run_isolated_simulation.
        """
        # La job dir la crea questa funzione, non il chiamante: run_protocols_pool
        # faceva makedirs per conto suo, il worker sull'HPC no, e il "cp -r" del
        # template finiva su un percorso inesistente. Il contratto della funzione
        # e' "prepara QUESTA job dir", quindi la creazione sta qui.
        os.makedirs(job_dir, exist_ok=True)
        config_dir = os.path.join(job_dir, "config")
        os.system(f"rm -rf {config_dir}")
        os.system(f"cp -r {Physiboss.CONFIG_PATH} {config_dir}")

        network_path = os.path.join(config_dir, "simple_tnf", "boolean_network")
        cfg_file = f"{base_path}.cfg"
        bnd_file = f"{base_path}.bnd"
        _prepare_boolean_network_files(network_path, Physiboss.BOOLEAN_NAME, cfg_file, bnd_file)

        cells_path = os.path.join(config_dir, "simple_tnf", "cells.csv")
        os.makedirs(os.path.dirname(cells_path), exist_ok=True)
        initial_position_cells = protocol.initial_positions.get_cells()
        with open(cells_path, 'w') as f:
            f.write("x,y,z,type\n")
            for cell in initial_position_cells:
                f.write(f"{cell[0]},{cell[1]},{cell[2]},{cell[3]}\n")
        n_cells = len(initial_position_cells)

        xml_path = os.path.join(config_dir, "PhysiCell_settings.xml")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        _apply_xml_settings(root, model, protocol, sim_params, n_cells, random_seed=random_seed)
        tree.write(xml_path, encoding='utf-8', xml_declaration=True)

        os.makedirs(os.path.join(job_dir, "output"), exist_ok=True)
        # postprocess.py (invocato da local_pool_backend.run_isolated_simulation_with_postprocess)
        # si aspetta post_json/ gia' esistente, come run_job_data_extraction.sh (mkdir -p "$job_path/post_json").
        os.makedirs(os.path.join(job_dir, "post_json"), exist_ok=True)
        return job_dir

    @staticmethod
    def run_remote_wt_settings(model: ModelParameters, protocol: Protocols, job_name: str, sim_params,
                               remote_user: str, remote_host: str, remote_base: str, run_script: str, base_path,
                               random_seed: int = 0):
        """
        Prepara config in locale (incluso save_time), copia al cluster e sottomette il job.
        """
        Physiboss._prepare_local_config(model, protocol, job_name, sim_params, base_path, random_seed=random_seed)

        # Retry until the job folder is copied successfully.
        while True:
            scp_rc = _scp(job_name, "jobs", remote_user, remote_host, remote_base)
            if scp_rc == 0:
                break
            print(f"⚠️ scp failed for {job_name} (exit={scp_rc}). Retry in 60s...")
            time.sleep(60)

        # Retry until sbatch submission succeeds.
        while True:
            print("Running sbatch...")
            ssh_rc = _ssh(f"sbatch {run_script} {job_name}", remote_user, remote_host)
            if ssh_rc == 0:
                break
            print(f"⚠️ sbatch failed for {job_name} (exit={ssh_rc}). Retry in 60s...")
            time.sleep(60)

        os.system(f"rm -rf {job_name}")

    # --- utility per l’esecuzione locale (opzionale) ---
    @staticmethod
    def run(model: ModelParameters, protocol: Protocols, base_path):
        """
        Run the Physiboss simulation locally (non-HPC).
        """
        Physiboss._prepare_local_config(model, protocol, "local_job", type("S", (), {
            "domain_size": 200,
            "max_time": 5000,
            "dt_diffusion": 0.01,
            "dt_mechanics": 0.1,
            "dt_phenotype": 0.1,
            "num_threads": 4,
            "diffusion_coefficient": 1e-5,
            "speed": 1.0,
            "intracellular_dt": 1,
            "save_time": 30,
        })(), base_path)

        os.chdir(Physiboss.PHYSIBOSS_PATH)
        cleanup = ["make", 'data-cleanup']
        subprocess.run(cleanup, check=True, stdout=subprocess.DEVNULL)
        execute_command = ["./" + Physiboss.BIN_NAME]
        subprocess.run(execute_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        output_folder = Physiboss.OUTPUT_DIR
        return os.path.abspath(output_folder)
