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
    scaling: float  # physical minutes per 1 MaBoSS time unit
    num_threads: int = 3
    save_time: int = 60  # used by Physiboss to write XML -- do NOT read the default from SAVE_TIME here
    # (the global is resolved at module IMPORT time, when SAVE_TIME is still
    # None: always pass save_time=SAVE_TIME explicitly).
    # Cell cap (change offline-dataset-failures-cell-cap): as in the offline, on live
    # cells only and at the config value (20000). None = not written (3500 of the template).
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
        # if global model parameters are needed, add them here
        return []

@dataclass
class Protocols:
    # *** ABSOLUTE, NO NORMALIZATION ***: minutes already converted from the grid fractions
    # with stimulation_minutes (data_extraction_hpc._row_minutes, change unify-context-ranges)
    treatment_duration: float  # minutes
    treatment_period: float    # minutes
    xmin: float                # 0..10
    xmax: float                # 0..10
    ymin: float                # 0..10
    ymax: float                # 0..10
    initial_positions: InitialPosition

    def get_XML_parameters(self) -> List[Tuple[str, float]]:
        # write the values directly (absolute)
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
    Cleans network_path and copies cfg_file/bnd_file into it, renamed as
    {boolean_base_name}.cfg/.bnd, applying the node rename required
    by the project. Extracted from Physiboss._prepare_boolean_files so that it is
    also reusable by prepare_isolated_job (local-pool backend), which
    writes inside an isolated job dir instead of the shared NETWORK_PATH.
    """
    os.system("rm -rf " + network_path)
    os.system(f"mkdir -p {network_path}")
    os.system(f"cp {cfg_file} {network_path}/{boolean_base_name}.cfg")
    os.system(f"cp {bnd_file} {network_path}/{boolean_base_name}.bnd")
    # No node rename: the XML mapping uses the generic names (input_sub, ...).


def _apply_xml_settings(root, model: ModelParameters, protocol: Protocols, sim_params, n_cells: int,
                         random_seed: int = 0) -> None:
    """
    Pure function extracted from Physiboss._prepare_local_config (it was inline
    there) so that the logic "what to write in the XML" is written only once
    and also shared by prepare_isolated_job (local-pool backend).

    max_time, the three dt, intracellular_dt, scaling and save_time are taken from
    sim_params (SimParams). The fields shared with the other phases are copied from
    SimulationParameters.get_defaults() in data_extraction_hpc.extraction_sim_params()
    (change diffusion-dt-1-threshold-20). In the past the two pipelines had
    different times (4030 min here, 1700 in sampling), then SimParams stayed at
    dt 0.256 and intracellular_dt/scaling 10/10 after the other phases moved
    to 120/1: now there is a single definition.

    random_seed (R3.5.a rebuttal, reviewer 3): the XML template has
    random_seed=0 hardcoded for every simulation -- with the same
    configuration, PhysiCell is deterministic, so repeating the same
    combo with the same seed would give identical results. The r stochastic
    replicates per context (see submit_one/run_for_one_model in
    data_extraction_hpc.py) must use DIFFERENT seeds to obtain
    really different stochastic realizations of the same context.
    """
    # PhysiCell reads random_seed as int (pugixml as_int saturates at 2^31 - 1,
    # BioFVM/pugixml.cpp:4411): an out-of-range seed would make several replicates run with
    # the same seed without warning (bug of the clustering run of 2026-11-07).
    if isinstance(random_seed, bool) or int(random_seed) != random_seed \
            or not 0 <= int(random_seed) <= 2 ** 31 - 1:
        raise ValueError(f"random_seed {random_seed!r} outside [0, 2147483647]")
    # model-level params (if there are any)
    for (name, value) in model.get_XML_parameters():
        elem = root.find(f'.//{name}')
        if elem is not None:
            elem.text = str(value)

    # protocol-level params, ABSOLUTE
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

    # domain and run-time settings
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
    # number_of_cells MUST stay 0: in custom.cpp (setup_tissue) it drives a
    # loop that places that number of cells at random UNIFORMLY OVER THE WHOLE
    # DOMAIN, and only afterwards loads cells.csv. Setting it to n_cells
    # gave twice the cells, half from the sampled geometry and
    # half uniform noise -- verified: 24 positions shared out of 48 between
    # two replicates, the rest different because it depends on the random_seed of
    # PhysiCell, i.e. on the replicate index. The initial population must
    # depend only on InitialPosition, i.e. on the recipe of the initial
    # condition that we release in initial_conditions.json.
    root.find('.//number_of_cells').text = "0"
    root.find('.//random_seed').text = str(int(random_seed))

    # save interval (optional explicit override from sim_params.save_time)
    interval_node = root.find('.//save/full_data/interval')
    if interval_node is None:
        interval_node = root.find('.//full_data/interval')
    if interval_node is not None and getattr(sim_params, "save_time", None) is not None:
        interval_node.text = str(sim_params.save_time)

    # Cell cap, as physiboss.py does for the offline (same XML, same simulation:
    # the reuse test requires it). Template without the nodes + requested value = error.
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


# The two containers do not have the same layout, and physiboss.py must tell them apart.
#
#   singularity/container.def (local):  PhysiCell in /bin/PhysiCell,
#       config and output bind-mounted on /virtualconfig and /virtualoutput.
#   hpc_setup_helper/remote_container.def (HPC): PhysiCell in /opt/PhysiCell,
#       config and output are symlinks inside /mounted, i.e. the job dir mounted
#       at run time by run_isolated_simulation.
#
# In the HPC container /opt/PhysiCell/config points to a directory that at the time
# of job preparation does NOT exist yet, so it cannot serve as a
# template for prepare_isolated_job: a separate copy of the config is needed, whose
# path comes from PHYSIBENCH_CONFIG_TEMPLATE (exported by the sbatch
# scripts) or, for images built after this fix, from /opt.
# Its existence is also what tells the two containers apart.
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
        Prepares the local job folder:
        - updates the boolean network
        - writes the positions
        - updates the XML with the model/protocol parameters
        - sets domain, max_time, dts, omp, diffusion, motility, intracellular_dt
        - sets save_time (interval)
        - copies config/ into the job folder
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

        # prepare the job folder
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
        Like _prepare_local_config, but writes config/network/XML INSIDE
        job_dir instead of the shared CONFIG_PATH -- used by the local-pool
        backend (local_pool_backend.py), where several workers prepare and
        run simulations in parallel and cannot share mutable
        state. It copies Physiboss.CONFIG_PATH as a read-only template
        (it is never written here), then edits only the isolated
        copy. Returns job_dir itself (it holds config/ and output/), ready
        to be bind-mounted on /mounted by
        local_pool_backend.run_isolated_simulation.
        """
        # This function creates the job dir, not the caller: run_protocols_pool
        # did its own makedirs, the worker on the HPC did not, and the "cp -r" of the
        # template ended up on a nonexistent path. The contract of the function
        # is "prepare THIS job dir", so the creation lives here.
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
        # postprocess.py (invoked by local_pool_backend.run_isolated_simulation_with_postprocess)
        # expects post_json/ to already exist, come run_job_data_extraction.sh (mkdir -p "$job_path/post_json").
        os.makedirs(os.path.join(job_dir, "post_json"), exist_ok=True)
        return job_dir

    @staticmethod
    def run_remote_wt_settings(model: ModelParameters, protocol: Protocols, job_name: str, sim_params,
                               remote_user: str, remote_host: str, remote_base: str, run_script: str, base_path,
                               random_seed: int = 0):
        """
        Prepares the config locally (including save_time), copies it to the cluster and submits the job.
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

    # --- utility for local execution (optional) ---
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
