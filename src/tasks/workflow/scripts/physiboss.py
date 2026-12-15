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
    Cleans network_path and copies cfg_file/bnd_file into it, renamed as
    {boolean_base_name}.cfg/.bnd, without touching their content: the mapping in
    PhysiCell_settings.xml uses the generic interface names directly
    (input_sub, Survival, Apoptosis, NonACD). It used to do
    "TNF"->"TNFOLD" and "input_sub"->"TNF" here, to fit a mapping that
    pointed to the TNF node. Shared by LocalPhysiboss, RemotePhysiboss and the
    local-pool backend.
    """
    run_command("rm -rf " + network_path)
    run_command(f"mkdir -p {network_path}")
    run_command(f"cp {cfg_file} {network_path}/{boolean_base_name}.cfg")
    run_command(f"cp {bnd_file} {network_path}/{boolean_base_name}.bnd")


def _apply_xml_settings(root, model: ModelParameters, protocol: Protocols, sim_params: SimulationParameters, n_cells: int,
                         random_seed: int = 0):
    """
    Applies to an already opened ET.parse(PhysiCell_settings.xml) tree all
    the changes derived from model/protocol/sim_params. Pure function
    extracted from LocalPhysiboss.run_local/RemotePhysiboss.run_remote_and_not_fetch
    (which were identical) so that the logic "what to write in the XML" is
    written only once and shared also by the local-pool backend
    (prepare_isolated_job further below).

    random_seed (R3.5.a rebuttal, reviewer 3): the XML template has
    random_seed=0 hardcoded -- with the same configuration PhysiCell is
    deterministic, so the r stochastic replicates per (subject, context)
    (see run_sampling in offline_sampling.py) must use different seeds.
    """
    # PhysiCell reads random_seed as int (pugixml as_int saturates at 2^31 - 1,
    # BioFVM/pugixml.cpp:4411): an out-of-range seed would make several replicates run with
    # the same seed without warning (bug of the clustering run of 2026-11-07).
    if isinstance(random_seed, bool) or int(random_seed) != random_seed \
            or not 0 <= int(random_seed) <= 2 ** 31 - 1:
        raise ValueError(f"random_seed {random_seed!r} outside [0, 2147483647]")
    # Set configurations from model
    for (name, value) in model.get_XML_parameters():
        elem = root.find(f'.//{name}')
        elem.text = str(value)
    if protocol is not None:
        # Contributions from protocol. absolute=False (default, all phases:
        # the 48 online protocols, the 215 offline contexts, change
        # unify-context-ranges): treatment_duration/period are fractions,
        # converted to minutes on sim_params.max_time by stimulation_minutes().
        # absolute=True: already minutes, written as they are (no phase uses it).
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
        # number_of_cells MUST stay 0: in custom.cpp (setup_tissue) it governs a
        # loop that places that number of cells at random UNIFORMLY OVER THE WHOLE
        # DOMAIN, and only afterwards loads cells.csv. Setting it to n_cells gave
        # twice the cells, half from the sampled geometry and
        # half uniform noise -- verified: 24 shared positions out of 48 between
        # two replicates, the rest different because it depends on the random_seed of
        # PhysiCell, that is on the replicate index. The initial population must
        # depend only on InitialPosition, that is on the recipe of the initial
        # condition that we release in initial_conditions.json.
        root.find('.//number_of_cells').text = "0"
        # Defence in depth beyond the clamp in initial_positions.py: if
        # for any reason (future new modes, limit geometries)
        # cells.csv still ends up with 0 rows, disable the CSV loader
        # instead of leaving <cell_positions enabled="true"> with an empty
        # file -- PhysiCell segfaults when loading a CSV of cell positions
        # without rows.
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
    # Update scaling (physical minutes per 1 MaBoSS time unit)
    root.find('.//scaling').text = str(sim_params.scaling)
    # Update save interval
    root.find('.//save/full_data/interval').text = str(sim_params.save_interval)
    # Update random seed (stochastic replicate)
    root.find('.//random_seed').text = str(int(random_seed))
    # Clustering switches (spec simulator-coupling/run-controls). A template
    # that does not have them (older than clustering-live-counts-early-stop) is fine only if
    # they stay off: for main.cpp a missing switch means off.
    for name in ("write_live_counts", "stop_on_extinction", "cell_cap_live_only"):
        value = bool(getattr(sim_params, name, False))
        node = root.find('.//user_parameters/' + name)
        if node is None:
            if value:
                raise RuntimeError(f"{name} is on but the XML template has no <{name}>: redeploy config_template")
            continue
        node.text = "true" if value else "false"
    # Cell cap (change offline-dataset-failures-cell-cap): written only if given.
    write_cell_cap(root, getattr(sim_params, "max_live_cells", None))


def write_cell_cap(root, max_live_cells):
    """user_parameters/max_live_cells, if given. A template without the node and with a cap
    requested is an error: main.cpp would silently use 3500."""
    if max_live_cells is None:
        return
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
#       config and output are symlinks inside /mounted, that is the job dir mounted
#       at run time by run_isolated_simulation.
#
# In the HPC container /opt/PhysiCell/config points to a directory that at the time
# of the job preparation does NOT exist yet, so it cannot serve as the
# template for prepare_isolated_job: a separate copy of the config is needed, whose
# path comes from PHYSIBENCH_CONFIG_TEMPLATE (exported by the sbatch
# scripts) or, for images built after this fix, from /opt.
# Its existence is also what tells the two containers apart.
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
        # It must be overridden together with the others: computed only once above
        # it would stay the relative host path, and inside the container the
        # writing of cells.csv would end up outside /virtualconfig -- without
        # error, on machines where that path exists.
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
            # <config>/simple_tnf/cells.csv, the same path used by
            # prepare_isolated_job and by data_extraction_physiboss: that is where
            # PhysiCell looks for it. It used to be written in boolean_network/,
            # one folder lower, where nobody reads it.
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
        Like run_local, but writes config/network/XML INSIDE job_dir instead of
        in the shared CONFIG_PATH/NETWORK_PATH -- used by the local-pool
        backend (local_pool_backend.py), where several workers prepare and
        run simulations in parallel and cannot share mutable
        state. It copies LocalPhysiboss.CONFIG_PATH as a read-only template
        (it is never written here), then edits only the isolated
        copy. It returns job_dir itself (it contains config/ and output/), ready
        to be bind-mounted on /mounted by
        local_pool_backend.run_isolated_simulation.
        """
        if (protocol is not None):
            protocol.test()

        # This function creates the job dir, not the caller: run_protocols_pool
        # did makedirs on its own, the worker on the HPC did not, and the "cp -r" of the
        # template ended up on a path that did not exist. The contract of the function
        # is "prepare THIS job dir", so the creation is here.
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
    Runs a list of protocols IN PARALLEL (native local pool, no
    container/SSH -- one worker thread per isolated job dir, direct
    execution of the already compiled PhysiCell/PhysiBoSS binary, in the style of
    tubulomodel/local-pool but without going through apptainer), instead of one
    at a time with LocalPhysiboss.run_local. DEFAULT behaviour (not
    an option): it replaces the sequential loop that was the slowest
    bottleneck of the local pipeline (the 48 online test protocols,
    repeated for every mutated candidate in the old stages, now
    removed, base_pool/pool).

    process_fn(index, output_dir_or_None) is called once per
    protocol, with the ORIGINAL index in `protocols` (not the completion
    order) and the isolated job dir (with output/ inside) if the
    simulation succeeded, otherwise None after max_retries+1
    attempts. The job dir is readable ONLY inside process_fn: it is
    cleaned up right after (call alive_cells()/other reads here, do not
    save the path for later).
    """
    project_bin = project_bin or _default_project_bin()
    workers = _lpb.compute_workers(omp_threads=1, workers_arg=workers)
    # Force 1 OpenMP thread/simulation: N workers x 1 thread, not a few
    # workers x 3 threads (same choice as local_pool_backend.py, already
    # verified empirically for tubulomodel).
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
                    # LocalPhysiboss.run_local returns LocalPhysiboss.OUTPUT_DIR
                    # (the "output" subfolder, not the root job dir) --
                    # process_fn (alive_cells() in the old stages base_pool/
                    # pool) expects exactly
                    # that path to read the MultiCellDS results. Returning
                    # job_dir instead of its "output" subfolder made
                    # *every* protocol fail with FileNotFoundError inside
                    # alive_cells(), mistaken for a failure of the
                    # simulation (root cause of the bug "all 48 protocols
                    # always fail", found with the debug of 2026-08-14).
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
