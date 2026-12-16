import os
import json
import os
from dataclasses import dataclass, asdict
import random
from typing import List, Optional, Tuple
from initial_positions import InitialPosition, X_MIN, X_MAX, Y_MIN, Y_MAX, coverage_parameters

# R3.4.a rebuttal (reviewer 3): "the exact 48 online protocols ... should be
# released as immutable files". The protocol set is the COMPARISON BASE
# of the behavioural signatures: if it changes, the candidates accepted into the
# pool change, that is the whole benchmark. Regenerating it from PROTOCOL_SEED
# ties it to the code version (verified: changing make_generic for
# the TNF alias, the same INTERFACE_SEED produces a different assignment) and,
# through test_and_fix_test_protocols(), also to the simulator behaviour.
# Releasing it as a file makes it independent of both.
#
# INCREMENT format_version every time Protocols or InitialPosition
# change shape: a file written with a different version is refused
# instead of being rebuilt wrongly.
#
# Version 2 (change rmse-distance-and-sector-coverage): the file also records
# the parameters of the sector coverage constraint (initial_position_coverage),
# and the initial positions are drawn under that constraint. A file of
# version 1 contains positions that do not respect it (also "contour" rings)
# and must be regenerated, not read.
PROTOCOL_FILE_FORMAT_VERSION = 2

#############################################################
#    ModelParameters:
#        - Parameters that define a model: boolean family and model
#    Usage:
#        ModelParameters(
#            boolean_family="name_of_boolean_family",
#            boolean_model="name_of_boolean_model"
#        )
#
#    Protocols:
#        - Individual protocols for the simulation: treatment duration and period, initial positions, domain size
#    Usage:
#        Protocols(
#            treatment_duration=0.5, # 0-1
#            treatment_period=0.1, # 0-0.5
#            xmin=0, # 0-10
#            xmax=10, # 0-10
#            ymin=0, # 0-10
#            ymax=10, # 0-10
#            initial_positions=InitialPosition(...) # See InitialPosition class in initial_positions.py
#        )
#
#    SimulationParameters:
#        - Settings for physiboss.
#    Usage:
#        SimulationParameters.get_defaults() # to get default parameters we are using.
#############################################################




def stimulation_minutes(period_fraction: float, duration_fraction: float, max_time: float):
    """(period, duration) in minutes from (period fraction, duration fraction, max_time).

    One rule for all phases (change unify-context-ranges, spec
    context-parameter-space): the 48 online protocols, the 215 offline contexts and the
    2000 of the extraction. period = fraction of max_time, duration = fraction of the period.

    treatment_period/treatment_duration are written in the XML as
    <... type="int" units="minutes">: if a very small fraction scales to less than 1
    minute, PhysiCell truncates it to 0, and the binary goes into a floating point
    exception/segfault as soon as the treatment module tries to use it as a divisor for
    the duty cycle -- so a minimum of 1 minute is guaranteed for both,
    preserving duration <= period."""
    period = max(1.0, max_time * period_fraction)
    duration = min(period, max(1.0, period * duration_fraction))
    return period, duration


@dataclass
class ModelParameters:
    boolean_family: str
    boolean_model: str

    def get_XML_parameters(self):
        return []

@dataclass
class Protocols:
    # If the shape of this dataclass (or of InitialPosition) changes,
    # PROTOCOL_FILE_FORMAT_VERSION at the top of the file must be incremented, otherwise a
    # protocol set released with the old shape would be reloaded
    # wrongly instead of being refused.
    SIMULATION_MAX_TIME = 5000

    treatment_duration: float #0-1 (fraction mode) or minutes (absolute mode, see `absolute`)
    treatment_period: float #0-0.5 (fraction mode) or minutes (absolute mode)
    xmin: float #0-10
    xmax: float #0-10
    ymin: float #0-10
    ymax: float #0-10
    initial_positions: InitialPosition
    # False (default): treatment_duration/treatment_period are FRACTIONS (of
    # max_time / of the period), converted to minutes by stimulation_minutes(). This is the
    # convention of ALL phases (change unify-context-ranges): the 48 protocols of
    # online_protocols.json and the 215 offline contexts (Context in
    # offline_sampling.py); the extraction converts the same fractions with the same
    # function (data_extraction_hpc._row_minutes).
    # True: treatment_duration/treatment_period already in minutes, written as
    # they are. No phase uses it any more; the field stays because it is part of the format
    # of online_protocols.json (removing it would make the released file stale).
    absolute: bool = False

    @staticmethod
    def get_random():
        return Protocols(
            treatment_duration=random.uniform(0, 1),
            treatment_period=random.uniform(0, 0.5),
            xmin=random.uniform(0, 10),
            xmax=random.uniform(0, 10),
            ymin=random.uniform(0, 10),
            ymax=random.uniform(0, 10),
            initial_positions=InitialPosition.get_random(seed=random.randint(0, 2**31 - 1))
        )

    def test(self):
        if self.absolute:
            # Minutes mode, no longer used by any phase (see the field
            # absolute). Historical limits of the grid from before unify-context-ranges.
            if not (5 <= self.treatment_duration <= 200):
                raise ValueError("treatment_duration must be between 5 and 200 (absolute mode)")
            if not (5 <= self.treatment_period <= 800):
                raise ValueError("treatment_period must be between 5 and 800 (absolute mode)")
            if self.treatment_duration > self.treatment_period:
                raise ValueError("treatment_duration must be <= treatment_period (absolute mode)")
        else:
            if not (0 <= self.treatment_duration <= 1):
                raise ValueError("treatment_duration must be between 0 and 1")
            if not (0 <= self.treatment_period <= 0.5):
                raise ValueError("treatment_period must be between 0 and 0.5")
        if not (0 <= self.xmin <= 10):
            raise ValueError("xmin must be between 0 and 10")
        if not (0 <= self.xmax <= 10):
            raise ValueError("xmax must be between 0 and 10")
        if not (0 <= self.ymin <= 10):
            raise ValueError("ymin must be between 0 and 10")
        if not (0 <= self.ymax <= 10):
            raise ValueError("ymax must be between 0 and 10")
        if self.xmax - self.xmin > 10:
            raise ValueError("xmax - xmin must be less than or equal to 10")
        if self.ymax - self.ymin > 10:
            raise ValueError("ymax - ymin must be less than or equal to 10")
    def get_XML_parameters(self):
        # Absolute passthrough (no correction/scale): treatment_duration
        # and treatment_period are already minutes, written as they are --
        # same semantics as data_extraction_physiboss.Protocols.get_XML_parameters().
        return [
            ("treatment_duration", self.treatment_duration),
            ("treatment_period", self.treatment_period),
        ]
    def get_XML_parameters_corrected(self, MAX_TIME):
        period, duration = stimulation_minutes(self.treatment_period, self.treatment_duration, MAX_TIME)
        return [
            ("treatment_duration", duration),
            ("treatment_period", period),
        ]
    def get_conditions(self):
        return [
            ("xmin", self.xmin),
            ("xmax", self.xmax),
            ("ymin", self.ymin),
            ("ymax", self.ymax),
        ]


def save_protocol_set(path: str, protocols: List["Protocols"], seed: int) -> None:
    """Serialise the protocol set as a released artefact.

    JSON and not pickle: the file ends up in the released repository, it must be
    inspectable and diffable, and it must not depend on a Python version.
    The guards (format_version/protocol_seed/n_protocols) are in the same
    object as the data, not in a separate manifest that could diverge.
    """
    payload = {
        "format_version": PROTOCOL_FILE_FORMAT_VERSION,
        "protocol_seed": int(seed),
        "n_protocols": len(protocols),
        # Parameters of the sector coverage constraint under which the initial
        # positions were drawn (from format 2).
        "initial_position_coverage": coverage_parameters(),
        "protocols": [asdict(p) for p in protocols],
    }
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def load_protocol_set(path: str, seed: int, n_expected: int) -> List["Protocols"]:
    """Load the released set, refusing a file that does not match the run.

    A stale file -- written with another seed, another number of protocols
    or another shape of the dataclasses -- must not be reused silently: the
    comparison base of the signatures would change without anyone noticing.
    It aborts with a message that names the file and the mismatching field.
    """
    regenerate = (f"python workflow/scripts/generate_protocol_set.py --seed {int(seed)} "
                  f"--out {path}  (from src/tasks; rule protocol_set_check compares a "
                  f"regenerated copy with the released file)")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Protocol set file '{path}' is missing. Restore the released file, or regenerate "
            f"it from PROTOCOL_SEED: {regenerate}"
        )
    with open(path, "r") as f:
        payload = json.load(f)

    def _mismatch(field, found, expected):
        raise ValueError(
            f"Protocol set file '{path}' does not match this run: {field} is {found!r}, "
            f"expected {expected!r}. Restore the expected value, or regenerate the "
            f"protocol set from PROTOCOL_SEED: {regenerate}"
        )

    found_version = payload.get("format_version")
    if found_version != PROTOCOL_FILE_FORMAT_VERSION:
        _mismatch("format_version", found_version, PROTOCOL_FILE_FORMAT_VERSION)
    found_seed = payload.get("protocol_seed")
    if found_seed != int(seed):
        _mismatch("protocol_seed", found_seed, int(seed))
    found_n = payload.get("n_protocols")
    if found_n != n_expected:
        _mismatch("n_protocols", found_n, n_expected)

    protocols = []
    for entry in payload["protocols"]:
        entry = dict(entry)
        ip = InitialPosition(**entry.pop("initial_positions"))
        ip.center = tuple(ip.center)          # JSON turns tuples into lists
        protocols.append(Protocols(initial_positions=ip, **entry))
    if len(protocols) != n_expected:
        _mismatch("number of deserialised protocols", len(protocols), n_expected)
    return protocols

@dataclass
class SimulationParameters:
    domain_size: float  # 200-500
    max_time: float     # 2000-5000
    dt_diffusion: float # 0.1-0.4
    dt_mechanics: float # 0.1-0.4
    dt_phenotype: float # 6
    num_threads: int    # 1-4
    diffusion_coefficient: float # 800-1600
    speed: float        # 1-3
    intracellular_dt: int = 1000 #500 - 1800

    save_interval: int = 1000
    scaling: float = 60  # physical minutes per 1 MaBoSS time unit (see <scaling> in PhysiCell_settings.xml)
    # Simulator switches that only the clustering turns on (change
    # clustering-live-counts-early-stop, spec simulator-coupling/run-controls):
    # count of alive cells written by PhysiCell, stop at extinction, cap on the
    # alive cells only. Off for every other phase. Outside to_hash(): they do not change the
    # identifiers of the results of the other phases.
    write_live_counts: bool = False
    stop_on_extinction: bool = False
    cell_cap_live_only: bool = False
    # Cell cap (user_parameters/max_live_cells). None = not written: the value of the
    # template / of main.cpp (3500) applies, as for selection and protocols.
    # Offline and extraction raise it to 20000 alive cells (change offline-dataset-failures-cell-cap).
    # Outside to_hash() like the switches.
    max_live_cells: Optional[int] = None
    @staticmethod
    def get_defaults():
        return SimulationParameters(
            domain_size=206,
            max_time=2160,  # 36h
            # Time steps (change diffusion-dt-1-threshold-20, 2026-11-10).
            # dt_diffusion 1.0, before 0.256: it is the dominant cost. Measured on
            # actarus (real time, one simulation at a time): macrophage
            # ~13-14 s -> ~6 s; cell_cycle__I090 protocol 22 (~3000 cells)
            # 84-93 s -> 23-30 s. Signature distance from the base 0.027-0.062,
            # against a noise between seeds of 0.079. It must divide the
            # save_interval (60): with 0.512 a frame was lost.
            # dt_mechanics and dt_phenotype stay as before: PhysiCell
            # runs them when the elapsed time exceeds dt - 0.5*dt_diffusion and
            # integrates over the elapsed time (PhysiCell_cell_container.cpp:204),
            # so with dt_diffusion 1.0 the effective steps are 1 min
            # (mechanics, at every step) and 6 min (phenotype). dt_mechanics 2 or 3
            # crashes the simulator (segfault/abort): excluded.
            # With the dt the input_sub threshold in the XML template also changes
            # (10 -> 20).
            dt_diffusion=1.0,
            dt_mechanics=0.152,
            dt_phenotype=5.718,
            num_threads=3,
            diffusion_coefficient=1070.0,
            speed=3.3,
            # intracellular_dt=120 / scaling=1: every ~120 min (lognormal,
            # time_stochasticity=0.5 in the XML, so cells are not synchronous)
            # PhysiBoSS sets input_sub from the local TNF and advances MaBoSS by
            # intracellular_dt/scaling = 120 units (maboss_network.cpp:127);
            # with scaling=1 one MaBoSS unit = 1 min, that is the network catches
            # up with the elapsed physical time. With rate 1 in the .bnd a
            # node ready to fire does so in ~1 min: 120 units are enough to
            # reach the attractor. In 2160 min: ~18 calls to MaBoSS
            # per cell, each a continuous run of 120 units (with all the
            # jumps the rates allow); input read and output applied
            # once per call, at its edges.
            # History: 518/60 (from the first commit, Dec 2025, without derivation),
            # then 311/13 (upstream tutorial 1440/60 scaled to 2160 min).
            # The cell cycle (0.0006/min) is physical time and does not depend
            # on these two values. max_time 2160 and save_interval 60:
            # sampling and extraction assume 2160/60 = 36 frames.
            intracellular_dt=120,
            save_interval=60,
            scaling=1,
        )
    @staticmethod
    def get_test_defaults():
        """Identical to get_defaults(): the online filter must evaluate the candidates
        in the SAME regime in which they will later be filtered and simulated.

        They used to differ on three parameters, all three in the direction of running
        the boolean network less:

            max_time          1700  against 2160
            intracellular_dt   518  against   10   (52 times fewer updates)
            scaling             60  against   10   (dataclass default, never
                                                   set here: 6 times slower
                                                   in physical time)

        The online filter therefore selected for behavioural novelty in a
        regime where the intracellular part is almost frozen, and the accepted models
        were then evaluated -- and put in the dataset -- in a completely different
        regime. Neither set is declared in the paper or in the rebuttal,
        which speak generically of "fixed simulator settings".

        It stays a separate function because callers use it by name; if in the
        future the online filter went back to a cheaper regime, this must be
        done knowing that it changes what is selected.
        """
        # PHYSIBENCH_LEGACY=1 restores the values that the online filter used
        # before the unification, to be able to compare A/B without touching the
        # code. Do not use it to produce data: the filter would again select
        # in a regime different from the one in which the models are then
        # evaluated and simulated.
        # PHYSIBENCH_LEGACY_SIMPARAMS=1: ONLY the legacy simulation parameters,
        # without touching the geometry of the initial population (which
        # PHYSIBENCH_LEGACY switches together). It serves to isolate the effect of the
        # 1700/518/60 regime -- the one with which, in the June 2026 repo, every
        # stage of the pipeline that produced the 612 ran -- from the effect
        # of the initial population.
        # The legacy dt_diffusion stays 0.256, but the input_sub threshold is only
        # in the XML template, which is now tuned for dt 1.0 (threshold 20):
        # these branches serve for A/B comparisons, they no longer reproduce
        # the coupling of that time to the letter.
        if os.environ.get("PHYSIBENCH_LEGACY") == "1" or \
           os.environ.get("PHYSIBENCH_LEGACY_SIMPARAMS") == "1":
            return SimulationParameters(
                domain_size=206, max_time=1700,
                dt_diffusion=0.256, dt_mechanics=0.152, dt_phenotype=5.718,
                num_threads=3, diffusion_coefficient=1070.0, speed=3.3,
                intracellular_dt=518, save_interval=100,
                # scaling was not set: the dataclass default 60 remained,
                # against the 10 of get_defaults()
            )
        return SimulationParameters.get_defaults()

    def to_hash(self):
        def to_two_decimals(x):
            return f"{x:.1f}"
        def to_int(x):
            return f"{int(x)}"
        return "_".join([
            to_two_decimals(self.domain_size),
            to_int(self.max_time),
            to_two_decimals(self.dt_diffusion),
            to_two_decimals(self.dt_mechanics),
            to_two_decimals(self.dt_phenotype),
            to_int(self.num_threads),
            to_int(self.diffusion_coefficient),
            to_two_decimals(self.speed)
        ])
