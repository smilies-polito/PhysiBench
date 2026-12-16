from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
import random
from typing import Dict, List, Tuple, Optional


#############################################################
#    Initial Position:
#        - Abstract the initial position of cells into PhysiBoss.
#    
#    Usage: 
#        InitialPosition(
#            type="circle" or "square",
#            center=(x, y),
#            density=0.1,
#            cell_type=0, # Always 0, we never implemented multiple booleans
#            mode="sparse" or "contour" # dense non usato
#            length=50.0 # radius of the circle or side of the square
#        )
#############################################################




def model_stream(stage_seed: int, boolean_family: str, boolean_model: str) -> random.Random:
    """Generator dedicated to ONE model, derived from its identity.

    A stably derived integer is needed: random.Random(tuple) goes through
    hash(), and the hash of strings in Python is randomised per process
    (PYTHONHASHSEED), so it would give different positions at every run.
    sha256 on a canonical key is stable across processes, machines and versions.

    The identity is (family, name) and not model_ID: model_ID is assigned
    by the selection, that is AFTER the filtering, which is exactly the phase that
    needs the key. stage_seed enters the key so that the same
    identity does not produce the same stream in different phases.
    """
    key = f"{stage_seed}|{boolean_family}|{boolean_model}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


Cell = Tuple[float, float, float, int]  # x, y, z, cell_type_id
# Default spacing for dense and contour modes (based on volume of 1000 u^3 in PhysiCell settings)
SPACING_DEFAULT = 16.82

# The PhysiCell domain is [-domain_size, +domain_size] with domain_size = 206
# (SimulationParameters.get_defaults). The geometry module worked in +/-100,
# that is on less than a quarter of the available area, and moreover the constraint on the
# centre used length/2 while the blob extends by the whole length: cells
# could end up outside the declared box. Here the bounds coincide with the
# domain minus a margin, and the centre is constrained with the whole length, so
# no cell can get out.
DOMAIN_HALF_SIZE = 206.0
BOUNDARY_MARGIN = 6.0
X_MAX = DOMAIN_HALF_SIZE - BOUNDARY_MARGIN   # 200.0
X_MIN = -X_MAX
Y_MAX = X_MAX
Y_MIN = -Y_MAX

# Ranges of the legacy regime (X_MAX was 100), kept explicit: deriving them from
# X_MAX would make them change together with the domain and PHYSIBENCH_LEGACY would
# no longer reproduce anything.
LEGACY_HALF_SIZE = 100.0
LEGACY_LENGTH_MIN = 50.0
LEGACY_LENGTH_MAX = (LEGACY_HALF_SIZE * 2) / 2.6   # 76.9

# Current regime: median 92 cells, mean 144, p90 304 over 2000 samples,
# against 95 / 182 / 498 of the regime that produced the 612 (X_MAX=500). The tail is
# shorter because that regime placed cells outside the domain; here the
# maximum measured |coordinate| is 200.0 on a domain of 206.
#
# Change rmse-distance-and-sector-coverage: LENGTH_MIN 100 -> 150 and DENSITY_MIN
# 0.5 -> 0.2, together with the sector coverage constraint (see below). The
# constraint alone would be enough (no configuration with length < 122 passes
# it), but with these ranges the acceptance rises from 43% to 77% and the mix of
# shapes is rebalanced (26 squares / 22 circles instead of 32 / 16 out of 48):
# with a small length a square reaches the corner sectors more easily
# than a circle, and the constraint would favour squares 2:1.
LENGTH_MIN = 150.0
LENGTH_MAX = 200.0
DENSITY_MIN = 0.2
DENSITY_MAX = 1.0

# Density range of the PHYSIBENCH_GEOMETRY=regions regime, frozen at the values
# that the regime used before the change (it was the shared DENSITY_MIN/DENSITY_MAX):
# the regime is exempt from the constraint and must return exactly the same
# configurations as before.
REGIONS_DENSITY_MIN = 0.5
REGIONS_DENSITY_MAX = 1.0

# Sector coverage (change rmse-distance-and-sector-coverage). The domain
# [-SECTOR_DOMAIN_HALF, +SECTOR_DOMAIN_HALF]^2 is divided into SECTOR_GRID x
# SECTOR_GRID square sectors of side 2*SECTOR_DOMAIN_HALF/SECTOR_GRID
# (137.33 um with the values below). Motility is off, so a sector
# that is empty at t=0 stays empty for the whole simulation.
SECTOR_DOMAIN_HALF = DOMAIN_HALF_SIZE
SECTOR_GRID = 3
MIN_CELLS_PER_SECTOR = 5

# Cap on the attempts of the redraw loop. With acceptance p = 0.77 per
# attempt, the probability that 200 attempts all fail is
# 0.23^200 ~ 1e-128: the cap never triggers by chance, only if a regime is
# configured so that no configuration can satisfy the constraint.
MAX_COVERAGE_ATTEMPTS = 200


def coverage_parameters():
    """The parameters of the coverage constraint, to be recorded with the run."""
    return {"domain_half": SECTOR_DOMAIN_HALF, "grid": SECTOR_GRID,
            "min_cells_per_sector": MIN_CELLS_PER_SECTOR}


def log_coverage_parameters(printer=print):
    p = coverage_parameters()
    printer(f"Initial-position coverage: domain [-{p['domain_half']:g}, +{p['domain_half']:g}]^2, "
            f"{p['grid']}x{p['grid']} sectors, >= {p['min_cells_per_sector']} cells per sector "
            f"(regimes PHYSIBENCH_LEGACY and PHYSIBENCH_GEOMETRY=regions exempt)")


def sector_counts(cells, half=None, grid=None):
    """Number of cells per sector, a list of grid*grid integers (index = row*grid + column,
    row from the bottom). `cells` is the list returned by InitialPosition.get_cells().
    A cell on the outer edge of the domain falls in the last sector of the row/column.
    The defaults are read from the module constants AT CALL TIME, not at
    definition time, so changing them has effect."""
    half = SECTOR_DOMAIN_HALF if half is None else half
    grid = SECTOR_GRID if grid is None else grid
    side = 2.0 * half / grid
    counts = [0] * (grid * grid)
    for x, y, *_ in cells:
        i = min(grid - 1, max(0, int((x + half) // side)))
        j = min(grid - 1, max(0, int((y + half) // side)))
        counts[j * grid + i] += 1
    return counts


def covers_all_sectors(cells, kmin=None, half=None, grid=None):
    """True if every sector contains at least kmin cells:  min(n_1, ..., n_{grid^2}) >= kmin.
    Defaults from the module constants, read at call time."""
    kmin = MIN_CELLS_PER_SECTOR if kmin is None else kmin
    return min(sector_counts(cells, half, grid)) >= kmin

@dataclass
class InitialPosition:
    # Serialised inside the released protocol set: if its shape changes,
    # PROTOCOL_FILE_FORMAT_VERSION in simulation_model_protocol.py must be incremented.
    type: str #circle or square
    center: Tuple[float, float] #Upper left corner
    density: float = 0.1
    cell_type: str = "default" #If we want to use more booleans 
    mode: str = "sparse" #dense, sparse, contour
    length: float = 0.0 #Side of the square or radius of the circle
    seed: Optional[int] = None

    def test_boundaries(self):
        cx, cy = self.center
        if cx <= X_MIN or cx >= X_MAX or cy<=Y_MIN or cy>=Y_MAX:
            return False 
        return True

    @staticmethod
    def get_random(seed: Optional[int] = None, rng: Optional[random.Random] = None):
        """rng governs the GEOMETRY (type, centre, density, mode, length); seed
        governs WHICH lattice nodes are occupied inside that geometry
        (used by get_cells).

        They are two distinct things and both must be seeded. Before, the geometry
        always came from the global generator and the seed parameter was only
        stored: the signature suggested that seed determined the position, but it
        only determined the filling. With the global generator the geometry
        of a model depended on how many draws had been consumed before,
        that is on how many models preceded it in the pool enumeration --
        splitting the pool or adding a model moved everything.

        rng=None keeps the behaviour on the global generator, for
        callers that have no identity to rely on.
        """
        r = rng if rng is not None else random
        # Initial population doubled with respect to the previous version
        # (median 21 -> 40 cells over 400 samples). It was needed because with ~20
        # cells the standard deviation across contexts cannot get close to the
        # threshold of 30 required by the offline filtering: the absolute scale of the
        # population and the threshold are coupled.
        #
        # We act on length x1.4 and on the lower limit of the density. The
        # factor 1.4 and not 2 because in "contour" mode the cells are on the
        # perimeter, which grows linearly and not with the area: sqrt(2) gave
        # only 1.6x. The centre stays free up to +/-63 (before +/-73), so
        # the spatial diversity on which the eight geometric functions work is
        # substantially preserved.
        #
        # The lower density limit of 0.2 also eliminates single-cell
        # configurations, on which the spatial functions say nothing.
        # PHYSIBENCH_LEGACY=1 restores the ranges from before the doubling
        # (median 21 cells instead of 40), for A/B comparisons.
        legacy = os.environ.get("PHYSIBENCH_LEGACY") == "1"
        if legacy:
            # EXEMPT from the sector coverage constraint: this regime exists
            # only to reproduce the results that produced the 612 models, and
            # the constraint would change them. It returns exactly the configurations
            # of before, in the same consumption order of the generator.
            length = r.uniform(LEGACY_LENGTH_MIN, LEGACY_LENGTH_MAX)
            half = LEGACY_HALF_SIZE
            # Historical constraint: length/2. Kept as it was, bug included, because
            # it is what produced the results used for the comparisons.
            cx = r.uniform(-half + (length / 2), half - (length / 2))
            cy = r.uniform(-half + (length / 2), half - (length / 2))
            density = r.uniform(0, 0.8)
            mode = r.choice(["sparse", "contour"])
            type = r.choice(["circle", "square"])
            return InitialPosition(type=type, center=(cx, cy), density=density,
                                   cell_type="default", mode=mode, length=length, seed=seed)
        elif os.environ.get("PHYSIBENCH_GEOMETRY") == "regions":
            # EXEMPT from the sector coverage constraint. The "contour" rings
            # (radius <= 75 um, centre in [-35,-15]^2) never reach the
            # opposite corner sector: its closest point, (68.67, 68.67),
            # is at least sqrt(2 * 83.67^2) = 118.3 um from the centre. With the constraint
            # every ring would be discarded and the regime would silently become
            # "sparse only", another distribution. Density on the frozen ranges
            # REGIONS_DENSITY_MIN/MAX, to return the configurations of before.
            # Geometry constrained to the FIXED evaluation regions of the offline
            # filter (circle r=100 and square +/-50 at (0,0); the same
            # shifted to (-50,-50)). Squared is exactly 0 if ALL the
            # cells are outside the square, and the initial position is
            # fixed per model over all the 215 contexts: a model whose
            # blob does not touch the squares has sigma=0 on Squared and never passes.
            # Here every population touches both squares (intersection
            # [-50,0]^2): centre in [-35,-15]^2; for "contour" the radius must
            # stay below the distance from the centre to the farthest corner of the
            # shifted square (~79), for "sparse" there is no limit.
            # Measured on 3000 samples: sparse median 157 cells, cuts
            # both squares in 100%; contour 24 cells, 98%.
            # max |coordinate| 194 on a domain of 206.
            mode = r.choice(["sparse", "contour"])
            length = r.uniform(100.0, 160.0) if mode == "sparse" else r.uniform(55.0, 75.0)
            cx = r.uniform(-35.0, -15.0)
            cy = r.uniform(-35.0, -15.0)
            density = r.uniform(REGIONS_DENSITY_MIN, REGIONS_DENSITY_MAX)
            cell_type = "default"
            type = r.choice(["circle", "square"])
            return InitialPosition(type=type, center=(cx, cy), density=density,
                                   cell_type=cell_type, mode=mode, length=length, seed=seed)

        # Default regime: draw, check the sector coverage, and in case
        # of rejection redraw EVERYTHING (geometry and filling seed) from the same
        # generator r. Callers get the filling seed exactly this way
        # (seed = rng.randint(...) before the call), so a redraw
        # repeats exactly what a caller would do for a new
        # configuration: the accepted one is a draw from the same distribution,
        # conditioned on the constraint, never a configuration corrected by hand.
        # Mode always "sparse": a "contour" ring leaves its own
        # interior empty, and with motility off it would stay empty forever.
        for attempt in range(MAX_COVERAGE_ATTEMPTS):
            # Without a seed the filling would use the global generator at every
            # get_cells(): the check below and the simulation would see two
            # different sets of cells. The seed is therefore always fixed, from r.
            if seed is None or attempt > 0:
                seed = r.randint(0, 2**31 - 1)
            length = r.uniform(LENGTH_MIN, LENGTH_MAX)
            # whole length, not length/2: the blob extends by length from the
            # centre (radius for the circle, half-side for the square), so
            # this is the constraint that guarantees |coordinate| <= X_MAX.
            lim = X_MAX - length
            cx = r.uniform(-lim, lim)
            cy = r.uniform(-lim, lim)
            density = r.uniform(DENSITY_MIN, DENSITY_MAX)
            type = r.choice(["circle", "square"])
            candidate = InitialPosition(type=type, center=(cx, cy), density=density,
                                        cell_type="default", mode="sparse", length=length, seed=seed)
            if covers_all_sectors(candidate.get_cells()):
                return candidate
        raise RuntimeError(
            f"InitialPosition.get_random: no configuration covered every sector after "
            f"{MAX_COVERAGE_ATTEMPTS} attempts. Draw ranges: length [{LENGTH_MIN}, {LENGTH_MAX}], "
            f"density [{DENSITY_MIN}, {DENSITY_MAX}], centre within +/-(X_MAX - length) with "
            f"X_MAX = {X_MAX}, mode sparse. Coverage: {coverage_parameters()}.")
    def get_cells(self) -> List[Cell]:
        if self.type == "circle":
            return fill_circle(
                center=self.center,
                radius=self.length,
                density=self.density,
                cell_type=self.cell_type,
                mode=self.mode,
                seed=self.seed
            )
        elif self.type == "square":
            return fill_square(
                center=self.center,
                half=self.length,
                density=self.density,
                cell_type=self.cell_type,
                mode=self.mode,
                seed=self.seed
            )
        else:
            raise ValueError("Type must be 'circle' or 'square'.")

def fill_circle(
    center: Tuple[float, float],
    radius: float,
    spacing: float = SPACING_DEFAULT,
    density: float = 0.1,
    cell_type: str = "default",
    mode: str = "sparse",
    seed: Optional[int] = None
) -> List[Cell]:
    
    if density < 0 or density > 1:
        raise ValueError("Density must be between 0 and 1.")
    
    cx, cy = center
     
    # affirming domain boundaries
    if cx <= X_MIN or cx >= X_MAX or cy<=Y_MIN or cy>=Y_MAX:
        raise ValueError(f"Center must be within domain boundaries: center: {center} X_MIN={X_MIN};X_MAX={X_MAX};Y_MIN={Y_MIN};Y_MAX={Y_MAX};")

    cells: List[Cell] = []
    possible_cells: List[Cell] = []

    x_min, x_max = cx - radius, cx + radius
    y_min, y_max = cy - radius, cy + radius
    x = x_min
    
    
    
    # affirming domain boundaries
    if x_min <= X_MIN:
        x_min=X_MIN
    if x_max >= X_MAX:
        x_max=X_MAX
    if y_min <= Y_MIN:
        y_min=Y_MIN
    if y_max >= Y_MAX:
        y_max=Y_MAX

    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            if (x - cx)**2 + (y - cy)**2 <= radius**2:
                possible_cells.append((x, y, 0.0, cell_type))
            y += spacing
        x += spacing

    max_n_cells = len(possible_cells)

    if mode == "sparse":

        if density == 1:
            cells = possible_cells
        elif max_n_cells > 0:
            # int(density * max_n_cells) truncates to 0 for low density (down
            # to 0 in the range [0, 0.8] of InitialPosition.get_random()) --
            # cells.csv would end up with only the header, and PhysiCell
            # segfaults when loading an empty CSV of cell positions with
            # <cell_positions enabled="true">. At least 1 cell if the
            # geometry admits at least one.
            rng = random.Random(seed) if seed is not None else random
            n_cells = max(1, int(density * max_n_cells))
            cells = rng.sample(possible_cells, min(n_cells, max_n_cells))

    elif mode == "contour":
        for cell in possible_cells:
            x, y, _, _ = cell
            distance = math.sqrt((x - cx)**2 + (y - cy)**2)
            if radius - spacing <= distance <= radius:
                cells.append(cell)


    else:
        raise ValueError("Mode must be 'dense', 'sparse', or 'contour'. " + mode)


    return cells


def fill_square(
    center: Tuple[float, float],
    half: float,
    spacing: float = SPACING_DEFAULT,
    density: float = 0.1,
    cell_type: str = "default",
    mode: str = "sparse",
    seed: Optional[int] = None
) -> List[Cell]:
    
    if density < 0 or density > 1:
        raise ValueError("Density must be between 0 and 1.")
    

    cx, cy = center
    side = half * 2

    if cx <= X_MIN or cx >= X_MAX or cy<=Y_MIN or cy>=Y_MAX:
        raise ValueError(f"Center must be within domain boundaries: center: {center} X_MIN={X_MIN};X_MAX={X_MAX};Y_MIN={Y_MIN};Y_MAX={Y_MAX};")

    x_min, x_max = cx - half, cx + half
    y_min, y_max = cy - half, cy + half

    possible_cells: List[Cell] = []

    # --- Building the regular grid (possible_cells) ---
    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            possible_cells.append((x, y, 0.0, cell_type))
            y += spacing
        x += spacing

    max_n_cells = len(possible_cells)

    cells: List[Cell] = []

    # --- Filling according to the mode ---

    if mode == "sparse" or mode == "dense":
        if density == 1:
            cells = possible_cells
        elif max_n_cells > 0:
            # See the analogous comment in fill_circle: never 0 cells if the
            # geometry admits at least one, otherwise cells.csv ends up
            # with only the header and PhysiCell segfaults.
            rng = random.Random(seed) if seed is not None else random
            n_cells = max(1, int(density * max_n_cells))
            cells = rng.sample(possible_cells, min(n_cells, max_n_cells))

    elif mode == "contour":

        x_min = min(cell[0] for cell in possible_cells)
        x_max = max(cell[0] for cell in possible_cells)
        y_min = min(cell[1] for cell in possible_cells)
        y_max = max(cell[1] for cell in possible_cells)
        for cell in possible_cells:
            x, y, _, _ = cell
            # If the point is close to one of the 4 edges
            if x == x_min or x == x_max or y == y_min or y == y_max:
                cells.append(cell)

    else:
        raise ValueError("Mode must be 'dense', 'sparse', or 'contour'."  + mode)

    return cells


# ==================== SHARED INITIAL CONDITIONS ====================
# Change offline-dataset-simulations: five initial populations shared by
# all the models (one per model in the offline, all five in the dataset),
# drawn ONCE from INITIAL_CONDITIONS_SEED and released in
# initial_conditions.json. The file contains the recipe of each condition
# (geometry + accepted filling seed), not the list of cells: the
# recipe determines them entirely, and get_cells() rebuilds them.
#
# If the shape of the file changes, INITIAL_CONDITIONS_FORMAT_VERSION must be incremented.
INITIAL_CONDITIONS_FORMAT_VERSION = 1
N_INITIAL_CONDITIONS = 5


def draw_initial_conditions(seed: int, n: int = N_INITIAL_CONDITIONS) -> List[InitialPosition]:
    """The n initial conditions, drawn from ONE generator initialised with seed.

    For k = 1..n: filling seed = rng.randint(...), then get_random(seed, rng),
    that is the default regime (sparse + sector coverage constraint), the
    same procedure as the 48 online protocols. The other regimes (PHYSIBENCH_LEGACY,
    PHYSIBENCH_GEOMETRY=regions) would silently change the distribution:
    if they are active it stops.
    """
    if os.environ.get("PHYSIBENCH_LEGACY") == "1" or os.environ.get("PHYSIBENCH_GEOMETRY"):
        raise RuntimeError(
            "draw_initial_conditions: PHYSIBENCH_LEGACY or PHYSIBENCH_GEOMETRY is set. The shared "
            "initial conditions are drawn only in the default regime; unset them.")
    rng = random.Random(int(seed))
    return [InitialPosition.get_random(seed=rng.randint(0, 2**31 - 1), rng=rng) for _ in range(n)]


def save_initial_conditions(path: str, conditions: List[InitialPosition], seed: int) -> None:
    """Writes initial_conditions.json: seed, coverage parameters and, for each
    condition (numbered from 1), the recipe: geometry and filling seed."""
    payload = {
        "format_version": INITIAL_CONDITIONS_FORMAT_VERSION,
        "initial_conditions_seed": int(seed),
        "n_conditions": len(conditions),
        "coverage": coverage_parameters(),
        "conditions": [{"number": k, **asdict(ip)} for k, ip in enumerate(conditions, start=1)],
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def load_initial_conditions(path: str) -> Dict[int, InitialPosition]:
    """Reads initial_conditions.json: {number: InitialPosition}, numbers 1..5.

    A file of another shape or with a different number of conditions is an error,
    not a file to be used anyway."""
    with open(path, "r") as f:
        payload = json.load(f)
    version = payload.get("format_version")
    if version != INITIAL_CONDITIONS_FORMAT_VERSION:
        raise ValueError(f"{path}: format_version is {version!r}, expected "
                         f"{INITIAL_CONDITIONS_FORMAT_VERSION}")
    conditions: Dict[int, InitialPosition] = {}
    for entry in payload["conditions"]:
        entry = dict(entry)
        number = int(entry.pop("number"))
        ip = InitialPosition(**entry)
        ip.center = tuple(ip.center)  # JSON turns tuples into lists
        conditions[number] = ip
    expected = list(range(1, N_INITIAL_CONDITIONS + 1))
    if sorted(conditions) != expected or payload.get("n_conditions") != N_INITIAL_CONDITIONS:
        raise ValueError(f"{path}: conditions {sorted(conditions)} (n_conditions="
                         f"{payload.get('n_conditions')!r}), expected {expected}")
    return conditions


def get_initial_condition(conditions: Dict[int, InitialPosition], number: int) -> InitialPosition:
    """The condition `number`. Never a fallback: a missing condition is an error."""
    try:
        return conditions[int(number)]
    except KeyError:
        raise KeyError(f"Initial condition {number} is not in the released file "
                       f"(available: {sorted(conditions)}); no condition is drawn in its place.") from None
