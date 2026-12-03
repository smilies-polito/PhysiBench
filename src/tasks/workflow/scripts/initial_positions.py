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
#            cell_type=0, # Sempre 0, non abbiamo mai implementato multipli booleani
#            mode="sparse" or "contour" # dense non usato
#            length=50.0 # raggio del cerchio o lato del quadrato
#        )
#############################################################




def model_stream(stage_seed: int, boolean_family: str, boolean_model: str) -> random.Random:
    """Generatore dedicato a UN modello, derivato dalla sua identita'.

    Serve un intero derivato in modo stabile: random.Random(tupla) passa per
    hash(), e l'hash delle stringhe in Python e' randomizzato per processo
    (PYTHONHASHSEED), quindi darebbe posizioni diverse a ogni esecuzione.
    sha256 su una chiave canonica e' stabile fra processi, macchine e versioni.

    L'identita' e' (famiglia, nome) e non model_ID: model_ID viene assegnato
    dalla selezione, cioe' DOPO il filtraggio, che e' proprio la fase che ha
    bisogno della chiave. stage_seed entra nella chiave perche' la stessa
    identita' non produca lo stesso stream in fasi diverse.
    """
    key = f"{stage_seed}|{boolean_family}|{boolean_model}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


Cell = Tuple[float, float, float, int]  # x, y, z, cell_type_id
# Default spacing for dense and contour modes (based on volume of 1000 u^3 in PhysiCell settings)
SPACING_DEFAULT = 16.82

# Il dominio PhysiCell e' [-domain_size, +domain_size] con domain_size = 206
# (SimulationParameters.get_defaults). Il modulo geometrico lavorava in +/-100,
# cioe' su meno di un quarto dell'area disponibile, e per giunta il vincolo sul
# centro usava length/2 mentre il blob si estende di length intero: le cellule
# potevano finire fuori dal box dichiarato. Qui i bound coincidono con il
# dominio meno un margine, e il centro e' vincolato con length intero, quindi
# nessuna cellula puo' uscire.
DOMAIN_HALF_SIZE = 206.0
BOUNDARY_MARGIN = 6.0
X_MAX = DOMAIN_HALF_SIZE - BOUNDARY_MARGIN   # 200.0
X_MIN = -X_MAX
Y_MAX = X_MAX
Y_MIN = -Y_MAX

# Ampiezze del regime legacy (X_MAX era 100), tenute esplicite: derivarle da
# X_MAX le farebbe cambiare insieme al dominio e PHYSIBENCH_LEGACY non
# riprodurrebbe piu' niente.
LEGACY_HALF_SIZE = 100.0
LEGACY_LENGTH_MIN = 50.0
LEGACY_LENGTH_MAX = (LEGACY_HALF_SIZE * 2) / 2.6   # 76.9

# Regime corrente: mediana 92 cellule, media 144, p90 304 su 2000 campioni,
# contro 95 / 182 / 498 del regime che produsse i 612 (X_MAX=500). La coda e'
# piu' corta perche' quel regime piazzava le cellule fuori dal dominio; qui il
# massimo |coordinata| misurato e' 200.0 su un dominio di 206.
#
# Change rmse-distance-and-sector-coverage: LENGTH_MIN 100 -> 150 e DENSITY_MIN
# 0.5 -> 0.2, insieme al vincolo di copertura dei settori (vedi sotto). Il
# vincolo da solo basterebbe (nessuna configurazione con length < 122 lo
# supera), ma con questi range l'accettazione sale dal 43% al 77% e il mix di
# forme si riequilibra (26 quadrati / 22 cerchi invece di 32 / 16 su 48):
# con length piccolo un quadrato raggiunge i settori d'angolo piu' facilmente
# di un cerchio, e il vincolo favorirebbe i quadrati 2:1.
LENGTH_MIN = 150.0
LENGTH_MAX = 200.0
DENSITY_MIN = 0.2
DENSITY_MAX = 1.0

# Range di densita' del regime PHYSIBENCH_GEOMETRY=regions, congelati ai valori
# che il regime usava prima della change (era DENSITY_MIN/DENSITY_MAX condivisi):
# il regime e' esente dal vincolo e deve restituire esattamente le stesse
# configurazioni di prima.
REGIONS_DENSITY_MIN = 0.5
REGIONS_DENSITY_MAX = 1.0

# Copertura dei settori (change rmse-distance-and-sector-coverage). Il dominio
# [-SECTOR_DOMAIN_HALF, +SECTOR_DOMAIN_HALF]^2 e' diviso in SECTOR_GRID x
# SECTOR_GRID settori quadrati di lato 2*SECTOR_DOMAIN_HALF/SECTOR_GRID
# (137.33 um con i valori qui sotto). La motilita' e' disattivata, quindi un
# settore vuoto a t=0 resta vuoto per tutta la simulazione.
SECTOR_DOMAIN_HALF = DOMAIN_HALF_SIZE
SECTOR_GRID = 3
MIN_CELLS_PER_SECTOR = 5

# Tetto ai tentativi del ciclo di riestrazione. Con accettazione p = 0.77 per
# tentativo, la probabilita' che 200 tentativi falliscano tutti e'
# 0.23^200 ~ 1e-128: il tetto non scatta mai per caso, solo se un regime e'
# configurato in modo che nessuna configurazione possa soddisfare il vincolo.
MAX_COVERAGE_ATTEMPTS = 200


def coverage_parameters():
    """I parametri del vincolo di copertura, da registrare con il run."""
    return {"domain_half": SECTOR_DOMAIN_HALF, "grid": SECTOR_GRID,
            "min_cells_per_sector": MIN_CELLS_PER_SECTOR}


def log_coverage_parameters(printer=print):
    p = coverage_parameters()
    printer(f"Initial-position coverage: domain [-{p['domain_half']:g}, +{p['domain_half']:g}]^2, "
            f"{p['grid']}x{p['grid']} sectors, >= {p['min_cells_per_sector']} cells per sector "
            f"(regimes PHYSIBENCH_LEGACY and PHYSIBENCH_GEOMETRY=regions exempt)")


def sector_counts(cells, half=None, grid=None):
    """Numero di cellule per settore, lista di grid*grid interi (indice = riga*grid + colonna,
    riga dal basso). `cells` e' la lista restituita da InitialPosition.get_cells().
    Una cellula sul bordo esterno del dominio cade nell'ultimo settore della riga/colonna.
    I default si leggono dalle costanti di modulo AL MOMENTO DELLA CHIAMATA, non alla
    definizione, cosi' cambiarle ha effetto."""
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
    """True se ogni settore contiene almeno kmin cellule:  min(n_1, ..., n_{grid^2}) >= kmin.
    Default dalle costanti di modulo, letti alla chiamata."""
    kmin = MIN_CELLS_PER_SECTOR if kmin is None else kmin
    return min(sector_counts(cells, half, grid)) >= kmin

@dataclass
class InitialPosition:
    # Serializzata dentro il set di protocolli rilasciato: cambiandone la forma
    # va incrementato PROTOCOL_FILE_FORMAT_VERSION in simulation_model_protocol.py.
    type: str #circle or square
    center: Tuple[float, float] #Diagonale superiore sinistra
    density: float = 0.1
    cell_type: str = "default" #Se vogliamo usare + booleani 
    mode: str = "sparse" #dense, sparse, contour
    length: float = 0.0 #Lato del quadrato o raggio del cerchio
    seed: Optional[int] = None

    def test_boundaries(self):
        cx, cy = self.center
        if cx <= X_MIN or cx >= X_MAX or cy<=Y_MIN or cy>=Y_MAX:
            return False 
        return True

    @staticmethod
    def get_random(seed: Optional[int] = None, rng: Optional[random.Random] = None):
        """rng governa la GEOMETRIA (tipo, centro, densita', mode, length); seed
        governa QUALI nodi del reticolo vengono occupati dentro quella geometria
        (usato da get_cells).

        Sono due cose distinte e vanno seedate entrambe. Prima la geometria
        usciva sempre dal generatore globale e il parametro seed veniva solo
        memorizzato: la firma suggeriva che seed determinasse la posizione, ma
        determinava solo il riempimento. Con il generatore globale la geometria
        di un modello dipendeva da quante estrazioni erano state consumate prima,
        cioe' da quanti modelli lo precedevano nell'enumerazione del pool --
        dividere il pool o aggiungere un modello spostava tutto.

        rng=None mantiene il comportamento sul generatore globale, per i
        chiamanti che non hanno un'identita' su cui appoggiarsi.
        """
        r = rng if rng is not None else random
        # Popolazione iniziale raddoppiata rispetto alla versione precedente
        # (mediana 21 -> 40 cellule su 400 campioni). Serviva perche' con ~20
        # cellule la deviazione standard fra contesti non puo' avvicinarsi alla
        # soglia di 30 richiesta dal filtraggio offline: la scala assoluta della
        # popolazione e la soglia sono accoppiate.
        #
        # Si agisce su length x1.4 e sul limite inferiore della densita'. Il
        # fattore 1.4 e non 2 perche' in modalita' "contour" le cellule stanno
        # sul perimetro, che cresce linearmente e non con l'area: sqrt(2) dava
        # solo 1.6x. Il centro resta libero fino a +/-63 (prima +/-73), quindi
        # la diversita' spaziale su cui lavorano le otto funzioni geometriche e'
        # sostanzialmente conservata.
        #
        # Il limite inferiore di densita' a 0.2 elimina anche le configurazioni
        # da una sola cellula, su cui le funzioni spaziali non dicono niente.
        # PHYSIBENCH_LEGACY=1 riporta le ampiezze precedenti al raddoppio
        # (mediana 21 cellule invece di 40), per confronti A/B.
        legacy = os.environ.get("PHYSIBENCH_LEGACY") == "1"
        if legacy:
            # ESENTE dal vincolo di copertura dei settori: questo regime esiste
            # solo per riprodurre i risultati che hanno prodotto i 612 modelli, e
            # il vincolo li cambierebbe. Restituisce esattamente le configurazioni
            # di prima, nello stesso ordine di consumo del generatore.
            length = r.uniform(LEGACY_LENGTH_MIN, LEGACY_LENGTH_MAX)
            half = LEGACY_HALF_SIZE
            # Vincolo storico: length/2. Conservato com'era, bug compreso, perche'
            # e' quello che ha prodotto i risultati con cui si fanno i confronti.
            cx = r.uniform(-half + (length / 2), half - (length / 2))
            cy = r.uniform(-half + (length / 2), half - (length / 2))
            density = r.uniform(0, 0.8)
            mode = r.choice(["sparse", "contour"])
            type = r.choice(["circle", "square"])
            return InitialPosition(type=type, center=(cx, cy), density=density,
                                   cell_type="default", mode=mode, length=length, seed=seed)
        elif os.environ.get("PHYSIBENCH_GEOMETRY") == "regions":
            # ESENTE dal vincolo di copertura dei settori. Gli anelli "contour"
            # (raggio <= 75 um, centro in [-35,-15]^2) non raggiungono mai il
            # settore d'angolo opposto: il suo punto piu' vicino, (68.67, 68.67),
            # dista almeno sqrt(2 * 83.67^2) = 118.3 um dal centro. Con il vincolo
            # ogni anello verrebbe scartato e il regime diventerebbe di nascosto
            # "solo sparse", un'altra distribuzione. Densita' sui range congelati
            # REGIONS_DENSITY_MIN/MAX, per restituire le configurazioni di prima.
            # Geometria vincolata alle regioni di valutazione FISSE del filtro
            # offline (cerchio r=100 e quadrato +/-50 in (0,0); gli stessi
            # spostati in (-50,-50)). Squared vale esattamente 0 se TUTTE le
            # cellule stanno fuori dal quadrato, e la posizione iniziale e'
            # fissa per modello su tutti i 215 contesti: un modello il cui
            # blob non tocca i quadrati ha sigma=0 su Squared e non passa mai.
            # Qui ogni popolazione tocca entrambi i quadrati (intersezione
            # [-50,0]^2): centro in [-35,-15]^2; per "contour" il raggio deve
            # restare sotto la distanza dal centro all'angolo piu' lontano del
            # quadrato spostato (~79), per "sparse" non c'e' limite.
            # Misurato su 3000 campioni: sparse mediana 157 cellule, taglia
            # entrambi i quadrati nel 100%; contour 24 cellule, 98%.
            # |coordinata| max 194 su dominio 206.
            mode = r.choice(["sparse", "contour"])
            length = r.uniform(100.0, 160.0) if mode == "sparse" else r.uniform(55.0, 75.0)
            cx = r.uniform(-35.0, -15.0)
            cy = r.uniform(-35.0, -15.0)
            density = r.uniform(REGIONS_DENSITY_MIN, REGIONS_DENSITY_MAX)
            cell_type = "default"
            type = r.choice(["circle", "square"])
            return InitialPosition(type=type, center=(cx, cy), density=density,
                                   cell_type=cell_type, mode=mode, length=length, seed=seed)

        # Regime di default: estrai, controlla la copertura dei settori, e in caso
        # di rifiuto riestrai TUTTO (geometria e seed di riempimento) dallo stesso
        # generatore r. I chiamanti ottengono il seed di riempimento proprio cosi'
        # (seed = rng.randint(...) prima della chiamata), quindi una riestrazione
        # ripete esattamente cio' che farebbe un chiamante per una configurazione
        # nuova: quella accettata e' un'estrazione della stessa distribuzione,
        # condizionata al vincolo, mai una configurazione corretta a mano.
        # Mode sempre "sparse": un anello "contour" lascia vuoto il proprio
        # interno, e con la motilita' disattivata resterebbe vuoto per sempre.
        for attempt in range(MAX_COVERAGE_ATTEMPTS):
            # Senza seed il riempimento userebbe il generatore globale a ogni
            # get_cells(): il controllo qui sotto e la simulazione vedrebbero due
            # insiemi di cellule diversi. Il seed si fissa quindi sempre, da r.
            if seed is None or attempt > 0:
                seed = r.randint(0, 2**31 - 1)
            length = r.uniform(LENGTH_MIN, LENGTH_MAX)
            # length intero, non length/2: il blob si estende di length dal
            # centro (radius per il cerchio, half-side per il quadrato), quindi
            # questo e' il vincolo che garantisce |coordinata| <= X_MAX.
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
            # int(density * max_n_cells) tronca a 0 per density basse (fino
            # a 0 nel range [0, 0.8] di InitialPosition.get_random()) --
            # cells.csv finirebbe con solo l'header, e PhysiCell va in
            # segfault caricando un CSV di posizioni cellulari vuoto con
            # <cell_positions enabled="true">. Almeno 1 cellula se la
            # geometria ne ammette almeno una.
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

    # --- Costruzione della griglia regolare (possible_cells) ---
    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            possible_cells.append((x, y, 0.0, cell_type))
            y += spacing
        x += spacing

    max_n_cells = len(possible_cells)

    cells: List[Cell] = []

    # --- Riempimento in base al mode ---

    if mode == "sparse" or mode == "dense":
        if density == 1:
            cells = possible_cells
        elif max_n_cells > 0:
            # Vedi commento analogo in fill_circle: mai 0 celle se la
            # geometria ne ammette almeno una, altrimenti cells.csv finisce
            # con solo l'header e PhysiCell va in segfault.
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
            # Se il punto è vicino a uno dei 4 bordi
            if x == x_min or x == x_max or y == y_min or y == y_max:
                cells.append(cell)

    else:
        raise ValueError("Mode must be 'dense', 'sparse', or 'contour'."  + mode)

    return cells


# ==================== CONDIZIONI INIZIALI CONDIVISE ====================
# Change offline-dataset-simulations: cinque popolazioni iniziali condivise da
# tutti i modelli (una per modello nell'offline, tutte e cinque nel dataset),
# estratte UNA volta da INITIAL_CONDITIONS_SEED e rilasciate in
# initial_conditions.json. Il file contiene la ricetta di ogni condizione
# (geometria + seed di riempimento accettato), non l'elenco delle cellule: la
# ricetta le determina per intero, e get_cells() le ricostruisce.
#
# Cambiando la forma del file va incrementato INITIAL_CONDITIONS_FORMAT_VERSION.
INITIAL_CONDITIONS_FORMAT_VERSION = 1
N_INITIAL_CONDITIONS = 5


def draw_initial_conditions(seed: int, n: int = N_INITIAL_CONDITIONS) -> List[InitialPosition]:
    """Le n condizioni iniziali, estratte da UN generatore inizializzato con seed.

    Per k = 1..n: seed di riempimento = rng.randint(...), poi get_random(seed, rng),
    cioe' il regime di default (sparse + vincolo di copertura dei settori), la
    stessa procedura dei 48 protocolli online. Gli altri regimi (PHYSIBENCH_LEGACY,
    PHYSIBENCH_GEOMETRY=regions) cambierebbero in silenzio la distribuzione:
    se sono attivi ci si ferma.
    """
    if os.environ.get("PHYSIBENCH_LEGACY") == "1" or os.environ.get("PHYSIBENCH_GEOMETRY"):
        raise RuntimeError(
            "draw_initial_conditions: PHYSIBENCH_LEGACY or PHYSIBENCH_GEOMETRY is set. The shared "
            "initial conditions are drawn only in the default regime; unset them.")
    rng = random.Random(int(seed))
    return [InitialPosition.get_random(seed=rng.randint(0, 2**31 - 1), rng=rng) for _ in range(n)]


def save_initial_conditions(path: str, conditions: List[InitialPosition], seed: int) -> None:
    """Scrive initial_conditions.json: seed, parametri di copertura e, per ogni
    condizione (numerata da 1), la ricetta: geometria e seed di riempimento."""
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
    """Legge initial_conditions.json: {numero: InitialPosition}, numeri 1..5.

    Un file di un'altra forma o con un numero diverso di condizioni e' un errore,
    non un file da usare comunque."""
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
        ip.center = tuple(ip.center)  # JSON rende le tuple liste
        conditions[number] = ip
    expected = list(range(1, N_INITIAL_CONDITIONS + 1))
    if sorted(conditions) != expected or payload.get("n_conditions") != N_INITIAL_CONDITIONS:
        raise ValueError(f"{path}: conditions {sorted(conditions)} (n_conditions="
                         f"{payload.get('n_conditions')!r}), expected {expected}")
    return conditions


def get_initial_condition(conditions: Dict[int, InitialPosition], number: int) -> InitialPosition:
    """La condizione `number`. Mai un ripiego: una condizione assente e' un errore."""
    try:
        return conditions[int(number)]
    except KeyError:
        raise KeyError(f"Initial condition {number} is not in the released file "
                       f"(available: {sorted(conditions)}); no condition is drawn in its place.") from None
