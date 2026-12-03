import os
import json
import os
from dataclasses import dataclass, asdict
import random
from typing import List, Optional, Tuple
from initial_positions import InitialPosition, X_MIN, X_MAX, Y_MIN, Y_MAX, coverage_parameters

# R3.4.a rebuttal (reviewer 3): "the exact 48 online protocols ... should be
# released as immutable files". Il set di protocolli e' la BASE DI CONFRONTO
# delle firme comportamentali: se cambia, cambia quali candidati sono stati
# accettati nel pool, cioe' l'intero benchmark. Rigenerarlo da PROTOCOL_SEED
# lo lega alla versione del codice (verificato: cambiando make_generic per
# l'alias TNF, lo stesso INTERFACE_SEED produce un'assegnazione diversa) e,
# tramite test_and_fix_test_protocols(), anche al comportamento del simulatore.
# Rilasciarlo come file lo rende indipendente da entrambi.
#
# INCREMENTARE format_version ogni volta che Protocols o InitialPosition
# cambiano forma: un file scritto con una versione diversa viene rifiutato
# invece di essere ricostruito storto.
#
# Versione 2 (change rmse-distance-and-sector-coverage): il file registra anche
# i parametri del vincolo di copertura dei settori (initial_position_coverage),
# e le posizioni iniziali sono estratte sotto quel vincolo. Un file della
# versione 1 contiene posizioni che non lo rispettano (anche anelli "contour")
# e va rigenerato, non letto.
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
    """(periodo, durata) in minuti da (frazione del periodo, frazione della durata, max_time).

    Unica regola per tutte le fasi (change unify-context-ranges, spec
    context-parameter-space): i 48 protocolli online, i 215 contesti dell'offline e i
    2000 dell'estrazione. periodo = frazione di max_time, durata = frazione del periodo.

    treatment_period/treatment_duration sono scritti nell'XML come
    <... type="int" units="minutes">: se una frazione molto piccola scala a meno di 1
    minuto, PhysiCell li tronca a 0, e il binario va in floating point
    exception/segfault appena il modulo di trattamento prova a usarli come divisore per
    il duty cycle -- va quindi garantito un minimo di 1 minuto per entrambi,
    preservando duration <= period."""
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
    # Cambiando la forma di questa dataclass (o di InitialPosition) va
    # incrementato PROTOCOL_FILE_FORMAT_VERSION in cima al file, altrimenti un
    # set di protocolli rilasciato con la forma vecchia verrebbe ricaricato
    # storto invece che rifiutato.
    SIMULATION_MAX_TIME = 5000

    treatment_duration: float #0-1 (fraction mode) or minutes (absolute mode, see `absolute`)
    treatment_period: float #0-0.5 (fraction mode) or minutes (absolute mode)
    xmin: float #0-10
    xmax: float #0-10
    ymin: float #0-10
    ymax: float #0-10
    initial_positions: InitialPosition
    # False (default): treatment_duration/treatment_period sono FRAZIONI (di
    # max_time / del period), convertite in minuti da stimulation_minutes(). E' la
    # convenzione di TUTTE le fasi (change unify-context-ranges): i 48 protocolli di
    # online_protocols.json e i 215 contesti dell'offline (Context in
    # offline_sampling.py); l'estrazione converte le stesse frazioni con la stessa
    # funzione (data_extraction_hpc._row_minutes).
    # True: treatment_duration/treatment_period gia' in minuti, scritti cosi' come
    # sono. Nessuna fase lo usa piu'; il campo resta perche' fa parte del formato
    # di online_protocols.json (toglierlo renderebbe stantio il file rilasciato).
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
            # Modalita' in minuti, non piu' usata da nessuna fase (vedi il campo
            # absolute). Limiti storici della griglia di prima di unify-context-ranges.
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
        # Passthrough assoluto (nessuna correzione/scala): treatment_duration
        # e treatment_period sono gia' minuti, scritti cosi' come sono --
        # stessa semantica di data_extraction_physiboss.Protocols.get_XML_parameters().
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
    """Serializza il set di protocolli come artefatto rilasciato.

    JSON e non pickle: il file finisce nel repository rilasciato, dev'essere
    ispezionabile e diffabile, e non deve dipendere da una versione di Python.
    Le guardie (format_version/protocol_seed/n_protocols) stanno nello stesso
    oggetto dei dati, non in un manifesto separato che potrebbe divergere.
    """
    payload = {
        "format_version": PROTOCOL_FILE_FORMAT_VERSION,
        "protocol_seed": int(seed),
        "n_protocols": len(protocols),
        # Parametri del vincolo di copertura dei settori con cui sono state
        # estratte le posizioni iniziali (dal formato 2).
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
    """Carica il set rilasciato, rifiutando un file che non corrisponde al run.

    Un file stantio -- scritto con un altro seed, un altro numero di protocolli
    o un'altra forma delle dataclass -- non deve essere riusato in silenzio: la
    base di confronto delle firme cambierebbe senza che nessuno se ne accorga.
    Si abortisce con un messaggio che nomina il file e il campo discordante.
    """
    with open(path, "r") as f:
        payload = json.load(f)

    def _mismatch(field, found, expected):
        raise ValueError(
            f"Protocol set file '{path}' does not match this run: {field} is {found!r}, "
            f"expected {expected!r}. Restore the expected value, or delete the file to "
            f"regenerate the protocol set from PROTOCOL_SEED."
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
        ip.center = tuple(ip.center)          # JSON rende le tuple liste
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
    scaling: float = 60  # minuti fisici per 1 unita' di tempo MaBoSS (vedi <scaling> nel PhysiCell_settings.xml)
    # Interruttori del simulatore che solo il clustering accende (change
    # clustering-live-counts-early-stop, spec simulator-coupling/run-controls):
    # conteggio delle vive scritto da PhysiCell, stop all'estinzione, tetto sulle
    # sole vive. Spenti per ogni altra fase. Fuori da to_hash(): non cambiano gli
    # identificativi dei risultati delle altre fasi.
    write_live_counts: bool = False
    stop_on_extinction: bool = False
    cell_cap_live_only: bool = False
    # Tetto di cellule (user_parameters/max_live_cells). None = non scritto: vale il
    # valore del template / di main.cpp (3500), come per selezione e protocolli.
    # Offline ed estrazione lo alzano a 20000 vive (change offline-dataset-failures-cell-cap).
    # Fuori da to_hash() come gli interruttori.
    max_live_cells: Optional[int] = None
    @staticmethod
    def get_defaults():
        return SimulationParameters(
            domain_size=206,
            max_time=2160,  # 36h
            # Passi temporali (change diffusion-dt-1-threshold-20, 2026-11-10).
            # dt_diffusion 1.0, prima 0.256: e' il costo dominante. Misurato su
            # actarus (tempo reale, una simulazione alla volta): macrophage
            # ~13-14 s -> ~6 s; cell_cycle__I090 protocollo 22 (~3000 cellule)
            # 84-93 s -> 23-30 s. Scarto della firma dalla base 0.027-0.062,
            # contro un rumore fra seed di 0.079. Deve dividere il
            # save_interval (60): con 0.512 si perdeva un frame.
            # dt_mechanics e dt_phenotype restano quelli di prima: PhysiCell li
            # esegue quando il tempo trascorso supera dt - 0.5*dt_diffusion e
            # integra sul tempo trascorso (PhysiCell_cell_container.cpp:204),
            # quindi con dt_diffusion 1.0 i passi effettivi sono 1 min
            # (meccanica, a ogni passo) e 6 min (fenotipo). dt_mechanics 2 o 3
            # manda in crash il simulatore (segfault/abort): escluso.
            # Con il dt cambia anche la soglia di input_sub nel template XML
            # (10 -> 20).
            dt_diffusion=1.0,
            dt_mechanics=0.152,
            dt_phenotype=5.718,
            num_threads=3,
            diffusion_coefficient=1070.0,
            speed=3.3,
            # intracellular_dt=120 / scaling=1: ogni ~120 min (lognormale,
            # time_stochasticity=0.5 nell'XML, quindi cellule non sincrone)
            # PhysiBoSS fissa input_sub dal TNF locale e fa avanzare MaBoSS di
            # intracellular_dt/scaling = 120 unita' (maboss_network.cpp:127);
            # con scaling=1 un'unita' MaBoSS = 1 min, cioe' la rete si mette
            # in pari con il tempo fisico trascorso. Con rate 1 nei .bnd un
            # nodo pronto a scattare lo fa in ~1 min: 120 unita' bastano a
            # raggiungere l'attrattore. In 2160 min: ~18 chiamate a MaBoSS
            # per cellula, ognuna una run continua di 120 unita' (con tutti i
            # salti che i rate permettono); input letto e output applicati
            # una volta per chiamata, ai suoi bordi.
            # Storia: 518/60 (dal primo commit, dic 2025, senza derivazione),
            # poi 311/13 (tutorial upstream 1440/60 scalato a 2160 min).
            # Il ciclo cellulare (0.0006/min) e' tempo fisico e non dipende
            # da questi due valori. max_time 2160 e save_interval 60:
            # sampling ed estrazione assumono 2160/60 = 36 frame.
            intracellular_dt=120,
            save_interval=60,
            scaling=1,
        )
    @staticmethod
    def get_test_defaults():
        """Identici a get_defaults(): il filtro online deve valutare i candidati
        nello STESSO regime in cui verranno poi filtrati e simulati.

        Prima differivano su tre parametri, e tutti e tre nella direzione di far
        girare meno la rete booleana:

            max_time          1700  contro 2160
            intracellular_dt   518  contro   10   (52 volte meno aggiornamenti)
            scaling             60  contro   10   (default della dataclass, mai
                                                   impostato qui: 6 volte piu'
                                                   lento in tempo fisico)

        Il filtro online selezionava quindi per novita' comportamentale in un
        regime in cui l'intracellulare e' quasi congelato, e i modelli accettati
        venivano poi valutati -- e messi nel dataset -- in un regime del tutto
        diverso. Nessuno dei due set e' dichiarato nel paper o nella rebuttal,
        che parlano genericamente di "fixed simulator settings".

        Resta una funzione separata perche' i chiamanti la usano per nome; se in
        futuro il filtro online dovesse tornare a un regime piu' economico, va
        fatto sapendo che cambia cio' che viene selezionato.
        """
        # PHYSIBENCH_LEGACY=1 ripristina i valori che il filtro online usava
        # prima dell'uniformazione, per poter confrontare A/B senza toccare il
        # codice. Non usarlo per produrre dati: il filtro selezionerebbe di
        # nuovo in un regime diverso da quello in cui i modelli vengono poi
        # valutati e simulati.
        # PHYSIBENCH_LEGACY_SIMPARAMS=1: SOLO i parametri di simulazione legacy,
        # senza toccare la geometria della popolazione iniziale (che
        # PHYSIBENCH_LEGACY commuta insieme). Serve a isolare l'effetto del
        # regime 1700/518/60 -- quello con cui, nel repo di giugno 2026, girava
        # ogni stage della pipeline che ha prodotto i 612 -- dall'effetto
        # della popolazione iniziale.
        # Il dt_diffusion legacy resta 0.256, ma la soglia di input_sub sta
        # solo nel template XML, che ora e' tarato per dt 1.0 (soglia 20):
        # questi rami servono a confronti A/B, non riproducono piu' alla
        # lettera l'accoppiamento di allora.
        if os.environ.get("PHYSIBENCH_LEGACY") == "1" or \
           os.environ.get("PHYSIBENCH_LEGACY_SIMPARAMS") == "1":
            return SimulationParameters(
                domain_size=206, max_time=1700,
                dt_diffusion=0.256, dt_mechanics=0.152, dt_phenotype=5.718,
                num_threads=3, diffusion_coefficient=1070.0, speed=3.3,
                intracellular_dt=518, save_interval=100,
                # scaling non veniva impostato: restava il default 60 della
                # dataclass, contro il 10 di get_defaults()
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
