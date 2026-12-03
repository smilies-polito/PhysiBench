import multiprocessing as mp
import re
import warnings

from boolean_model_mutation import *
import networkx as nx
import numpy as np
import netrd
import ot
import ot.gromov
import matplotlib.pyplot as plt
import argparse
import os
from tqdm import tqdm

NUM_PROCESSES = None
GW_RESTARTS = 5   # riavvii casuali per NetworkGW -- il problema e' non convesso,
                  # senza riavvii NON e' invariante a permutazione in pratica
                  # (verificato sperimentalmente). Tunabile da CLI.
SYNTHETIC_NODE_RE = re.compile(r"^NODE_\d+$")   # pattern usato da BooleanModel.add_new_node()


def tag_synthetic_names(names, variant_id):
    """I nodi creati da add_new_node() si chiamano NODE_<contatore-al-momento-
    della-creazione>: NON sono identificatori stabili fra modelli diversi (il
    contatore dipende dalla storia di mutazione di quel singolo modello --
    due NODE_15 di modelli diversi non sono lo stesso nodo). Li ritaggiamo
    con l'id della variante (il suo path, gia' univoco in tutto il corpus)
    cosi' non collidono mai per caso nell'unione dei nomi usata da DeltaCon.
    I nomi ereditati dal modello base (identificatori biologici stabili) e i
    nodi di interfaccia fissi (input_sub, Survival, Apoptosis, NonACD --
    fissati da make_generic(), identici per costruzione su tutte le
    varianti) restano invariati."""
    return [f"{variant_id}__{n}" if SYNTHETIC_NODE_RE.match(n) else n for n in names]


def get_matrix_from_path(file_path):
    with open(f"{file_path}.bnd", 'r') as bnd_file:
        with open(f"{file_path}.cfg", 'r') as cfg_file:
            protocol = BooleanModel()
            protocol.import_from_bnd(bnd_file, cfg_file)
            protocol.to_conjunctive_form()
            matrix, names = protocol.to_graph_matrix()
            return matrix, tag_synthetic_names(names, file_path)


def build_graph_im(matrix):
    """Ipsen-Mikhailov: grafo UNDIRECTED, semantica OR (un arco in una
    direzione o nell'altra conta comunque come struttura -- IM guarda la
    topologia, non la direzione della regolazione). Costruito direttamente
    come nx.Graph, non come nx.DiGraph poi simmetrizzato: aggiungere archi su
    un grafo non orientato e' gia' intrinsecamente OR (nessun bisogno di
    leggere/copiare triangoli). Nessuna unione/padding: IM e' alignment-free,
    ogni grafo mantiene la propria dimensione nativa."""
    G = nx.Graph()
    G.add_nodes_from(range(len(matrix)))
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            if matrix[i][j] != 0:
                G.add_edge(i, j)
    return G


def build_graph_deltacon(matrix, names, union_names):
    """DeltaCon: grafo DIRETTO allineato per NOME sull'unione dei nodi della
    coppia in esame (Koutra et al. richiedono esplicitamente stesso N --
    netrd lo impone con un assert -- e un confronto entry-per-entry ha senso
    solo con una vera corrispondenza fra nodi, non per indice di
    dichiarazione nel .bnd). Un nodo assente in questo modello resta isolato
    al suo indice nell'unione (mai buttato via: e' l'unione, non
    l'intersezione -- l'intersezione sottostima silenziosamente la distanza,
    verificato). Peso sempre forzato a 1: DeltaCon non ha il decoratore
    @unweighted di netrd (solo @undirected, che gestisce la direzione da
    solo) e altrimenti userebbe il segno, mai validato per questa metrica
    (la derivazione originale assume pesi non-negativi)."""
    name_to_local = {n: i for i, n in enumerate(names)}
    G = nx.DiGraph()
    G.add_nodes_from(range(len(union_names)))
    for iu, target in enumerate(union_names):
        if target not in name_to_local:
            continue
        il = name_to_local[target]
        for ju, regulator in enumerate(union_names):
            if regulator not in name_to_local:
                continue
            jl = name_to_local[regulator]
            if matrix[il][jl] != 0:
                G.add_edge(ju, iu, weight=1.0)
    return G


def network_gw_dist(Ma, Mb, n_restarts=GW_RESTARTS, seed=0):
    """Network Gromov-Wasserstein (Chowdhury & Memoli 2019, "The
    Gromov-Wasserstein distance between networks and stable network
    invariants", arXiv:1808.04337): definita fin dall'origine su reti
    dirette con pesi reali qualsiasi (segno incluso) e senza corrispondenza
    nota fra nodi -- non e' un adattamento nostro, le matrici firmate vanno
    usate cosi' come sono, nessun preprocessing. Calcoliamo la d_{N,p} VERA
    del paper (problema di ottimizzazione non convesso), non il bound
    (R-TLB) veloce che il paper stesso usa nei suoi esperimenti riportati per
    velocita': un solo tentativo (inizializzazione di default p*q^T) puo'
    fermarsi in un minimo locale povero, quindi tentativo di default piu'
    n_restarts inizializzazioni casuali (trasporto esatto ot.emd su un costo
    casuale -- stesso genere di solver, nessuna randomizzazione inventata,
    rispetta i marginali per costruzione), si tiene il minimo. Necessario per
    l'invarianza a permutazione in pratica (verificato: senza restart NON lo
    e', pur essendo la d_{N,p} vera invariante per definizione). Alignment-
    free: nessuna unione/padding, dimensioni diverse gestite nativamente."""
    ns, nt = Ma.shape[0], Mb.shape[0]
    Ma, Mb = Ma.astype(float), Mb.astype(float)
    p = np.ones(ns) / ns
    q = np.ones(nt) / nt
    rng = np.random.RandomState(seed)
    best = float(ot.gromov.gromov_wasserstein2(Ma, Mb, p, q))   # tentativo di default (init p q^T)
    for _ in range(n_restarts):
        G0 = ot.emd(p, q, rng.rand(ns, nt))   # trasporto esatto su costo casuale -> init casuale valida
        val = float(ot.gromov.gromov_wasserstein2(Ma, Mb, p, q, G0=G0))
        if val < best:
            best = val
    return best


DISTANCE_TYPES = ("IpsenMikhailov", "DeltaCon", "NetworkGW")


def _run_distance_pair(args):
    """
    args = (i, j, m1, names1, m2, names2, dist_type, gw_restarts)
    """
    i, j, m1, names1, m2, names2, dist_type, gw_restarts = args
    name = f"{i}-{j}"
    print("Starting", name, dist_type)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if dist_type == "IpsenMikhailov":
            x = netrd.distance.IpsenMikhailov().dist(build_graph_im(m1), build_graph_im(m2))
        elif dist_type == "DeltaCon":
            union_names = sorted(set(names1) | set(names2))
            g1 = build_graph_deltacon(m1, names1, union_names)
            g2 = build_graph_deltacon(m2, names2, union_names)
            x = netrd.distance.DeltaCon().dist(g1, g2)
        elif dist_type == "NetworkGW":
            x = network_gw_dist(m1, m2, n_restarts=gw_restarts)
        else:
            raise ValueError(f"Unknown distance type: {dist_type}")

    return (i, j, x)


def pairwise_distance(vector_of_matrices, vector_of_names, dist_type, pairs=None, gw_restarts=GW_RESTARTS):
    """pairs: lista opzionale di (i, j) da calcolare -- se None, tutte le
    coppie i<j. Usata per restringere il calcolo entro famiglia (vedi main:
    confrontare modelli di famiglie diverse non ha senso per DeltaCon/
    NetworkGW dato quanto overlap di nomi/struttura serve perche' il
    confronto sia informativo, ed e' comunque enormemente piu' costoso)."""
    if pairs is None:
        pairs = [
            (i, j)
            for i in range(len(vector_of_matrices))
            for j in range(i + 1, len(vector_of_matrices))
        ]

    tasks = [
        (i, j, vector_of_matrices[i], vector_of_names[i], vector_of_matrices[j], vector_of_names[j],
         dist_type, gw_restarts)
        for i, j in pairs
    ]

    print(f"Computing {len(tasks)} pairwise distances for {dist_type}...")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=NUM_PROCESSES) as pool:
        results = list(tqdm(pool.imap(_run_distance_pair, tasks), total=len(tasks)))

    # Build distance matrix
    n = len(vector_of_matrices)
    distances = np.zeros((n, n))

    for i, j, value in results:
        distances[i][j] = value
        distances[j][i] = value

    print("Finished")
    return distances

def plot_heatmap(distances, path, family_boundaries=None, title="", size=None, family_names=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(distances, cmap='hot', interpolation='nearest')
    plt.colorbar(im)
    plt.title(f"Pairwise Distances Heatmap - {title}")
    if (size is not None):
        fig.set_size_inches(size[0], size[1])
    if family_names is not None:
        ax.set_xticks([(i+0.5)*(distances.shape[0]/len(family_names)) for i in range(len(family_names))])
        ax.set_yticks([(i+0.5)*(distances.shape[0]/len(family_names)) for i in range(len(family_names))])
        ax.set_xticklabels(family_names, rotation=90)
        ax.set_yticklabels(family_names)
    if family_boundaries is not None:
        for boundary in family_boundaries:
            # Add vertical lines
            ax.axvline(x=boundary - 0.5, color='white', linestyle='-', linewidth=1.5)
            # Add horizontal lines
            ax.axhline(y=boundary - 0.5, color='white', linestyle='-', linewidth=1.5)
    if (path is None):
        plt.show()
    else:
        plt.savefig(path)
        plt.close()

def _family_segments(n_items, boundaries):
    """(start, end) per ciascun blocco famiglia, dati gli indici di inizio-blocco
    (stessa convenzione di family_boundaries usata da plot_heatmap/plot_all_heatmaps)."""
    if boundaries is None:
        return [(0, n_items)]
    internal_boundaries = sorted(set(int(b) for b in boundaries if 0 < int(b) < n_items))
    edges = [0] + internal_boundaries + [n_items]
    return [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]


def within_between_distances(distances, family_boundaries):
    """
    R3.4.b rebuttal (reviewer 3): separa i valori del triangolo superiore
    (stesso di extract_pairwise_values) in due liste, within-family e
    between-family, usando gli stessi family_boundaries gia' passati a
    plot_heatmap/plot_all_heatmaps -- non serve nessun dato aggiuntivo,
    solo una diversa aggregazione di quello che gia' calcoliamo.
    """
    n_items = distances.shape[0]
    segments = _family_segments(n_items, family_boundaries)
    family_of = [0] * n_items
    for block_id, (start, end) in enumerate(segments):
        for idx in range(start, end):
            family_of[idx] = block_id

    within, between = [], []
    for i in range(n_items):
        for j in range(i + 1, n_items):
            (within if family_of[i] == family_of[j] else between).append(distances[i][j])
    return within, between


def plot_within_between(vector_of_distances, titles, family_boundaries, path):
    """
    R3.4.b rebuttal: un pannello per metrica, boxplot within-family vs
    between-family, con il rapporto tra le medie annotato nel titolo --
    complementare alle heatmap di Fig. 3/4, non le sostituisce.
    """
    n_metrics = len(vector_of_distances)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 6))
    axes = np.atleast_1d(axes)

    for ax, distances, title in zip(axes, vector_of_distances, titles):
        within, between = within_between_distances(distances, family_boundaries)
        ax.boxplot([within, between], tick_labels=["within-family", "between-family"])
        mean_within = float(np.mean(within)) if within else float("nan")
        mean_between = float(np.mean(between)) if between else float("nan")
        ratio = mean_within / mean_between if mean_between else float("nan")
        ax.set_title(f"{title}\nmean within/between ratio = {ratio:.3f}")
        ax.set_ylabel("Pairwise distance")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_all_heatmaps(vector_of_distances, path, titles=[], N_ROWS=2, N_COLS=3, family_boundaries=None, family_names=None, title=""):
    assert len(vector_of_distances) == len(titles), "Number of distance matrices must match number of titles"
    assert N_ROWS * N_COLS >= len(vector_of_distances), "Not enough subplots for all distance matrices"
    assert family_names is None or family_boundaries is not None, "family_boundaries must be provided when family_names is set"

    fig, axes = plt.subplots(
        N_ROWS,
        N_COLS,
        figsize=(N_COLS * 6, N_ROWS * 8),
    )
    axes = np.array(axes).flatten()

    for i, (distances, subplot_title) in enumerate(zip(vector_of_distances, titles)):
        ax = axes[i]
        im = ax.imshow(distances, cmap='hot', interpolation='nearest')
        fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.16)
        ax.set_title(subplot_title, fontsize=18, pad=10)

        if family_names is None:
            # Remove numeric ticks when no semantic labels are provided.
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            segments = _family_segments(distances.shape[0], family_boundaries)
            assert len(family_names) == len(segments), f"Number of family names must match number of families defined by boundaries. For {len(segments)} segments, expected {len(segments)} family names but got {family_names}."
            centers = [((start + end - 1) / 2.0) for start, end in segments]
            ax.set_xticks(centers)
            ax.set_yticks(centers)
            ax.xaxis.tick_top()
            ax.set_xticklabels(family_names, rotation=90)
            ax.set_yticklabels(family_names)
            ax.tick_params(axis='x', which='major', labeltop=True, labelbottom=False, labelsize=10, pad=2)
            ax.tick_params(axis='y', which='major', labelsize=10)

        if family_boundaries is not None:
            for boundary in family_boundaries:
                # Add vertical lines
                ax.axvline(x=boundary - 0.5, color='black', linestyle='-', linewidth=1.5)
                # Add horizontal lines
                ax.axhline(y=boundary - 0.5, color='black', linestyle='-', linewidth=1.5)

    # Remove empty subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    # Reserve a larger top band when family labels are shown on top of each heatmap.
    top_limit = 0.78 if family_names is not None else 0.88
    if title:
        fig.suptitle(title, fontsize=22, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, top_limit])
    else:
        fig.tight_layout()

    if path is None:
        plt.show()
    else:
        plt.savefig(path)
        plt.close()


def extract_pairwise_values(distances):
    """Valori distinti delle distanze a coppie: triangolo superiore, esclusa la diagonale (sempre 0, non e' una vera distanza)."""
    n = distances.shape[0]
    iu = np.triu_indices(n, k=1)
    return distances[iu]


def plot_violin_boxplot(vector_of_distances, titles, violin_path, boxplot_path):
    """
    R1.3.b rebuttal (reviewer 1): grafici riassuntivi complementari alle
    heatmap di Fig. 3/4 (che "are less immediately interpretable" per il
    reviewer) -- Fig. 5 (violin plot) e Fig. 6 (boxplot) della
    distribuzione delle distanze a coppie, una categoria per metrica.
    """
    data = [extract_pairwise_values(d) for d in vector_of_distances]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.violinplot(data, showmeans=True, showmedians=True)
    ax.set_xticks(range(1, len(titles) + 1))
    ax.set_xticklabels(titles, rotation=15)
    ax.set_ylabel("Pairwise distance")
    ax.set_title("Distribution of pairwise structural distances")
    plt.tight_layout()
    plt.savefig(violin_path)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot(data, tick_labels=titles)
    ax.set_ylabel("Pairwise distance")
    ax.set_title("Distribution of pairwise structural distances")
    plt.tight_layout()
    plt.savefig(boxplot_path)
    plt.close()


def test_shuffle(files, dist_type, n_shuffles=8, gw_restarts=GW_RESTARTS):
    family = []
    matrices = []
    names_list = []
    for index, f in enumerate(files):
        for _ in range(n_shuffles):
            with open(f"{f}.bnd", 'r') as bnd_file:
                with open(f"{f}.cfg", 'r') as cfg_file:
                    protocol = BooleanModel()
                    protocol.import_from_bnd(bnd_file, cfg_file)
                    protocol.to_conjunctive_form()
                    matrix, names = protocol.to_graph_matrix(shuffle_nodes=True)
                    matrices.append(matrix)
                    # stesso tag per tutte le shuffle dello STESSO file f: sono lo
                    # stesso modello, solo con l'ordine di dichiarazione rimescolato
                    # -- serve perche' l'unione dei nomi (DeltaCon) le riconosca
                    # come identiche, altrimenti il test di invarianza non e' fair.
                    names_list.append(tag_synthetic_names(names, f))
        family.append(index*n_shuffles)
    print(f"Running distances with {dist_type} for {len(matrices)} shuffled matrices...")
    distances = pairwise_distance(matrices, names_list, dist_type, gw_restarts=gw_restarts)
    return distances, family

def plot_from_results(path, type):
    distances = np.load(os.path.join(path, f"distances_{type}.npy"))
    family = []
    current_f = None; count=0
    f_names = []
    with open(os.path.join(path, f"distances_order_{type}.txt"), 'r') as f:
        for line in f:
            family_name = "/".join(line.split("/")[:-1])
            if (current_f != family_name):
                family.append(count)
                current_f = family_name
                f_names.append(current_f.split("/")[-1])
            count += 1
    f_names.append(current_f.split("/")[-1])
    family = family[1:]
    plot_heatmap(distances, None, family, type, (8, 6), f_names)
    return distances, family, f_names

def test_metrics(mutated_models_path, out_dir, gw_restarts, seed):
    import random
    rng = random.Random(seed)
    def get_one(dir_path):
        all_files = sorted([f for f in os.listdir(dir_path) if f.endswith(".bnd")])
        if len(all_files) == 0:
            raise ValueError(f"No .bnd models found in {dir_path}")
        idx = rng.randint(0, len(all_files)-1)
        return all_files[idx][:-4]
    list_of_dirs = sorted([d for d in os.listdir(mutated_models_path) if os.path.isdir(os.path.join(mutated_models_path, d))])
    models = [
        os.path.join(mutated_models_path, d, get_one(os.path.join(mutated_models_path, d))) for d in list_of_dirs
    ]
    def run_with(measure):
        with warnings.catch_warnings():
            distances, families = test_shuffle(models, dist_type=measure, n_shuffles=8, gw_restarts=gw_restarts)
            return distances, families
    distances, families = [], []
    for measure in DISTANCE_TYPES:
        d, f = run_with(measure)
        distances.append(d)
        families.append(f)
    plot_all_heatmaps(
        distances,
        os.path.join(out_dir, f"test_distances.png"),
        titles=[
            f"Static Distances with {type}" for type in DISTANCE_TYPES
        ],
        N_ROWS=1, N_COLS=3,
        family_boundaries=families[0],
        family_names=[l.replace("_", " ") for l in list_of_dirs],
        title="Distances between shuffled versions of one protocol by family"
    )

    # R3.4.b rebuttal: within-vs-between-family, complementare alla heatmap sopra (Fig. 3).
    plot_within_between(
        distances,
        titles=list(DISTANCE_TYPES),
        family_boundaries=families[0],
        path=os.path.join(out_dir, "test_distances_within_between.png"),
    )


def main():
    import os
    import random
    global NUM_PROCESSES

    parser = argparse.ArgumentParser(
        description='Calculate pairwise distances between protocol graph matrices'
    )
    parser.add_argument(
        'path',
        type=str,
        help='Path to directory containing protocol subdirectories'
    )
    parser.add_argument(
        'output_directory',
        type=str,
        help='Directory to save output distance matrices and heatmaps'
    )
    parser.add_argument(
        'num_processes',
        type=int,
        help='Number of processes to use for parallel computation'
    )
    parser.add_argument(
        'max_graphs',
        type=int,
        help='Maximum number of graphs per protocol type'
    )
    parser.add_argument(
        'gw_restarts',
        type=int,
        help='Random restarts for NetworkGW (non-convex problem; needed for practical permutation invariance)'
    )
    parser.add_argument(
        'distance_types',
        nargs='+',
        help=f'Distance metric types to calculate, among {DISTANCE_TYPES}'
    )
    parser.add_argument(
        '--seed',
        type=int,
        required=True,
        help='Seed for deterministic model subsampling and testing (config: STATIC_DISTANCE_SEED)'
    )

    args = parser.parse_args()

    path = os.path.abspath(args.path)
    NUM_PROCESSES = args.num_processes
    MAX_GRAPHS_PER_TYPE = args.max_graphs
    GW_RESTARTS_CLI = args.gw_restarts
    rng = random.Random(args.seed)

    dirs_in_path = sorted([
        d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
    ])
    files = []
    family = []

    out_dir = args.output_directory
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    print(
        "Computing distances in path:", path,
        "with", NUM_PROCESSES, "processes",
        "max graphs per type:", MAX_GRAPHS_PER_TYPE,
        "NetworkGW restarts:", GW_RESTARTS_CLI,
        "\nFound directories:", dirs_in_path,
        "\nWriting output in:", out_dir
    )
    for dir in dirs_in_path:
        dir_path = os.path.join(path, dir)
        files_ = sorted([f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f)) and f.endswith(".bnd")])
        files_ = [f[:-4] for f in files_]
        files_ = [os.path.join(dir_path, f) for f in files_]
        if MAX_GRAPHS_PER_TYPE != -1 and len(files_) > MAX_GRAPHS_PER_TYPE:
            rng.shuffle(files_)
            files_ = sorted(files_[:MAX_GRAPHS_PER_TYPE])
        files = files + files_
        family.append(len(files))


    test_metrics(path, out_dir, gw_restarts=GW_RESTARTS_CLI, seed=args.seed)

    matrices, names_list = [], []
    for f in files:
        m, names = get_matrix_from_path(f)
        matrices.append(m)
        names_list.append(names)

    # Tutte le coppie, cross-family incluso: nessuna delle tre metriche lo
    # richiede davvero. DeltaCon segue la prescrizione originale di Koutra et
    # al. per node set diversi ma sovrapposti (V = V1 union V2, nodi extra
    # trattati come singoletti -- footnote 1 del paper, non un'estensione
    # nostra); IM e NetworkGW sono alignment-free per costruzione. La sola
    # ragione per restringere sarebbe il costo computazionale (soprattutto
    # per NetworkGW coi riavvii, su 612 modelli), non la correttezza.
    n_pairs = len(matrices) * (len(matrices) - 1) // 2

    print(
        "Running distances", "with", NUM_PROCESSES, "processes",
        "for", len(matrices), "matrices,", n_pairs, "coppie totali (tutte, cross-family incluso)"
        )

    for dist_type in args.distance_types:
        if dist_type not in DISTANCE_TYPES:
            print(f"Unknown distance type: {dist_type} (expected one of {DISTANCE_TYPES})")
            continue
        print(dist_type)

        distances = pairwise_distance(matrices, names_list, dist_type,
                                      gw_restarts=GW_RESTARTS_CLI)
        np.save(os.path.join(out_dir,f"distances_{dist_type}.npy"), distances)
        with open(os.path.join(out_dir, f"distances_order_{dist_type}.txt"), 'w') as f:
            for file in files:
                f.write(f"{file}\n")
        plot_heatmap(distances, os.path.join(out_dir, f"distances_{dist_type}.png"), family)

    # Now create the last heatmap with all the distances together
    all_distances = []
    print("Plotting all heatmaps together...")
    for dist_type in args.distance_types:
        distances = np.load(os.path.join(out_dir, f"distances_{dist_type}.npy"))
        all_distances.append(distances)
    print(all_distances[0].shape)
    plot_all_heatmaps(
        all_distances,
        os.path.join(out_dir, f"distances_all.png"),
        titles=[
            f"Static Distances with {dist_type}" for dist_type in args.distance_types
        ],
        N_ROWS=1, N_COLS=3,
        title="Pairwise distance between models of the dataset",
        family_boundaries=family[:-1],
        family_names=[d.replace("_", " ") for d in dirs_in_path]
        )

    # R1.3.b rebuttal: Fig. 5 (violin) e Fig. 6 (boxplot), complementari alle heatmap sopra.
    plot_violin_boxplot(
        all_distances,
        titles=list(args.distance_types),
        violin_path=os.path.join(out_dir, "distances_violin.png"),
        boxplot_path=os.path.join(out_dir, "distances_boxplot.png"),
        )

    # R3.4.b rebuttal: within-vs-between-family, complementare alla heatmap sopra (Fig. 4).
    plot_within_between(
        all_distances,
        titles=list(args.distance_types),
        family_boundaries=family[:-1],
        path=os.path.join(out_dir, "distances_within_between.png"),
        )



if __name__ == "__main__":
    main()
