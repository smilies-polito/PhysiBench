"""
resource_characterization.py
------------------------------
Risponde a R1.2.a E R1.4.a della rebuttal letter (reviewer 1): calcola
statistiche strutturali per ogni modello Boolean del pool mutato
(dimensione rete, grado dei nodi, diversita' delle regole logiche, numero
di mutazioni applicate), confrontando modelli tenuti/scartati dall'offline
filtering, e -- se si passa --sampling-dir -- statistiche aggregate sugli
output di simulazione della fase di sampling (215 contesti), per modello.
Scrive un CSV, una riga per modello.

R1.2.a -- "Technical validation should better characterize the resource":
  - "distributions of network size"                  -> colonna num_nodes
  - "distributions of node degrees"                   -> colonne *_in_degree/*_out_degree
  - "diversity of logical rules"                       -> colonne op_*/ternary_count/logic_depth
  - "summary statistics ... selected versus discarded" -> colonna retained (confronta i due gruppi)
  - "variability across model families"                -> colonna family (da aggregare a valle)
  - "distributions of simulation outputs"              -> colonne <funzione>_mean/_std/_cv,
    SOLO se --sampling-dir e' passato (vedi aggregate_simulation_outputs sotto).

R1.4.a -- "Additional information on dataset representativeness":
  - "How much do network sizes vary?"                        -> colonna num_nodes (= R1.2.a)
  - "How many mutations are typically introduced?"            -> colonna n_mutations (vedi
    load_mutation_counts: richiede che create_boolean_variants.py abbia gia' scritto
    mutation_counts.jsonl -- NON recuperabile per pool generati prima di questa modifica)
  - "How balanced are the seven source-model families?"       -> colonna family (= R1.2.a)
  - "Does the mutation procedure introduce systematic biases?" -> NON operazionalizzato qui
    (troppo aperto senza indicazioni piu' precise su quale bias cercare -- i dati per
    esplorarlo a valle ci sono tutti in questo CSV, family/n_mutations/num_nodes/retained).

NOTA IMPORTANTE sulla parte simulation-outputs: e' scritta seguendo esattamente
la stessa convenzione di lettura di subjects.csv/{i}_evaluation_step_*.csv gia'
usata in sensitivity_analysis.ipynb (stesso modo di trovare l'ultimo step
disponibile per soggetto, stesso schema di sostituzione dei NaN con la media
di colonna) -- ma non e' stata ancora testata su un output di pipeline reale
(nessun dato di sampling disponibile in locale al momento della scrittura).
Va verificata alla prima esecuzione vera.

Uso:
    python resource_characterization.py \
        --mutated-pool <mutated_boolean_models_dir> \
        --filtered-pool <filtered_output_dir_flattened> \
        --output-csv <output>/model_characterization.csv \
        [--sampling-dir <sampling_dir>]
"""

import argparse
import csv
import json
import os
import numpy as np
from collections import Counter

from boolean_model_mutation import BooleanModel, Operator, TernaryOperator, Node


def load_model(bnd_path: str, cfg_path: str) -> BooleanModel:
    with open(bnd_path, "r") as bnd_file, open(cfg_path, "r") as cfg_file:
        model = BooleanModel()
        model.import_from_bnd(bnd_file, cfg_file)
    return model


EVAL_FUNCTION_NAMES = [
    "AliveCells", "Circular", "Circular_WT_DISTRIBUTION", "Squared",
    "Squared_WT_DISTRIBUTION", "Circular_2", "Circular_2_WT_DISTRIBUTION",
    "Squared_2", "Squared_2_WT_DISTRIBUTION",
]


def load_subjects(sampling_dir: str):
    """(subject_idx, family, variant_id) per ogni riga di subjects.csv -- stesso formato di Subjects.toCSV()/fromCSV() in offline_sampling.py: i,type,center0,center1,density,cell_type,mode,length,family,model."""
    subjects = []
    path = os.path.join(sampling_dir, "subjects.csv")
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 10:
                continue
            subjects.append((int(parts[0]), parts[8], parts[9]))
    return subjects


def load_subject_evaluations(sampling_dir: str, subject_idx: int):
    """
    Ultimo {subject_idx}_evaluation_step_N.csv disponibile (stessa ricerca
    dell'ultimo step di sensitivity_analysis.ipynb, cella 5) -> lista di righe
    [f1..f9] (una per contesto), o None se il soggetto non ha output.
    """
    # Indice piu' alto presente, non scansione sequenziale da 1: il file e'
    # nominato con l'indice del frame finale di PhysiCell (36 con le
    # impostazioni attuali), quindi un ciclo che si ferma al primo mancante
    # non lo troverebbe. Ed era fragile anche prima: se fosse mancato uno
    # step intermedio avrebbe letto in silenzio quello precedente.
    import glob as _glob, re as _re
    candidates = []
    for path in _glob.glob(os.path.join(sampling_dir, f"{subject_idx}_evaluation_step_*.csv")):
        m = _re.fullmatch(rf"{subject_idx}_evaluation_step_(\d+)\.csv", os.path.basename(path))
        if m:
            candidates.append((int(m.group(1)), path))
    last_path = max(candidates)[1] if candidates else None
    if last_path is None:
        return None

    rows = []
    with open(last_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            try:
                rows.append([float(x) for x in row])
            except ValueError:
                rows.append([float("nan")] * len(row))
    return rows if rows else None


def aggregate_simulation_outputs(sampling_dir: str):
    """
    Per ogni modello (family, variant_id), concatena le righe [contesto x 9
    funzioni] di tutti i soggetti che lo riguardano (get_random_vector puo'
    generare piu' di un soggetto per modello), sostituisce i NaN con la
    media di colonna (stessa logica della cella 7 del notebook, applicata
    qui dopo l'aggregazione per modello invece che per singolo soggetto), e
    ritorna {(family, variant_id): {colonna: valore}} con mean/std/cv per
    funzione di valutazione + n_contexts_observed.
    """
    subjects = load_subjects(sampling_dir)
    rows_by_model = {}
    for idx, family, variant_id in subjects:
        rows = load_subject_evaluations(sampling_dir, idx)
        if rows is None:
            continue
        rows_by_model.setdefault((family, variant_id), []).extend(rows)

    result = {}
    for key, rows in rows_by_model.items():
        arr = np.array(rows, dtype=float)
        for j in range(arr.shape[1]):
            col = arr[:, j]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                avg = np.nanmean(col)
                col[nan_mask] = 0.0 if np.isnan(avg) else avg

        stats = {"n_contexts_observed": arr.shape[0]}
        for j, fname in enumerate(EVAL_FUNCTION_NAMES[:arr.shape[1]]):
            col = arr[:, j]
            mean = float(np.mean(col))
            std = float(np.std(col))
            stats[f"{fname}_mean"] = mean
            stats[f"{fname}_std"] = std
            stats[f"{fname}_cv"] = (std / mean) if mean != 0 else 0.0
        result[key] = stats
    return result


def load_retained_set(filtered_pool_dir: str):
    """
    Legge variant_models_manifest.json (scritto da sensitivity_analysis.ipynb)
    e ritorna l'insieme delle (family, variant_id) tenute dopo l'offline
    filtering. Se il manifest non esiste, ritorna un insieme vuoto (nessun
    modello risultera' "retained") e stampa un avviso, invece di fallire --
    utile per poter testare lo script anche senza la parte finale della
    pipeline gia' pronta.
    """
    manifest_path = os.path.join(filtered_pool_dir, "variant_models_manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"⚠️ Manifest non trovato ({manifest_path}): tutti i modelli saranno marcati come non-retained.")
        return set()
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    return {(entry["reference_model"], entry["variant_ID"]) for entry in manifest}


def load_mutation_counts(mutated_pool_dir: str):
    """
    Legge mutated_boolean_models_dir/mutation_counts.jsonl (scritto da
    create_boolean_variants.py ad ogni candidato ACCETTATO, per R1.4.a:
    "how many mutations are typically introduced") e ritorna
    {(family, variant_id): n_mutations}.

    Un modello assente da questo file NON e' un errore: i modelli generici
    di partenza (i "seed" copiati dal base pool, prima di qualunque
    mutazione -- tipicamente V0..V{NUM_GENERICS_BY_FAMILY-1} per famiglia)
    non passano mai dal blocco di accettazione in run(), quindi hanno
    legittimamente 0 mutazioni: main() li tratta cosi', non li scarta.

    Se il pool e' stato generato PRIMA che questo tracking venisse
    aggiunto, il file semplicemente non esiste: si ritorna un dict vuoto e
    tutti i modelli risultano "0 mutazioni" nel CSV -- da rigenerare il
    pool se serve il dato vero per quei modelli.
    """
    log_path = os.path.join(mutated_pool_dir, "mutation_counts.jsonl")
    if not os.path.isfile(log_path):
        print(f"⚠️ {log_path} non trovato: n_mutations sara' 0 per tutti i modelli (pool generato prima di questo tracking?).")
        return {}
    counts = {}
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            counts[(entry["family"], entry["variant_id"])] = entry["n_mutations"]
    return counts


def _logic_depth(node) -> int:
    """Profondita' massima dell'albero della logica (0 per un nodo foglia/None)."""
    if node is None or isinstance(node, Node):
        return 0
    if isinstance(node, Operator):
        children = [node.node_1] if node.node_2 is None else [node.node_1, node.node_2]
        return 1 + max((_logic_depth(c) for c in children), default=0)
    if isinstance(node, TernaryOperator):
        return 1 + max(_logic_depth(node.node_1), _logic_depth(node.node_2), _logic_depth(node.node_3))
    return 0  # Parameter, Symbol, o altri tipi foglia


def _count_operators(node, counter: Counter) -> None:
    """Conta ricorsivamente gli operatori usati nell'albero della logica."""
    if node is None or isinstance(node, Node):
        return
    if isinstance(node, Operator):
        counter[node.operator] += 1
        _count_operators(node.node_1, counter)
        if node.node_2 is not None:
            _count_operators(node.node_2, counter)
        return
    if isinstance(node, TernaryOperator):
        counter["ternary"] += 1
        _count_operators(node.node_1, counter)
        _count_operators(node.node_2, counter)
        _count_operators(node.node_3, counter)


OPERATOR_COLUMNS = ["&", "|", "!", "+", "-", "*", "/", "ternary"]


def characterize_model(model: BooleanModel) -> dict:
    num_nodes = len(model.nodes)
    node_names = list(model.nodes.keys())
    index = {name: i for i, name in enumerate(node_names)}

    in_degree = [0] * num_nodes
    out_degree = [0] * num_nodes
    op_counts = Counter()
    depths = []

    def collect_deps(logic, seen):
        """Nomi di nodo referenziati nella logica (per il grado), senza doppio conteggio."""
        if logic is None or isinstance(logic, Node):
            if isinstance(logic, Node) and logic.name in index:
                seen.add(logic.name)
            return
        if isinstance(logic, Operator):
            collect_deps(logic.node_1, seen)
            if logic.node_2 is not None:
                collect_deps(logic.node_2, seen)
            return
        if isinstance(logic, TernaryOperator):
            collect_deps(logic.node_1, seen)
            collect_deps(logic.node_2, seen)
            collect_deps(logic.node_3, seen)

    for name, node in model.nodes.items():
        i = index[name]
        depths.append(_logic_depth(node.logic))
        _count_operators(node.logic, op_counts)

        deps = set()
        collect_deps(node.logic, deps)
        deps.discard(name)  # auto-riferimento (es. "logic = TNF" su TNF stesso) non e' un arco
        in_degree[i] = len(deps)
        for dep_name in deps:
            out_degree[index[dep_name]] += 1

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    row = {
        "num_nodes": num_nodes,
        "mean_in_degree": mean(in_degree),
        "max_in_degree": max(in_degree, default=0),
        "mean_out_degree": mean(out_degree),
        "max_out_degree": max(out_degree, default=0),
        "mean_logic_depth": mean(depths),
        "max_logic_depth": max(depths, default=0),
    }
    for op in OPERATOR_COLUMNS:
        key = {"&": "op_and", "|": "op_or", "!": "op_not", "+": "op_plus",
               "-": "op_minus", "*": "op_mult", "/": "op_div", "ternary": "op_ternary"}[op]
        row[key] = op_counts.get(op, 0)
    return row


def main():
    parser = argparse.ArgumentParser(description="Caratterizzazione strutturale del pool di modelli (R1.2.a)")
    parser.add_argument("--mutated-pool", required=True, help="mutated_boolean_models_dir (tutti i candidati)")
    parser.add_argument("--filtered-pool", required=True, help="filtered_output_dir_flattened (modelli tenuti dopo offline filtering)")
    parser.add_argument("--output-csv", required=True, help="Path del CSV di output")
    parser.add_argument("--sampling-dir", default=None,
                         help="sampling_dir (fase 1): se passato, aggiunge mean/std/cv per funzione di valutazione, per modello")
    args = parser.parse_args()

    retained_set = load_retained_set(args.filtered_pool)
    print(f"Modelli tenuti dopo offline filtering (dal manifest): {len(retained_set)}")

    mutation_counts = load_mutation_counts(args.mutated_pool)
    print(f"Conteggi mutazioni trovati per {len(mutation_counts)} modelli (i modelli generici di partenza, mai mutati, non compaiono e valgono 0).")

    sim_outputs = {}
    if args.sampling_dir:
        sim_outputs = aggregate_simulation_outputs(args.sampling_dir)
        print(f"Output di simulazione aggregati per {len(sim_outputs)} modelli (da {args.sampling_dir}).")

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    fieldnames = ["family", "variant_id", "retained", "num_nodes", "n_mutations",
                  "mean_in_degree", "max_in_degree", "mean_out_degree", "max_out_degree",
                  "mean_logic_depth", "max_logic_depth",
                  "op_and", "op_or", "op_not", "op_plus", "op_minus", "op_mult", "op_div", "op_ternary"]
    sim_output_fieldnames = ["n_contexts_observed"] + [
        f"{fname}_{stat}" for fname in EVAL_FUNCTION_NAMES for stat in ("mean", "std", "cv")
    ]
    if args.sampling_dir:
        fieldnames = fieldnames + sim_output_fieldnames

    n_written = 0
    n_errors = 0
    with open(args.output_csv, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        families = sorted(
            f for f in os.listdir(args.mutated_pool)
            if os.path.isdir(os.path.join(args.mutated_pool, f))
        )
        for family in families:
            family_dir = os.path.join(args.mutated_pool, family)
            variant_ids = sorted(
                fname[:-4] for fname in os.listdir(family_dir) if fname.endswith(".bnd")
            )
            for variant_id in variant_ids:
                bnd_path = os.path.join(family_dir, f"{variant_id}.bnd")
                cfg_path = os.path.join(family_dir, f"{variant_id}.cfg")
                if not os.path.isfile(cfg_path):
                    print(f"⚠️ Manca {cfg_path}, salto {family}/{variant_id}")
                    n_errors += 1
                    continue
                try:
                    model = load_model(bnd_path, cfg_path)
                    row = characterize_model(model)
                except Exception as e:
                    print(f"⚠️ Errore su {family}/{variant_id}: {e}")
                    n_errors += 1
                    continue
                row["family"] = family
                row["variant_id"] = variant_id
                row["retained"] = (family, variant_id) in retained_set
                row["n_mutations"] = mutation_counts.get((family, variant_id), 0)
                if args.sampling_dir:
                    model_sim_stats = sim_outputs.get((family, variant_id))
                    if model_sim_stats is not None:
                        row.update(model_sim_stats)
                    # se il modello non ha soggetti campionati (es. escluso dal pool
                    # al momento del sampling), le colonne restano vuote nel CSV.
                writer.writerow(row)
                n_written += 1

    print(f"Scritte {n_written} righe in {args.output_csv} ({n_errors} modelli saltati per errori).")


if __name__ == "__main__":
    main()
