"""
clustering_candidates.py
------------------------
Candidati del clustering a due livelli (change two-level-signature-clustering,
spec structural-candidate-filter):

- livello 1: interfacce di un modello di base il cui input raggiunge tutti e 3
  gli output; conteggio esatto |V_b|, enumerazione completa quando |V_b| <= k,
  altrimenti estrazione seedata con rifiuto, prefix-stable;
- livello 2 (vedi sotto, draw_mutants): mutanti indipendenti dell'interfaccia.

Gira sul client (numpy disponibile), non sul nodo HPC.
"""

import hashlib
import json
import math
import os
import random
from itertools import permutations

import boolean_model_mutation as bmm
from boolean_model_mutation import (BooleanModel, INPUT_ROLE, OUTPUT_ROLES,
                                    input_path, reachable_from, reached_outputs,
                                    regulatory_edges)

ROLES = (INPUT_ROLE,) + OUTPUT_ROLES          # stesso ordine di make_generic()
RESERVED = {n for names in BooleanModel.INTERFACE_ALIASES.values() for n in names}


def derived_seed(*parts):
    """Seed intero a 64 bit, funzione fissa delle parti (es. INTERFACE_SEED, famiglia)."""
    text = ":".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def load_reference(reference_dir, family):
    """Il modello di riferimento della famiglia (<family>/<family>.bnd/.cfg)."""
    model = BooleanModel()
    base = os.path.join(reference_dir, family, family)
    with open(base + ".bnd") as bnd, open(base + ".cfg") as cfg:
        model.import_from_bnd(bnd, cfg)
    return model


def reference_families(reference_dir):
    """Le famiglie di riferimento (cartelle con <family>/<family>.bnd), in ordine alfabetico."""
    return sorted(f for f in os.listdir(reference_dir)
                  if os.path.isfile(os.path.join(reference_dir, f, f + ".bnd")))


class InterfaceSpace:
    """Lo spazio delle interfacce di un modello di riferimento, con le regole di make_generic().

    fixed: ruolo -> nodo gia' presente (nome o alias), riusato sempre.
    free:  nodi non riservati, nell'ordine del modello: i ruoli non fissi li
           prendono, distinti, in ordine input_sub, Survival, Apoptosis, NonACD.
    """

    def __init__(self, model):
        self.model = model
        self.edges = regulatory_edges(model)
        self.fixed = {}
        for role in ROLES:
            hit = next((n for n in BooleanModel.INTERFACE_ALIASES[role] if n in model.nodes), None)
            if hit is not None:
                self.fixed[role] = hit
        self.free = [n for n in model.nodes if n not in RESERVED]
        self.open_roles = [r for r in ROLES if r not in self.fixed]
        self._reach = {}

    def reach(self, source):
        if source not in self._reach:
            self._reach[source] = reachable_from(self.edges, source)
        return self._reach[source]

    def outputs_reached(self, assignment):
        """O(G) per l'assegnazione ruolo -> nodo sorgente, nei nomi dei ruoli."""
        r = self.reach(assignment[INPUT_ROLE])
        return {role for role in OUTPUT_ROLES if assignment[role] in r}

    def is_valid(self, assignment):
        return len(self.outputs_reached(assignment)) == 3

    def _inputs(self):
        return [self.fixed[INPUT_ROLE]] if INPUT_ROLE in self.fixed else list(self.free)

    def count_valid(self):
        """|V_b| esatto: per ogni input, disposizioni dei ruoli di output liberi dentro il suo reach."""
        open_outputs = [r for r in OUTPUT_ROLES if r not in self.fixed]
        fixed_outputs = [self.fixed[r] for r in OUTPUT_ROLES if r in self.fixed]
        total = 0
        for i in self._inputs():
            r = self.reach(i)
            if not all(f in r for f in fixed_outputs):
                continue
            pool_in_reach = sum(1 for c in self.free if c != i and c in r)
            total += math.perm(pool_in_reach, len(open_outputs))
        return total

    def enumerate_valid(self):
        """Tutte le interfacce valide, in ordine canonico (ordine dei nodi nel modello)."""
        open_outputs = [r for r in OUTPUT_ROLES if r not in self.fixed]
        out = []
        for i in self._inputs():
            r = self.reach(i)
            pool = [c for c in self.free if c != i and c in r]
            for combo in permutations(pool, len(open_outputs)):
                a = dict(self.fixed)
                a[INPUT_ROLE] = i
                a.update(zip(open_outputs, combo))
                if self.is_valid(a):
                    out.append({role: a[role] for role in ROLES})
        return out

    def random_assignment(self, rng):
        """Un'estrazione come make_generic(): ogni ruolo libero, in ordine, un nodo libero non ancora usato."""
        a, used = dict(self.fixed), set()
        for role in ROLES:
            if role in a:
                continue
            choices = [n for n in self.free if n not in used]
            node = choices[rng.randrange(len(choices))]
            a[role] = node
            used.add(node)
        return {role: a[role] for role in ROLES}


def draw_interfaces(model, family, m, k, interface_seed):
    """Candidati interfaccia di una famiglia (spec structural-candidate-filter).

    Ritorna un dict pronto per il JSON: seed, |V_b|, se tutte prese, e la lista
    dei candidati con draw_index, assegnazione e O(G). Prefix-stable: con m
    piu' grande i primi m restano gli stessi.
    """
    space = InterfaceSpace(model)
    n_valid = space.count_valid()
    seed = derived_seed(interface_seed, family)
    record = {"family": family, "interface_seed": interface_seed, "derived_seed": seed,
              "n_valid": n_valid, "k": k, "m": m, "fixed_roles": space.fixed}
    if n_valid <= k:
        chosen = space.enumerate_valid()
        if len(chosen) != n_valid:
            raise RuntimeError(f"{family}: enumerated {len(chosen)} valid interfaces, counted {n_valid}")
        record["take_all"] = True
        record["attempts"] = None
    else:
        if n_valid < m:
            raise ValueError(f"{family}: only {n_valid} valid interfaces, cannot draw m={m} distinct ones")
        rng = random.Random(seed)
        seen, chosen, attempts = set(), [], 0
        while len(chosen) < m:
            attempts += 1
            a = space.random_assignment(rng)
            key = tuple(a[r] for r in ROLES)
            if key in seen:
                continue
            seen.add(key)
            if space.is_valid(a):
                chosen.append(a)
        record["take_all"] = False
        record["attempts"] = attempts
    record["candidates"] = [
        {"draw_index": i, "id": interface_id(family, i), "assignment": a,
         "outputs_reached": sorted(space.outputs_reached(a))}
        for i, a in enumerate(chosen)]
    return record


def interface_id(family, draw_index):
    return f"{family}__I{draw_index:03d}"


def build_generic(reference_model_loader, assignment):
    """Il modello generico per un'assegnazione (make_generic con assignment esplicito)."""
    model = reference_model_loader()
    model.make_generic(assignment=assignment)
    return model


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Livello 2: mutanti di un'interfaccia
# ---------------------------------------------------------------------------

def mutant_id(interface, draw_index):
    return f"{interface}__M{draw_index:03d}"


def node_rules(model):
    """{nodo: testo della regola (logic, rate_up, rate_down)}: base del confronto per V_mod."""
    return {name: tuple(e.export() if e is not None else None for e in (n.logic, n.up, n.down))
            for name, n in model.nodes.items()}


def model_hash(model):
    """Hash canonico: regole e stati iniziali ordinati per nodo, parametri ordinati."""
    rules = sorted((name, r, str(model.nodes[name].value)) for name, r in node_rules(model).items())
    params = sorted((k, str(v.value)) for k, v in model.variables.items())
    return hashlib.sha256(json.dumps([rules, params]).encode()).hexdigest()


def log_uniform_int(rng, lo, hi):
    return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))


def load_model_files(base):
    model = BooleanModel()
    with open(base + ".bnd") as bnd, open(base + ".cfg") as cfg:
        model.import_from_bnd(bnd, cfg)
    return model


FILTER_VERSION = 2          # 2 = confronto LOGICO delle regole (change budget-batch-maxmin-selection)


def draw_mutants(interface_base, interface, out_dir, m, mutation_seed, mutation_probs,
                 min_mutations, max_mutations, max_created_nodes, log=print, state=None, max_attempts=None,
                 canon_max_vars=None):
    """Candidati mutanti di un'interfaccia (spec structural-candidate-filter).

    interface_base: percorso senza estensione del .bnd/.cfg generico dell'interfaccia.
    Ogni tentativo j e' indipendente: n e la sequenza delle mutazioni vengono da
    seed = derived_seed(mutation_seed, interface, j), per random (n) e per
    np.random (operatori, come in mutate()). I primi m tentativi accettati, in
    ordine di j, sono i candidati: prefix-stable. I modelli accettati vengono
    scritti in out_dir come <mutant id>.bnd/.cfg (un file gia' presente non si riscrive:
    il contenuto e' lo stesso, il tentativo e' deterministico).

    state (change level2-campaign): il record di una chiamata precedente sulla stessa
    interfaccia e con gli stessi parametri. L'estrazione riprende dal tentativo
    state["attempts"] con seen = {hash del genitore} + hash accettati: i tentativi sono
    indipendenti e il controllo dei duplicati vede solo gli accettati, quindi il risultato
    e' identico a un'estrazione da zero della stessa lunghezza.
    max_attempts: tetto ai tentativi di QUESTA chiamata. Se lo si raggiunge prima di m
    accettati, il record ha exhausted = True e tiene gli accettati fin li'.

    Filtro versione 2 (change budget-batch-maxmin-selection, spec structural-candidate-
    filter): V_mod, duplicati e grafo usano la forma CANONICA delle regole (variabili
    essenziali + tabella di verita' con la semantica di MaBoSS, bmm.node_canon), quindi
    due regole logicamente uguali scritte in modo diverso contano come uguali. Una regola
    con piu' di canon_max_vars variabili (default bmm.CANON_MAX_VARS) si confronta come
    testo: il numero di questi nodi e' in canon_fallback. Uno stato salvato con un'altra
    versione del filtro non si estende.
    """
    import numpy as np
    import tempfile

    bmm.MUTATION_P = list(mutation_probs)
    parent = load_model_files(interface_base)
    parent_canon = bmm.canon_rules(parent, canon_max_vars)
    parent_rules = parent_canon[0]
    parent_path = input_path(parent, bmm.logical_edges(parent, canon_max_vars, parent_rules))
    seen = {bmm.canon_hash(parent, canon_max_vars, parent_canon)[0]}
    os.makedirs(out_dir, exist_ok=True)
    rejected = {"off_path": 0, "lost_output": 0, "duplicate": 0, "mutation_error": 0}
    candidates, attempt = [], 0
    if state is not None:
        if state.get("filter_version", 1) != FILTER_VERSION:
            raise ValueError(f"[{interface}] draw state has filter_version {state.get('filter_version', 1)}, "
                             f"expected {FILTER_VERSION}: it cannot be extended")
        for key, value in (("interface", interface), ("mutation_seed", mutation_seed),
                           ("mutation_probs", list(mutation_probs)), ("min_mutations", min_mutations),
                           ("max_mutations", max_mutations), ("max_created_nodes", max_created_nodes)):
            if state.get(key) != value:
                raise ValueError(f"[{interface}] draw state has {key} = {state.get(key)!r}, expected {value!r}")
        candidates = [dict(c) for c in state["candidates"]]
        attempt = int(state["attempts"])
        rejected = dict(state["rejected"])
        seen |= {c["hash"] for c in candidates}
    first_attempt = attempt
    exhausted = False
    with tempfile.TemporaryDirectory() as tmp:
        while len(candidates) < m:
            if max_attempts is not None and attempt - first_attempt >= max_attempts:
                exhausted = True
                break
            seed = derived_seed(mutation_seed, interface, attempt)
            rng = random.Random(seed)
            n = log_uniform_int(rng, min_mutations, max_mutations)
            np.random.seed(seed % (2 ** 32))
            try:
                n_added, counts = bmm.mutate(interface_base, tmp, n, 0, max_created_nodes)
                child = load_model_files(os.path.join(tmp, "tmp_boolean_model"))
            except Exception as e:                       # operatore non applicabile a questo modello
                rejected["mutation_error"] += 1
                log(f"[{interface}] attempt {attempt}: mutation error {type(e).__name__}: {e}")
                attempt += 1
                continue
            child_canon = bmm.canon_rules(child, canon_max_vars)
            child_rules = child_canon[0]
            v_mod = sorted(name for name, r in child_rules.items() if parent_rules.get(name) != r)
            edges = bmm.logical_edges(child, canon_max_vars, child_rules)
            reached = reached_outputs(child, edges)
            h, n_fallback = bmm.canon_hash(child, canon_max_vars, child_canon)
            if not set(v_mod) & (parent_path | input_path(child, edges)):
                rejected["off_path"] += 1
            elif len(reached) != 3:
                rejected["lost_output"] += 1
            elif h in seen:
                rejected["duplicate"] += 1
            else:
                seen.add(h)
                idx = len(candidates)
                mid = mutant_id(interface, idx)
                if not os.path.isfile(os.path.join(out_dir, mid + ".bnd")):
                    bmm.save_to_file(child, os.path.join(out_dir, mid))
                candidates.append({
                    "draw_index": idx, "id": mid, "attempt": attempt, "seed": seed,
                    "n_mutations": n, "mutation_counts": counts, "created_nodes": n_added,
                    "v_mod": v_mod, "outputs_reached": sorted(reached), "hash": h,
                    "canon_fallback": n_fallback})
            attempt += 1
    return {"interface": interface, "mutation_seed": mutation_seed, "m": m,
            "mutation_probs": list(mutation_probs), "min_mutations": min_mutations,
            "max_mutations": max_mutations, "max_created_nodes": max_created_nodes,
            "attempts": attempt, "rejected": rejected, "candidates": candidates, "exhausted": exhausted,
            "filter_version": FILTER_VERSION, "canon_max_vars": canon_max_vars or bmm.CANON_MAX_VARS}
