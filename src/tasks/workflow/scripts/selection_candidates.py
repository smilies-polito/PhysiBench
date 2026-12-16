"""
selection_candidates.py
------------------------
Candidates of the two-level clustering (change two-level-signature-clustering,
spec structural-candidate-filter):

- level 1: interfaces of a base model whose input reaches all 3
  outputs; exact count |V_b|, full enumeration when |V_b| <= k,
  otherwise seeded draw with rejection, prefix-stable;
- level 2 (see below, draw_mutants): independent mutants of the interface.

Runs on the client (numpy available), not on the HPC node.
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

ROLES = (INPUT_ROLE,) + OUTPUT_ROLES          # same order as make_generic()
RESERVED = {n for names in BooleanModel.INTERFACE_ALIASES.values() for n in names}


def derived_seed(*parts):
    """64-bit integer seed, fixed function of the parts (e.g. INTERFACE_SEED, family)."""
    text = ":".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def load_reference(reference_dir, family):
    """The reference model of the family (<family>/<family>.bnd/.cfg)."""
    model = BooleanModel()
    base = os.path.join(reference_dir, family, family)
    with open(base + ".bnd") as bnd, open(base + ".cfg") as cfg:
        model.import_from_bnd(bnd, cfg)
    return model


def reference_families(reference_dir):
    """The reference families (folders with <family>/<family>.bnd), in alphabetical order."""
    return sorted(f for f in os.listdir(reference_dir)
                  if os.path.isfile(os.path.join(reference_dir, f, f + ".bnd")))


class InterfaceSpace:
    """The space of the interfaces of a reference model, with the rules of make_generic().

    fixed: role -> node already present (name or alias), always reused.
    free:  non-reserved nodes, in the order of the model: the non-fixed roles take them,
           distinct, in the order input_sub, Survival, Apoptosis, NonACD.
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
        """O(G) for the assignment role -> source node, in the names of the roles."""
        r = self.reach(assignment[INPUT_ROLE])
        return {role for role in OUTPUT_ROLES if assignment[role] in r}

    def is_valid(self, assignment):
        return len(self.outputs_reached(assignment)) == 3

    def _inputs(self):
        return [self.fixed[INPUT_ROLE]] if INPUT_ROLE in self.fixed else list(self.free)

    def count_valid(self):
        """Exact |V_b|: for each input, arrangements of the free output roles inside its reach."""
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
        """All the valid interfaces, in canonical order (order of the nodes in the model)."""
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
        """A draw like make_generic(): each free role, in order, a free node not yet used."""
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
    """Interface candidates of a family (spec structural-candidate-filter).

    Returns a dict ready for JSON: seed, |V_b|, whether all were taken, and the list
    of the candidates with draw_index, assignment and O(G). Prefix-stable: with a larger
    m the first m stay the same.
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
    """The generic model for an assignment (make_generic with explicit assignment)."""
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
# Level 2: mutants of an interface
# ---------------------------------------------------------------------------

def mutant_id(interface, draw_index):
    return f"{interface}__M{draw_index:03d}"


def node_rules(model):
    """{node: text of the rule (logic, rate_up, rate_down)}: basis of the comparison for V_mod."""
    return {name: tuple(e.export() if e is not None else None for e in (n.logic, n.up, n.down))
            for name, n in model.nodes.items()}


def model_hash(model):
    """Canonical hash: rules and initial states sorted by node, parameters sorted."""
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


FILTER_VERSION = 2          # 2 = LOGICAL comparison of the rules (change budget-batch-maxmin-selection)


def draw_mutants(interface_base, interface, out_dir, m, mutation_seed, mutation_probs,
                 min_mutations, max_mutations, max_created_nodes, log=print, state=None, max_attempts=None,
                 canon_max_vars=None):
    """Mutant candidates of an interface (spec structural-candidate-filter).

    interface_base: path without extension of the generic .bnd/.cfg of the interface.
    Each attempt j is independent: n and the sequence of the mutations come from
    seed = derived_seed(mutation_seed, interface, j), for random (n) and for
    np.random (operators, as in mutate()). The first m accepted attempts, in
    order of j, are the candidates: prefix-stable. The accepted models are
    written in out_dir as <mutant id>.bnd/.cfg (a file already present is not rewritten:
    the content is the same, the attempt is deterministic).

    state (change level2-campaign): the record of a previous call on the same
    interface and with the same parameters. The draw resumes from the attempt
    state["attempts"] with seen = {hash of the parent} + accepted hashes: the attempts are
    independent and the duplicate check sees only the accepted ones, so the result
    is identical to a draw from scratch of the same length.
    max_attempts: cap on the attempts of THIS call. If it is reached before m
    are accepted, the record has exhausted = True and keeps the accepted ones up to there.

    Filter version 2 (change budget-batch-maxmin-selection, spec structural-candidate-
    filter): V_mod, duplicates and graph use the CANONICAL form of the rules (essential
    variables + truth table with the MaBoSS semantics, bmm.node_canon), so
    two logically equal rules written differently count as equal. A rule
    with more than canon_max_vars variables (default bmm.CANON_MAX_VARS) is compared as
    text: the number of these nodes is in canon_fallback. A state saved with another
    version of the filter is not extended.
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
            except Exception as e:                       # operator not applicable to this model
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
