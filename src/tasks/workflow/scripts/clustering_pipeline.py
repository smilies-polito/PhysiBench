"""
clustering_pipeline.py
----------------------
Punto d'ingresso delle rule del clustering a due livelli (change
two-level-signature-clustering). Un sottocomando per rule:

  interface-candidates --family F      candidati interfaccia (livello 1)
  interface-simulation --family F      ripetizioni a runtime sull'HPC
  interface-selection  --family F      k-center + medoidi (o tutte, se |V_b| <= k)
  mutant-candidates    --interface I   candidati mutanti (livello 2)
  mutant-simulation    --interface I
  mutant-selection     --interface I
  clustered-pool                       pool finale nel layout esistente + report fra rami
  level1-report                        report fra rami dopo il livello 1

Tutti leggono lo stesso config.yaml (--config) e scrivono sotto
clustering_output_dir: level1/<famiglia>/, level2/<interfaccia>/.
"""

import argparse
import dataclasses
import json
import os
import shutil
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boolean_model_mutation as bmm
import clustering_candidates as cc
import clustering_hpc as ch
import clustering_selection as cs
from simulation_model_protocol import SimulationParameters


# --------------------------------------------------------------------------- configurazione

class Cfg:
    def __init__(self, path):
        with open(path) as f:
            self.c = yaml.safe_load(f)
        base = os.path.dirname(os.path.abspath(path))
        # i percorsi del config sono relativi a src/tasks (dove gira Snakemake)
        self.root = os.path.dirname(base)

    def path(self, key):
        return os.path.normpath(os.path.join(self.root, self.c[key]))

    def __getitem__(self, key):
        return self.c[key]

    @property
    def out(self):
        return self.path("clustering_output_dir")

    @property
    def ref(self):
        return self.path("source_boolean_models_dir")

    @property
    def k1(self):
        return int(self.c["NUM_GENERICS_BY_FAMILY"])

    @property
    def m1(self):
        return int(self.c["CLUSTERING_M_FACTOR"]) * self.k1


def level2_quota(cfg):
    """(I, k2, M2): I contato strutturalmente su TUTTE le famiglie di riferimento, non su quelle in lista."""
    k1 = cfg.k1
    total = 0
    for fam in cc.reference_families(cfg.ref):
        total += min(k1, cc.InterfaceSpace(cc.load_reference(cfg.ref, fam)).count_valid())
    k2 = int(round(cfg["target_number_of_models"] / total))
    return total, k2, int(cfg["CLUSTERING_M_FACTOR"]) * k2


def sim_params_dict():
    if os.environ.get("PHYSIBENCH_LEGACY") == "1":
        raise RuntimeError("PHYSIBENCH_LEGACY=1 is set: the clustering must run with the default simulator settings")
    sp = SimulationParameters.get_test_defaults()
    if sp.max_time != 2160 or sp.save_interval != 60:
        raise RuntimeError(f"expected max_time 2160 / save_interval 60 (37 frames), got {sp.max_time}/{sp.save_interval}")
    # Solo il clustering accende gli interruttori del simulatore (change
    # clustering-live-counts-early-stop): conta le vive da se', si ferma
    # all'estinzione (il worker completa i frame con 0), tetto sulle sole vive.
    sp = dataclasses.replace(sp, write_live_counts=True, stop_on_extinction=True, cell_cap_live_only=True)
    return dataclasses.asdict(sp)


def rule_params(cfg):
    """Parametri della regola di Hoad a blocchi con tetto (change level1-campaign-hoad-capped)."""
    p = {"e": float(cfg["CLUSTERING_HOAD_E"]), "z": float(cfg["CLUSTERING_HOAD_Z"]),
         "first_check": int(cfg["CLUSTERING_FIRST_CHECK"]), "block": int(cfg["CLUSTERING_BLOCK"]),
         "lookahead": int(cfg["CLUSTERING_LOOKAHEAD"]), "cap": int(cfg["CLUSTERING_MAX_REPLICATES"])}
    import replicate_rule as rr
    rr.HoadRule(**p)                      # errore subito se i parametri non sono validi
    return p


def set_cfg(cfg, pilot=False):
    return {"rule": rule_params(cfg), "pilot": bool(pilot),
            "zero_fraction": float(cfg["CLUSTERING_ZERO_FRACTION"]),
            "replicate_seed": int(cfg["REPLICATE_SEED"]), "protocol_seed": int(cfg["PROTOCOL_SEED"]),
            "protocols_file": cfg.path("online_protocols_file"), "sim_params": sim_params_dict(),
            "sim_retries": 1, "env_retries": 2, "expected_frames": 37}


def make_remote(cfg):
    return ch.SshRemote(cfg["remote_url"], cfg["clustering_remote_jobs_path"],
                        cfg["clustering_remote_results_path"], cfg["clustering_pool_script_name"],
                        cfg["clustering_remote_base"], time_limit=cfg.c.get("CLUSTERING_CHUNK_TIME_LIMIT"))


def _json(path, payload):
    cc.write_json(path, payload)


def _load(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- livello 1

def l1_dir(cfg, family):
    return os.path.join(cfg.out, "level1", family)


def interface_provider(cfg, family, base_dir=None):
    """provider(n): i primi n candidati interfaccia (prefix-stable), con i .bnd/.cfg generici scritti su disco
    (in base_dir/models, default la cartella di livello 1 della famiglia)."""
    d = base_dir or l1_dir(cfg, family)
    models = os.path.join(d, "models")
    os.makedirs(models, exist_ok=True)
    cache = {}

    def provider(n):
        if n not in cache:
            rec = cc.draw_interfaces(cc.load_reference(cfg.ref, family), family, n, cfg.k1,
                                     int(cfg["INTERFACE_SEED"]))
            out = []
            for c in rec["candidates"][:n]:
                base = os.path.join(models, c["id"])
                if not os.path.isfile(base + ".bnd"):
                    bmm.save_to_file(cc.build_generic(lambda: cc.load_reference(cfg.ref, family), c["assignment"]), base)
                out.append({"id": c["id"], "family": family, "model": c["id"], "draw_index": c["draw_index"], "base": base})
            cache[n] = (rec, out)
        return cache[n][1]
    provider.record = lambda n: cache[n][0]
    return provider


def interface_candidates(cfg, family):
    d = l1_dir(cfg, family)
    prov = interface_provider(cfg, family)
    prov(cfg.m1)
    rec = prov.record(cfg.m1)
    _json(os.path.join(d, "candidates.json"), rec)
    print(f"[level1] {family}: |V| = {rec['n_valid']}, take_all = {rec['take_all']}, candidates = {len(rec['candidates'])}")


def level1_check(cfg, family):
    """Il livello 1 lo fa la campagna (clustering_campaign.py, change level1-campaign-hoad-capped):
    qui si controlla che abbia scritto kept.json e se ne fa una COPIA, kept_snapshot.json, che e'
    l'output del checkpoint di Snakemake. Snakemake cancella l'output di un job prima di
    rieseguirlo: se l'output fosse kept.json, cancellerebbe quello della campagna."""
    kept = os.path.join(l1_dir(cfg, family), "kept.json")
    if not os.path.isfile(kept):
        raise SystemExit(f"{kept} missing: run the level-1 campaign first "
                         f"(python workflow/scripts/clustering_campaign.py --config config/config.yaml)")
    data = _load(kept)
    _json(os.path.join(l1_dir(cfg, family), "kept_snapshot.json"), dict(data, snapshot_of=kept))
    print(f"[level1] {family}: {len(data['kept'])} interfaces kept by the campaign (snapshot taken)")


# --------------------------------------------------------------------------- livello 2

def l2_dir(cfg, interface):
    return os.path.join(cfg.out, "level2", interface)


def find_interface_base(cfg, interface):
    family = interface.split("__I")[0]
    return family, os.path.join(l1_dir(cfg, family), "models", interface)


def mutant_provider(cfg, interface):
    d = l2_dir(cfg, interface)
    family, base = find_interface_base(cfg, interface)
    cache = {}

    def provider(n):
        if n not in cache:
            rec = cc.draw_mutants(base, interface, os.path.join(d, "models"), n, int(cfg["MUTATION_SEED"]),
                                  cfg["MUTATION_P"], int(cfg["MIN_MUTATIONS"]), int(cfg["MAX_MUTATIONS"]),
                                  int(cfg["MAX_CREATED_NODES"]), log=lambda *a: None)
            out = [{"id": c["id"], "family": family, "model": c["id"], "draw_index": c["draw_index"],
                    "base": os.path.join(d, "models", c["id"])} for c in rec["candidates"]]
            cache[n] = (rec, out)
        return cache[n][1]
    provider.record = lambda n: cache[n][0]
    return provider


def mutant_draw(cfg, interface, set_dir, n, max_attempts=None):
    """Estrazione incrementale dei mutanti per la campagna del livello 2 (change level2-campaign).

    Lo stato sta in <set_dir>/draw.json (record di draw_mutants) e i modelli in <set_dir>/models.
    Se i mutanti accettati sono gia' almeno n non si estrae nulla. Altrimenti si riprende dallo
    stato salvato: il risultato e' lo stesso di un'estrazione da zero (draw_mutants, state=).
    max_attempts: tetto ai tentativi di questa chiamata; se raggiunto, il record ha exhausted = True.
    Restituisce il record (salvato su disco prima di tornare)."""
    import contextlib
    import io
    path = os.path.join(set_dir, "draw.json")
    state = _load(path) if os.path.isfile(path) else None
    if state is not None and len(state["candidates"]) >= n:
        return state
    family, base = find_interface_base(cfg, interface)
    with contextlib.redirect_stdout(io.StringIO()):          # mutate() stampa una riga per tentativo
        rec = cc.draw_mutants(base, interface, os.path.join(set_dir, "models"), n, int(cfg["MUTATION_SEED"]),
                              cfg["MUTATION_P"], int(cfg["MIN_MUTATIONS"]), int(cfg["MAX_MUTATIONS"]),
                              int(cfg["MAX_CREATED_NODES"]), log=lambda *a: None, state=state,
                              max_attempts=max_attempts)
    _json(path, rec)
    return rec


def mutant_items(rec, set_dir, family):
    """Candidati nel formato dei chunk ({id, family, model, draw_index, base})."""
    return [{"id": c["id"], "family": family, "model": c["id"], "draw_index": c["draw_index"],
             "base": os.path.join(set_dir, "models", c["id"])} for c in rec["candidates"]]


def mutant_candidates(cfg, interface):
    I, k2, m2 = level2_quota(cfg)
    prov = mutant_provider(cfg, interface)
    prov(m2)
    rec = prov.record(m2)
    rec.update({"I": I, "k": k2})
    _json(os.path.join(l2_dir(cfg, interface), "candidates.json"), rec)
    print(f"[level2] {interface}: I = {I}, k = {k2}, M = {m2}, attempts = {rec['attempts']}, rejected = {rec['rejected']}")


def mutant_simulation(cfg, interface, remote=None):
    I, k2, m2 = level2_quota(cfg)
    d = l2_dir(cfg, interface)
    status = ch.run_set(os.path.join(d, "sim"), f"L2_{interface}", mutant_provider(cfg, interface), m2, set_cfg(cfg),
                        remote or make_remote(cfg), int(cfg["clustering_candidates_per_chunk"]),
                        int(cfg["clustering_max_inflight_chunks"]), float(cfg["local_pool_poll_interval"]))
    _json(os.path.join(d, "simulated.json"), status)


def mutant_selection(cfg, interface):
    I, k2, m2 = level2_quota(cfg)
    d = l2_dir(cfg, interface)
    sim = _load(os.path.join(d, "simulated.json"))
    selection, report = cs.select(os.path.join(d, "sim"), sim["selected"], k2)
    _json(os.path.join(d, "kept.json"), {"interface": interface, "kept": selection["medoids"], "k": k2, "I": I})
    print(f"[level2] {interface}: kept {len(selection['medoids'])} mutants, silhouette {report['silhouette_mean']:.3f}")


# --------------------------------------------------------------------------- pool e report

def level1_report(cfg, families):
    members = []
    for fam in families:
        kept = _load(os.path.join(l1_dir(cfg, fam), "kept_snapshot.json"))
        members += [(kept["sim_dir"], i) for i in kept["kept"]]
    rep, D = cs.cross_branch_report(members)
    _json(os.path.join(cfg.out, "level1_cross_branch_report.json"), rep)


def clustered_pool(cfg, interfaces):
    """Pool finale: per famiglia V0..V(K-1) in ordine (interfaccia, mutante), pool_index.json,
    mutation_counts.jsonl e V<i>_mutations.json nel formato di create_boolean_variants.py."""
    pool = cfg.path("clustered_pool_dir")
    if os.path.exists(pool):
        shutil.rmtree(pool)
    os.makedirs(pool)
    by_family, members = {}, []
    for itf in sorted(interfaces):
        family, _ = find_interface_base(cfg, itf)
        d = l2_dir(cfg, itf)
        kept = sorted(_load(os.path.join(d, "kept.json"))["kept"])
        cands = {c["id"]: c for c in _load(os.path.join(d, "candidates.json"))["candidates"]}
        for mid in kept:
            by_family.setdefault(family, []).append((itf, mid, d, cands.get(mid)))
            members.append((os.path.join(d, "sim"), mid))
    with open(os.path.join(pool, "mutation_counts.jsonl"), "w") as mc:
        for family, items in sorted(by_family.items()):
            fdir = os.path.join(pool, family)
            os.makedirs(fdir)
            index = {}
            for i, (itf, mid, d, cand) in enumerate(items):
                v = f"V{i}"
                for ext in (".bnd", ".cfg"):
                    shutil.copy(os.path.join(d, "models", mid + ext), os.path.join(fdir, v + ext))
                state = _load(os.path.join(d, "sim", "state", mid + ".json"))
                counts = cand["mutation_counts"] if cand else {}
                with open(os.path.join(fdir, f"{v}_mutations.json"), "w") as f:
                    json.dump(counts, f, indent=2, sort_keys=True)
                    f.write("\n")
                mc.write(json.dumps({"family": family, "variant_id": v,
                                     "n_mutations": cand["n_mutations"] if cand else 0}) + "\n")
                index[v] = {"interface": itf, "mutant": mid, "mutant_draw_index": cand["draw_index"] if cand else None,
                            "replicates": state["replicates"]}
            _json(os.path.join(fdir, "pool_index.json"), index)
    rep, D = cs.cross_branch_report(members)
    _json(os.path.join(cfg.out, "level2_cross_branch_report.json"), rep)
    print(f"[pool] {sum(len(v) for v in by_family.values())} models in {pool}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--family")
    ap.add_argument("--interface")
    ap.add_argument("--families", nargs="*", default=[])
    ap.add_argument("--interfaces", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Cfg(a.config)
    cmd = {
        "interface-candidates": lambda: interface_candidates(cfg, a.family),
        "level1-check": lambda: level1_check(cfg, a.family),
        "mutant-candidates": lambda: mutant_candidates(cfg, a.interface),
        "mutant-simulation": lambda: mutant_simulation(cfg, a.interface),
        "mutant-selection": lambda: mutant_selection(cfg, a.interface),
        "level1-report": lambda: level1_report(cfg, a.families),
        "clustered-pool": lambda: clustered_pool(cfg, a.interfaces),
    }
    if a.command not in cmd:
        ap.error(f"unknown command {a.command}")
    cmd[a.command]()


if __name__ == "__main__":
    main()
