"""
clustering_pipeline.py
----------------------
Punto d'ingresso delle rule del clustering (selezione a batch con max-min, change
budget-batch-maxmin-selection). Le due fasi le fanno script fuori da Snakemake:
  fase 1: clustering_phase1.py (rigiocata sui dati della campagna di livello 1) -> parents.json
  fase 2: clustering_level2_campaign.py (campagna sui mutanti dei genitori, si ferma da sola)
Sottocomandi delle rule:

  interface-candidates --family F      candidati interfaccia (livello 1)
  interface-assignment [--output P]    nodo sorgente di ogni ruolo per i genitori (interface_assignment.jsonl)
  level1-report                        report fra rami sui genitori della fase 1
  level2-check --interface I           copia della selezione di un'interfaccia ferma (kept_snapshot.json)
  clustered-pool --interfaces ...      pool finale nel layout esistente + report fra rami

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


def default_account_name(cfg):
    """Nome dell'account di default: la parte utente di remote_url (es. rsmeriglio)."""
    return str(cfg["remote_url"]).split("@")[0]


def extra_accounts(cfg):
    """Account aggiuntivi della fase 2 (change two-hpc-accounts-level2, design D1), validati:
    lista di {name, remote_url, remote_base, max_chunks}. Vuota se la chiave manca o e' vuota.
    max_chunks e' obbligatorio, intero >= 0 (0 = nessun chunk nuovo, quelli in volo si seguono)."""
    entries = cfg.c.get("CLUSTERING_L2_EXTRA_ACCOUNTS") or []
    if not isinstance(entries, list):
        raise ValueError("CLUSTERING_L2_EXTRA_ACCOUNTS must be a list of accounts")
    default = default_account_name(cfg)
    seen, out = {default}, []
    for i, e in enumerate(entries):
        where = f"CLUSTERING_L2_EXTRA_ACCOUNTS[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"{where}: expected a mapping, got {e!r}")
        for k in ("name", "remote_url", "remote_base", "max_chunks"):
            if e.get(k) in (None, ""):
                raise ValueError(f"{where}: missing {k}")
        name, cap = str(e["name"]), e["max_chunks"]
        where = f"{where} ({name})"
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ValueError(f"{where}: max_chunks must be an integer >= 0, got {cap!r}")
        if name in seen:
            raise ValueError(f"{where}: name already used (the default account is {default!r})")
        seen.add(name)
        out.append({"name": name, "remote_url": str(e["remote_url"]),
                    "remote_base": str(e["remote_base"]).rstrip("/"), "max_chunks": cap})
    return out


def level2_time_limit(cfg):
    """Limite SLURM dei chunk della fase 2 (change level2-bigger-chunks): CLUSTERING_L2_CHUNK_TIME_LIMIT,
    se c'e', altrimenti CLUSTERING_CHUNK_TIME_LIMIT (quello del livello 1)."""
    return cfg.c.get("CLUSTERING_L2_CHUNK_TIME_LIMIT") or cfg.c.get("CLUSTERING_CHUNK_TIME_LIMIT")


def make_remotes(cfg):
    """Account della fase 2 in ordine (default per primo): nome -> {"remote", "cap"}.
    Default: le chiavi di sempre e CLUSTERING_TOTAL_MAX_CHUNKS; aggiuntivi: remote_base/jobs e
    remote_base/results, stesso script. Tutti con il limite di tempo della fase 2 (level2_time_limit);
    make_remote(cfg), usato dal livello 1, resta con CLUSTERING_CHUNK_TIME_LIMIT."""
    limit = level2_time_limit(cfg)
    default = make_remote(cfg)
    default.time_limit = limit
    accounts = {default_account_name(cfg): {"remote": default,
                                            "cap": int(cfg["CLUSTERING_TOTAL_MAX_CHUNKS"])}}
    for e in extra_accounts(cfg):
        base = e["remote_base"]
        accounts[e["name"]] = {"remote": ch.SshRemote(e["remote_url"], f"{base}/jobs", f"{base}/results",
                                                      cfg["clustering_pool_script_name"], base,
                                                      time_limit=limit),
                               "cap": e["max_chunks"]}
    return accounts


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


def _interface_index(interface_id):
    return int(interface_id.rsplit("__I", 1)[1])


def interface_assignment(cfg, out_path=None):
    """interface_assignment.jsonl (change release-interface-assignment): una riga per ogni
    interfaccia genitore di parents.json, con il nodo del modello sorgente di ogni ruolo.

    L'assegnazione si ricostruisce dall'estrazione seedata (draw_interfaces, prefix-stable,
    m = 1 + l'indice piu' alto fra i modelli salvati dal livello 1). Prima di scrivere, ogni
    modello generico ricostruito deve essere identico byte per byte ai .bnd/.cfg salvati dal
    livello 1, per i genitori e per tutti i candidati con modelli salvati: al primo file
    diverso nulla viene scritto e si esce con errore. I dati del livello 1 si leggono soltanto."""
    import tempfile
    out_path = out_path or os.path.join(cfg.out, "interface_assignment.jsonl")
    parents = _load(os.path.join(cfg.out, "parents.json"))["parents"]
    seed = int(cfg["INTERFACE_SEED"])
    by_family = {}
    for p in parents:
        by_family.setdefault(p["family"], []).append(_interface_index(p["interface"]))
    rows, mismatches, n_checked = [], [], 0
    tmp_root = tempfile.mkdtemp(prefix="interface_assignment_", dir=os.environ.get("TMPDIR"))
    try:
        for family in sorted(by_family):
            d = l1_dir(cfg, family)
            models = os.path.join(d, "models")
            saved = sorted({_interface_index(f[:-4]) for f in os.listdir(models) if f.endswith(".bnd")})
            missing = [i for i in by_family[family] if i not in saved]
            if missing:
                raise SystemExit(f"{family}: parents without saved level-1 models: {missing}")
            rec = cc.draw_interfaces(cc.load_reference(cfg.ref, family), family, saved[-1] + 1, cfg.k1, seed)
            cands = {c["draw_index"]: c for c in rec["candidates"]}
            take_all = bool(_load(os.path.join(d, "phase1.json"))["take_all"])
            for i in saved:                                   # controllo byte per byte (sola lettura)
                c = cands.get(i)
                if c is None:
                    mismatches.append(f"{family}__I{i:03d}: not in the regenerated draw")
                    continue
                base = os.path.join(tmp_root, c["id"])
                bmm.save_to_file(cc.build_generic(lambda: cc.load_reference(cfg.ref, family), c["assignment"]), base)
                for ext in (".bnd", ".cfg"):
                    with open(base + ext, "rb") as a, open(os.path.join(models, c["id"] + ext), "rb") as b:
                        if a.read() != b.read():
                            mismatches.append(f"{c['id']}{ext}: rebuilt model differs from the saved one")
                os.remove(base + ".bnd")
                os.remove(base + ".cfg")
                n_checked += 1
            for i in sorted(by_family[family]):
                c = cands[i]
                rows.append({
                    "family": family, "interface": c["id"], "draw_index": i,
                    "interface_seed": seed, "derived_seed": rec["derived_seed"],
                    "roles": {role: {"source_node": c["assignment"][role],
                                     "reused": role in rec["fixed_roles"]} for role in cc.ROLES},
                    "outputs_reached": c["outputs_reached"],
                    "n_valid_family": rec["n_valid"],
                    "parent_by": "take_all" if take_all else "phase1_batch_maxmin",
                })
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    if mismatches:
        for m in mismatches:
            print(f"[interface-assignment] MISMATCH {m}", file=sys.stderr)
        raise SystemExit(f"[interface-assignment] {len(mismatches)} mismatches over {n_checked} checked "
                         f"interfaces: nothing written")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, out_path)
    print(f"[interface-assignment] {len(rows)} parents written to {out_path}; "
          f"{n_checked} level-1 models rebuilt and identical byte for byte")


def interface_candidates(cfg, family):
    d = l1_dir(cfg, family)
    prov = interface_provider(cfg, family)
    prov(cfg.m1)
    rec = prov.record(cfg.m1)
    _json(os.path.join(d, "candidates.json"), rec)
    print(f"[level1] {family}: |V| = {rec['n_valid']}, take_all = {rec['take_all']}, candidates = {len(rec['candidates'])}")


# --------------------------------------------------------------------------- livello 2

def l2_dir(cfg, interface):
    return os.path.join(cfg.out, "level2", interface)


def find_interface_base(cfg, interface):
    family = interface.split("__I")[0]
    return family, os.path.join(l1_dir(cfg, family), "models", interface)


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
                              max_attempts=max_attempts, canon_max_vars=int(cfg.c.get("CANON_MAX_VARS", 16)))
    _json(path, rec)
    return rec


def mutant_items(rec, set_dir, family):
    """Candidati nel formato dei chunk ({id, family, model, draw_index, base})."""
    return [{"id": c["id"], "family": family, "model": c["id"], "draw_index": c["draw_index"],
             "base": os.path.join(set_dir, "models", c["id"])} for c in rec["candidates"]]


def level2_check(cfg, interface):
    """La fase 2 la fa la campagna (clustering_level2_campaign.py): qui si controlla che
    l'interfaccia sia ferma (stopped.json) e si copia la sua selezione in kept_snapshot.json,
    l'output della rule di Snakemake (Snakemake cancella l'output di un job prima di
    rieseguirlo, e non deve poter cancellare kept.json della campagna)."""
    d = l2_dir(cfg, interface)
    stopped, kept = os.path.join(d, "stopped.json"), os.path.join(d, "kept.json")
    if not (os.path.isfile(stopped) and os.path.isfile(kept)):
        raise SystemExit(f"{interface}: not stopped yet by the phase-2 campaign "
                         f"(python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml)")
    data = _load(kept)
    _json(os.path.join(d, "kept_snapshot.json"), dict(data, snapshot_of=kept, stopped=_load(stopped)))
    print(f"[level2] {interface}: {len(data['kept'])} mutants kept by the campaign (snapshot taken)")


# --------------------------------------------------------------------------- pool e report

def level1_report(cfg, families=None):
    """Report fra rami sui genitori della fase 1 (parents.json)."""
    parents = _load(os.path.join(cfg.out, "parents.json"))["parents"]
    members = [(os.path.join(l1_dir(cfg, p["family"]), "sim"), p["interface"]) for p in parents]
    rep, D = cs.cross_branch_report(members)
    _json(os.path.join(cfg.out, "level1_cross_branch_report.json"), rep)


def clustered_pool(cfg, interfaces):
    """Pool finale: per famiglia V0..V(K-1) in ordine (interfaccia, mutante), pool_index.json,
    mutation_counts.jsonl e V<i>_mutations.json nel formato di create_boolean_variants.py."""
    pool = cfg.path("clustered_pool_dir")
    # nodo sorgente di ogni ruolo (change release-interface-assignment): rilasciato col pool;
    # ogni interfaccia del pool deve comparirvi, controllato prima di toccare il pool
    assignment = os.path.join(cfg.out, "interface_assignment.jsonl")
    with open(assignment) as f:
        assigned = {json.loads(line)["interface"] for line in f if line.strip()}
    if set(interfaces) - assigned:
        raise SystemExit(f"[pool] interfaces missing from {assignment}: {sorted(set(interfaces) - assigned)}")
    if os.path.exists(pool):
        shutil.rmtree(pool)
    os.makedirs(pool)
    by_family, members = {}, []
    for itf in sorted(interfaces):
        family, _ = find_interface_base(cfg, itf)
        d = l2_dir(cfg, itf)
        kept = sorted(_load(os.path.join(d, "kept_snapshot.json"))["kept"])
        cands = {c["id"]: c for c in _load(os.path.join(d, "draw.json"))["candidates"]}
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
    shutil.copy(assignment, os.path.join(pool, "interface_assignment.jsonl"))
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
    ap.add_argument("--output", default=None, help="interface-assignment: file di uscita "
                    "(default <clustering_output_dir>/interface_assignment.jsonl)")
    a = ap.parse_args()
    cfg = Cfg(a.config)
    cmd = {
        "interface-candidates": lambda: interface_candidates(cfg, a.family),
        "interface-assignment": lambda: interface_assignment(cfg, a.output),
        "level2-check": lambda: level2_check(cfg, a.interface),
        "level1-report": lambda: level1_report(cfg),
        "clustered-pool": lambda: clustered_pool(cfg, a.interfaces),
    }
    if a.command not in cmd:
        ap.error(f"unknown command {a.command}")
    cmd[a.command]()


if __name__ == "__main__":
    main()
