#!/usr/bin/env python3
"""
reproducibility_test.py
-----------------------
Verifica di riproducibilita' del clustering (change level1-campaign-hoad-capped).

Esegue DUE volte, in cartelle temporanee separate, la catena
  livello 1: campagna (clustering_campaign.run_campaign) fermata dopo lo stesso
             numero di chunk per famiglia -> regola di Hoad a blocchi con tetto,
             filtro zeri, energy distance
  fase 1:    selezione a batch con max-min rigiocata sui dati (clustering_phase1) -> parents.json
  fase 2:    campagna sui mutanti dei genitori (clustering_level2_campaign), che si ferma da sola
             per f o al tetto, poi level2-check
  pool finale + report fra rami
con un simulatore FINTO (nessun binario C++: i conteggi dipendono dal contenuto
del modello, dal protocollo e dal seed della ripetizione; circa un modello su
quattro muore subito ovunque, per esercitare il filtro zeri) e un "HPC" locale
(clustering_hpc.LocalRemote), su una configurazione ridotta. Controlla che:
  - le due esecuzioni siano identiche: candidati, modelli, conteggi, stati, E, D,
    selezioni di fase 1 e 2, pool (non i file della campagna con orari o che
    dipendono dall'ordine in cui finiscono i chunk);
  - la struttura sia quella attesa: chunk con i parametri della regola, ogni
    candidato completo fra 4 e 15 ripetizioni, cap_reached solo a 15, candidati
    tolti dal filtro non nel clustering, seed distinti e in [0, 2^31 - 1];
  - cambiando REPLICATE_SEED i conteggi cambino (il test sa fallire).
Niente viene scritto fuori dalle cartelle temporanee.
"""

import argparse
import filecmp
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time

import yaml

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SCRIPT_DIR)

import clustering_campaign as ccamp
import clustering_hpc as ch
import clustering_level2_campaign as cl2
import clustering_phase1 as cph
import clustering_pipeline as cp
import replicate_rule as rr


def fake_simulator(spec, p, seed, job_dir):
    """Conteggi deterministici: dinamica dal contenuto del modello e dal protocollo, rumore dal seed.
    Circa un modello su quattro muore subito in tutti i protocolli (filtro zeri)."""
    chunk_dir = os.path.dirname(os.path.dirname(job_dir))
    with open(os.path.join(chunk_dir, "model_pool", spec["family"], spec["model"] + ".bnd"), "rb") as f:
        content = f.read()
    if int(hashlib.sha256(content).hexdigest()[:12], 16) % 4 == 0:
        return "ok", None, [100] + [0] * 36
    h = int(hashlib.sha256(content + str(p).encode()).hexdigest()[:12], 16)
    g = random.Random(h)
    growth, noise = g.uniform(-0.06, 0.06), g.uniform(0.01, 0.08)
    n = random.Random(seed * 1000 + p)
    c, out = 100.0, [100]
    for _ in range(36):
        c = max(0.0, c * (1 + growth + n.gauss(0, noise)))
        out.append(int(round(c)))
    return "ok", None, out


def write_config(real_config, root, overrides):
    with open(real_config) as f:
        c = yaml.safe_load(f)
    tasks = os.path.dirname(os.path.dirname(os.path.abspath(real_config)))
    for key in ("source_boolean_models_dir", "online_protocols_file"):
        c[key] = os.path.normpath(os.path.join(tasks, c[key]))
    c["clustering_output_dir"] = os.path.join(root, "output", "clustering")
    c["clustered_pool_dir"] = os.path.join(root, "data", "clustered_pool")
    c.update(overrides)
    os.makedirs(os.path.join(root, "tasks", "config"), exist_ok=True)
    path = os.path.join(root, "tasks", "config", "config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(c, f)
    return path


def run_pipeline(root, real_config, overrides, families, levels=2, level1_chunks=2):
    cfg = cp.Cfg(write_config(real_config, root, overrides))
    remote = ch.LocalRemote(os.path.join(root, "hpc"), fake_simulator, workers=6)
    cfg.c["local_pool_poll_interval"] = 0.05
    ccamp.run_campaign(cfg, families, remote, poll_interval=0.05, log=lambda *a: None,
                       stop_after_chunks=level1_chunks)
    if levels < 2:
        return cfg
    # fase 1 rigiocata sui dati della campagna, poi la campagna della fase 2 fino allo stop automatico
    parents = cph.run_phase1(cfg, log=lambda *a: None)
    cp.level1_report(cfg)
    cl2.run_level2_campaign(cfg, remote, poll_interval=0.05, log=lambda *a: None)
    interfaces = [p["interface"] for p in parents]
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg


def _level2_chunks(cfg):
    """{nome del chunk: record} di tutte le interfacce della fase 2 (chunks.json su disco)."""
    out = {}
    for itf in os.listdir(os.path.join(cfg.out, "level2")):
        p = os.path.join(cfg.out, "level2", itf, "sim", "chunks", "chunks.json")
        if os.path.isfile(p):
            with open(p) as f:
                out.update(json.load(f))
    return out


def run_two_accounts(root, real_config, overrides, families, caps=(1, 2)):
    """Fase 2 su DUE account HPC finti (change two-hpc-accounts-level2), stessi seed della run a un
    account. Tre avvii della campagna, come tre riavvii veri:
      a) solo l'account di default (tetto caps[0]), interrotto presto; poi si toglie il campo
         account da chunks.json (record scritti prima del change, alcuni in volo);
      b) due account, tetti `caps`; il primo invio di ogni chunk sul secondo account si ferma a meta'
         (parziale); interrotto;
      c) due account con il secondo a max_chunks 0, fino alla fine.
    Ritorna (cfg, problemi)."""
    cfg = run_pipeline(root, real_config, overrides, families, levels=1)
    interfaces = [p["interface"] for p in cph.run_phase1(cfg, log=lambda *a: None)]
    cp.level1_report(cfg)
    default = cp.default_account_name(cfg)
    a = ch.LocalRemote(os.path.join(root, "hpc_a"), fake_simulator, workers=6)
    b = ch.LocalRemote(os.path.join(root, "hpc_b"), fake_simulator, workers=6)
    problems, submitted, peaks = [], [], {default: 0, "extra": 0}
    log = lambda *m: submitted.append(" ".join(str(x) for x in m))
    phase = {"now": "a"}

    def checking_sleep(t):
        """A ogni giro: chunk in volo per account contro il tetto (in c l'extra ha 0 ma finisce i suoi)."""
        for acc, cap in ((default, caps[0]), ("extra", caps[1])):
            n = ccamp.open_chunks_on_disk(cfg.out, acc, default)
            peaks[acc] = max(peaks[acc], n)
            if n > cap:
                problems.append(f"phase {phase['now']}: {n} chunks in flight on {acc}, cap {cap}")
        time.sleep(t)

    # a) un account, interrotto; poi record "vecchi" senza campo account
    cl2.run_level2_campaign(cfg, {default: {"remote": a, "cap": caps[0]}}, poll_interval=0.05, log=log,
                            sleep=checking_sleep, max_polls=1)
    legacy = {}
    for itf in os.listdir(os.path.join(cfg.out, "level2")):
        p = os.path.join(cfg.out, "level2", itf, "sim", "chunks", "chunks.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            ch_ = json.load(f)
        for n_, c in ch_.items():
            c.pop("account", None)
            legacy[n_] = c["job"] is not None
        with open(p, "w") as f:
            json.dump(ch_, f)
    if not any(legacy.values()):
        problems.append("phase a: no chunk left in flight, the legacy restart is not exercised")
    # b) due account; il primo invio di ogni chunk sull'extra si ferma presto (parziale)
    phase["now"] = "b"
    b.stop_after_first = {ch._chunk_name("L2_" + itf, i): 3 for itf in interfaces for i in range(20)}
    two = {default: {"remote": a, "cap": caps[0]}, "extra": {"remote": b, "cap": caps[1]}}
    cl2.run_level2_campaign(cfg, two, poll_interval=0.05, log=log, sleep=checking_sleep, max_polls=6)
    extra_after_b = {n_ for n_, c in _level2_chunks(cfg).items() if c.get("account") == "extra"}
    status = os.path.join(cfg.out, "level2", "STATUS.md")

    def status_line():
        with open(status) as f:
            return next((ln.strip() for ln in f if ln.startswith("Chunk in volo per account:")), None)
    line_b = status_line()
    if not line_b or f"{default} " not in line_b or f" su {caps[0]}" not in line_b or f"extra " not in line_b:
        problems.append(f"phase b: STATUS.md per-account line wrong: {line_b!r}")
    # c) extra a max_chunks 0: niente chunk nuovi li', quelli in volo si seguono fino alla fine
    phase["now"] = "c"
    two["extra"]["cap"] = 0
    cl2.run_level2_campaign(cfg, two, poll_interval=0.05, log=log, sleep=checking_sleep)
    final = _level2_chunks(cfg)
    line_c = status_line()
    want = f"Chunk in volo per account: {default} {ccamp.open_chunks_on_disk(cfg.out, default, default)} su {caps[0]}, " \
           f"extra {ccamp.open_chunks_on_disk(cfg.out, 'extra', default)} su 0"
    if line_c != want:
        problems.append(f"phase c: STATUS.md per-account line {line_c!r}, expected {want!r}")
    extra_final = {n_ for n_, c in final.items() if c.get("account") == "extra"}
    # verifiche
    acc_of = {}
    for line in submitted:
        if line.startswith("[level2] submitted "):
            n_ = line.split()[2]
            acc = line.rsplit("account ", 1)[1].rstrip(")")
            if acc_of.setdefault(n_, acc) != acc:
                problems.append(f"{n_}: submitted on {acc_of[n_]} and on {acc}")
    for n_, was_in_flight in legacy.items():
        if acc_of.get(n_, default) != default or final[n_].get("account") not in (None, default):
            problems.append(f"{n_}: legacy chunk not on the default account")
    if not extra_after_b:
        problems.append("phase b: no chunk on the extra account")
    if peaks[default] < caps[0] or peaks["extra"] < caps[1]:
        problems.append(f"caps never reached ({peaks}), the limits are not exercised")
    if extra_final != extra_after_b:
        problems.append(f"phase c: new chunks on the extra account at max_chunks 0: {sorted(extra_final - extra_after_b)}")
    resub = [n_ for n_ in extra_final if final[n_]["submissions"] >= 2]
    if not resub:
        problems.append("no partial chunk resubmitted on the extra account")
    if not all(c["complete"] for c in final.values()):
        problems.append("some chunk is not complete at the end")
    print(f"two accounts: {len(final)} level-2 chunks, {len(final) - len(extra_final)} on {default}, "
          f"{len(extra_final)} on extra ({len(resub)} resubmitted there), {sum(legacy.values())} legacy in flight, "
          f"peaks {peaks}; status: {line_c}")
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg, problems


def run_chunk_sizes(root, real_config, overrides, families, plan, kill_first=False):
    """Fase 2 con chunk di dimensioni diverse (change level2-bigger-chunks), stessi seed della run di
    riferimento. plan: lista di (override della fase 2, max_polls), un avvio della campagna per voce,
    come riavvii veri (max_polls None = fino alla fine). kill_first: il primo invio di ogni chunk c000
    si ferma a meta' senza summary.json, come un taglio per walltime. Ritorna (cfg, remote): remote.submissions
    sono gli invii con il loro limite (change level2-time-limit-by-family)."""
    cfg = run_pipeline(root, real_config, overrides, families, levels=1)
    interfaces = [p["interface"] for p in cph.run_phase1(cfg, log=lambda *a: None)]
    cp.level1_report(cfg)
    remote = ch.LocalRemote(os.path.join(root, "hpc_l2"), fake_simulator, workers=6,
                            kill_first={f"L2_{itf}__c000": 5 for itf in interfaces} if kill_first else None)
    for extra, max_polls in plan:
        cfg.c.update(extra)
        remote.time_limit = cp.level2_time_limit(cfg)        # come make_remotes per gli account veri
        cl2.run_level2_campaign(cfg, remote, poll_interval=0.05, log=lambda *a: None, max_polls=max_polls)
        if max_polls is not None:
            # come un Ctrl-C: si aspettano i job locali ancora in corso, che restano "in volo" su disco
            for th in remote.threads.values():
                th.join()
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg, remote


def run_fill_slots(root, real_config, overrides, families, max_open=4):
    """Posti pieni, prima le veloci (change level2-fill-slots-fast-first, design D6), stessi seed della
    run di riferimento: priorita' delle famiglie al contrario di parents.json, fino a max_open chunk
    aperti per interfaccia, piu' posti che interfacce, il primo invio di un chunk tagliato (walltime) e
    il c000 di un'interfaccia in ritardo, cosi' un chunk dopo torna prima. Ritorna (cfg, problemi)."""
    cfg = run_pipeline(root, real_config, overrides, families, levels=1)
    parents = cph.run_phase1(cfg, log=lambda *a: None)
    cp.level1_report(cfg)
    interfaces = [p["interface"] for p in parents]
    fam_order = list(dict.fromkeys(p["family"] for p in parents))
    priority = fam_order[::-1]
    rank = {f: i for i, f in enumerate(priority)}
    places = 2 * len(interfaces)
    cfg.c.update({"CLUSTERING_L2_FAMILY_PRIORITY": priority, "CLUSTERING_L2_MAX_OPEN_PER_INTERFACE": max_open,
                  "CLUSTERING_TOTAL_MAX_CHUNKS": places})
    late = interfaces[0]
    cut = interfaces[-1]
    # i chunk dal secondo in poi girano in ritardo: quando un'interfaccia si ferma, quelli aperti dopo di
    # lei sono ancora in volo (percorso dello spreco); il c000 di `late` aspetta di piu', cosi' il suo
    # c001 torna prima
    delay = {ch._chunk_name("L2_" + itf, k): 1.0 for itf in interfaces for k in range(1, 40)}
    delay[f"L2_{late}__c000"] = 3.0
    remote = ch.LocalRemote(os.path.join(root, "hpc_l2"), fake_simulator, workers=6,
                            kill_first={f"L2_{cut}__c000": 2}, delay=delay)
    problems, lines = [], []
    seen = {"max_open": {}, "stopped_in_flight": set()}
    l2 = os.path.join(cfg.out, "level2")

    def checking_sleep(t):
        """A ogni giro: posti e massimo per interfaccia mai superati; fermate con chunk ancora in volo."""
        total = ccamp.open_chunks_on_disk(cfg.out)
        if total > places:
            problems.append(f"{total} chunks in flight, places {places}")
        for itf in interfaces:
            p = os.path.join(l2, itf, "sim", "chunks", "chunks.json")
            if not os.path.isfile(p):
                continue
            with open(p) as f:
                n_open = sum(1 for c in json.load(f).values() if not c["complete"])
            seen["max_open"][itf] = max(seen["max_open"].get(itf, 0), n_open)
            if n_open > max_open:
                problems.append(f"{itf}: {n_open} open chunks, maximum {max_open}")
            if n_open and os.path.isfile(os.path.join(l2, itf, "stopped.json")):
                seen["stopped_in_flight"].add(itf)
        time.sleep(t)

    cl2.run_level2_campaign(cfg, remote, poll_interval=0.05, sleep=checking_sleep,
                            log=lambda *m: lines.append(" ".join(str(x) for x in m)))
    chunks = _level2_chunks(cfg)
    # prime aperture (nessuna interfaccia con chunk aperti): nell'ordine della priorita'
    opened = [ln.split()[2] for ln in lines if ln.startswith("[level2] opened ")]
    first = [n_[len("L2_"):].split("__I")[0] for n_ in opened[:len(interfaces)]]
    if [rank[f] for f in first] != sorted(rank[f] for f in first):
        problems.append(f"first openings not in priority order: {first}")
    extra = {n_: c for n_, c in chunks.items() if c.get("open_at_open", 0) >= 1}
    if not extra:
        problems.append("no interface got a second open chunk")
    for n_, c in extra.items():
        if not c["expected_at_open"] < c["target_at_open"]:
            problems.append(f"{n_}: opened with expected {c['expected_at_open']} >= target {c['target_at_open']}")
    if max(seen["max_open"].values() or [0]) < 2:
        problems.append(f"never 2 open chunks on one interface at once ({seen['max_open']})")
    if not seen["stopped_in_flight"]:
        problems.append("no interface stopped with chunks in flight: the waste path is not exercised")
    # un chunk dopo tornato prima (fine del primo run di c000 dopo la fine di un chunk dopo)
    def first_end(n_):
        t = chunks[n_].get("timing") or [{}]
        return t[0].get("end")
    later = [n_ for n_ in chunks if n_.startswith(f"L2_{late}__c") and n_ != f"L2_{late}__c000"
             and first_end(n_) is not None and first_end(f"L2_{late}__c000") is not None
             and first_end(n_) < first_end(f"L2_{late}__c000")]
    if not later:
        problems.append(f"{late}: no later chunk returned before c000, out-of-order return not exercised")
    if chunks.get(f"L2_{cut}__c000", {}).get("submissions", 0) < 2:
        problems.append(f"L2_{cut}__c000 was not cut and resubmitted")
    if not all(c["complete"] for c in chunks.values()):
        problems.append("some chunk is not complete at the end")
    with open(os.path.join(l2, "campaign.json")) as f:
        start = json.load(f)["starts"][-1]
    if start.get("family_priority") != priority or start.get("max_open_per_interface") != max_open:
        problems.append(f"campaign.json starts: {start.get('family_priority')}, {start.get('max_open_per_interface')}")
    print(f"fill slots: {len(chunks)} level-2 chunks, {len(extra)} opened as extra, max open per interface "
          f"{max(seen['max_open'].values() or [0])}, {len(seen['stopped_in_flight'])} stopped with chunks in "
          f"flight, {len(later)} returned before {late}__c000, first openings {first}")
    for itf in interfaces:
        cp.level2_check(cfg, itf)
    cp.clustered_pool(cfg, interfaces)
    return cfg, problems


def check_time_limits(cfg, remote, limit_by_family, default_limit):
    """Limite per famiglia (change level2-time-limit-by-family): ogni invio, reinvii compresi, ha il limite
    della sua famiglia o quello di default, e il record del chunk lo riporta. Ritorna i problemi."""
    problems = []
    chunks = _level2_chunks(cfg)
    counts = {}
    for name, limit in remote.submissions:
        fam = name[len("L2_"):].split("__I")[0]
        want = limit_by_family.get(fam, default_limit)
        counts[name] = counts.get(name, 0) + 1
        if limit != want:
            problems.append(f"{name}: submitted with {limit}, expected {want}")
    for name, c in chunks.items():
        fam = name[len("L2_"):].split("__I")[0]
        if c.get("time_limit") != limit_by_family.get(fam, default_limit):
            problems.append(f"{name}: record time_limit {c.get('time_limit')}")
    resub = [n_ for n_, k in counts.items() if k > 1]
    mapped_resub = [n_ for n_ in resub if n_[len("L2_"):].split("__I")[0] in limit_by_family]
    if not mapped_resub:
        problems.append(f"no resubmission of a chunk of {sorted(limit_by_family)} was checked")
    print(f"time limits: {len(remote.submissions)} submissions, {len(resub)} chunks resubmitted "
          f"({len(mapped_resub)} of the mapped base model), {len(problems)} problems")
    return problems


def _read_lines(path, drop=("time",)):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [{k: v for k, v in json.loads(ln).items() if k not in drop} for ln in f if ln.strip()]


def _effective_prefix(sim, n):
    """I primi n mutanti 'done' in ordine di estrazione (gli effettivi su cui lavora la regola)."""
    states = {}
    for fname in os.listdir(os.path.join(sim, "state")):
        with open(os.path.join(sim, "state", fname)) as f:
            st = json.load(f)
        states[st["id"]] = st["status"]
    order = sorted(states, key=lambda c: int(c.rsplit("__M", 1)[1]))
    return [c for c in order if states[c] == "done"][:n]


def compare_level2(a_root, b_root):
    """Fase 2 di due run con chunk diversi: stesse fermate, stessi controlli, stesse scelte, stessi
    effettivi e, per ogni mutante simulato in entrambe, stessi conteggi e stato. Ritorna i problemi."""
    problems = []
    la = os.path.join(a_root, "output", "clustering", "level2")
    lb = os.path.join(b_root, "output", "clustering", "level2")
    itfs = sorted(d for d in os.listdir(la) if os.path.isdir(os.path.join(la, d)))
    if itfs != sorted(d for d in os.listdir(lb) if os.path.isdir(os.path.join(lb, d))):
        return [f"different interfaces in level 2: {itfs}"]
    n_common = 0
    for itf in itfs:
        da, db = os.path.join(la, itf), os.path.join(lb, itf)
        for fname, keys in (("stopped.json", ("reason", "n_effective", "checks", "r")),
                            ("kept.json", ("kept", "r", "cover", "n_effective"))):
            ja, jb = (_read_json_or_none(os.path.join(d, fname)) for d in (da, db))
            if (ja is None) != (jb is None) or (ja and {k: ja.get(k) for k in keys} != {k: jb.get(k) for k in keys}):
                problems.append(f"{itf}/{fname} differs")
        if _read_lines(os.path.join(da, "checks.jsonl")) != _read_lines(os.path.join(db, "checks.jsonl")):
            problems.append(f"{itf}/checks.jsonl differs")
        stopped = _read_json_or_none(os.path.join(da, "stopped.json"))
        if stopped:
            n = stopped["n_effective"]
            pa, pb = _effective_prefix(os.path.join(da, "sim"), n), _effective_prefix(os.path.join(db, "sim"), n)
            if pa != pb or len(pa) != n:
                problems.append(f"{itf}: effective prefix differs ({len(pa)} vs {len(pb)}, expected {n})")
        ca, cb = os.path.join(da, "sim", "counts"), os.path.join(db, "sim", "counts")
        for fname in sorted(set(os.listdir(ca)) & set(os.listdir(cb))):
            n_common += 1
            for sub in ("counts", "state"):
                f2 = fname if sub == "counts" else fname.replace(".jsonl", ".json")
                ra = _normalised(os.path.join(da, "sim", sub, f2), a_root)
                rb = _normalised(os.path.join(db, "sim", sub, f2), b_root)
                if sub == "counts":
                    ra, rb = sorted(ra.splitlines()), sorted(rb.splitlines())
                if ra != rb:
                    problems.append(f"{itf}/{sub}/{f2} differs")
        draws = [_read_json_or_none(os.path.join(d, "draw.json")) or {"candidates": []} for d in (da, db)]
        ids = [[c["id"] for c in dr["candidates"]] for dr in draws]
        k = min(len(ids[0]), len(ids[1]))
        if ids[0][:k] != ids[1][:k]:
            problems.append(f"{itf}/draw.json: candidates differ in the common prefix")
    if n_common == 0:
        problems.append("no mutant simulated in both runs: nothing compared")
    return problems


def _read_json_or_none(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _guard_run(cfg, interface, size, block, factor, max_mutants, tmp):
    root = os.path.join(tmp, f"size{size}_factor{factor}")
    s = cl2.InterfaceSet(cfg, interface, root, pilot=False)
    set_cfg = cp.set_cfg(cfg)
    while not s.exhausted and s.assigned() < max_mutants:
        if s.open_chunk(size, set_cfg, factor, log=lambda *a: None, block=block) is None:
            break
    draw = s.draw()
    ex = _read_json_or_none(s.exhausted_path)
    return (size, [c["id"] for c in draw.get("candidates", [])], draw.get("attempts"),
            ex and {k: ex[k] for k in ("accepted", "requested", "attempts")})


def check_guard_invariance(cfg, interface, sizes=(4, 12), block=4, factors=(1, 1.25, 1.5, 1.75, 2, 3), max_mutants=400):
    """Guardia dell'estrazione (change level2-bigger-chunks, design D3): con chunk di dimensioni
    diverse, stessi candidati, stessi tentativi e stesso punto di esaurimento. Si sceglie il fattore
    piu' piccolo con cui l'interfaccia si esaurisce dopo almeno tre blocchi (un chunk da 12 copre
    allora piu' blocchi). Fattori frazionari (5, 6, 7 tentativi per blocco da 4) solo nel test: con
    il blocco piccolo un fattore intero esaurisce subito o mai. Ritorna i problemi."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(cfg.out)) as tmp:
        for factor in factors:
            first = _guard_run(cfg, interface, sizes[0], block, factor, max_mutants, tmp)
            if first[3] is not None and first[3]["accepted"] >= 3 * block:
                break
        results = [first] + [_guard_run(cfg, interface, size, block, factor, max_mutants, tmp) for size in sizes[1:]]
    problems = []
    (s0, ids0, att0, ex0), rest = results[0], results[1:]
    if ex0 is None or ex0["accepted"] < 3 * block:
        problems.append(f"guard: {interface} not exhausted after 3 blocks with factors {factors}: "
                        f"the guard is not exercised ({ex0})")
    for size, ids, att, ex in rest:
        if ex != ex0 or att != att0 or ids != ids0:
            problems.append(f"guard: size {size} vs {s0}: exhausted {ex} vs {ex0}, attempts {att} vs {att0}, "
                            f"candidates {len(ids)} vs {len(ids0)}")
    print(f"guard: {interface}, sizes {sizes}, block {block}, factor {factor}: exhausted {ex0}, "
          f"{len(ids0)} candidates, {len(problems)} problems")
    return problems


def check_timing_and_sizes(cfg, size_by_family, default_size):
    """Voci timing (un run tagliato per walltime, uno normale) e dimensione per famiglia. Ritorna i problemi."""
    problems = []
    chunks = _level2_chunks(cfg)
    cut = [n_ for n_, c in chunks.items() if n_.endswith("__c000")]
    for n_ in cut:
        t = chunks[n_].get("timing", [])
        if len(t) < 2 or t[0].get("reason") != "walltime" or not t[0].get("simulations_this_run") \
                or "workers" in t[0] or t[-1].get("reason") != "done" or "workers" not in t[-1]:
            problems.append(f"{n_}: timing {t}")
    for n_, c in chunks.items():
        fam = n_[len("L2_"):].split("__I")[0]
        want = size_by_family.get(fam, default_size)
        if len(c["ids"]) != want:
            problems.append(f"{n_}: {len(c['ids'])} mutants, expected {want}")
        if not all("reason" in t and t.get("job") for t in c.get("timing", [])):
            problems.append(f"{n_}: timing entry without reason or job")
    # archivio vecchio (run.json di un altro job): non e' un run nuovo
    stale = cl2.timing_entry("JOB2", "a", True, {"job": "JOB1", "reason": "done"}, {"workers": 6}, 0)
    if stale.get("reason") != "nothing_fetched" or "workers" in stale:
        problems.append(f"stale tar counted as a run: {stale}")
    if cl2.timing_entry("JOB2", "a", False, None, None, 0).get("reason") != "nothing_fetched":
        problems.append("nothing fetched not recorded")
    print(f"timing and sizes: {len(chunks)} level-2 chunks, {len(cut)} cut by walltime first, "
          f"{len(problems)} problems")
    return problems


def check_config_errors(cfg):
    """Errori di config delle change level2-bigger-chunks, level2-time-limit-by-family e
    level2-fill-slots-fast-first: la campagna non deve partire."""
    problems = []
    bad = [{"CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY": {"no_such_family": 5}},
           {"CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY": {cfg["CLUSTERING_FAMILIES"][0]: 0}},
           {"clustering_level2_candidates_per_chunk": "12"},
           {"CLUSTERING_L2_DRAW_BLOCK": 0}]
    # change level2-time-limit-by-family
    fam0 = cfg["CLUSTERING_FAMILIES"][0]
    bad += [{"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {"no_such_family": "02:00:00"}},
            {"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam0: "6h"}},
            {"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam0: "25:00:00"}},
            {"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam0: "6:75:00"}},
            {"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam0: 21600}},
            {"CLUSTERING_L2_CHUNK_TIME_LIMIT": "6h"}]
    # change level2-fill-slots-fast-first
    bad += [{"CLUSTERING_L2_FAMILY_PRIORITY": ["no_such_family"]},
            {"CLUSTERING_L2_FAMILY_PRIORITY": [fam0, fam0]},
            {"CLUSTERING_L2_FAMILY_PRIORITY": fam0},
            {"CLUSTERING_L2_MAX_OPEN_PER_INTERFACE": 0},
            {"CLUSTERING_L2_MAX_OPEN_PER_INTERFACE": "4"}]
    for b in bad:
        saved = {k: cfg.c.get(k) for k in b}
        cfg.c.update(b)
        try:
            remote = ch.LocalRemote(os.path.join(os.path.dirname(cfg.out), "hpc_bad"), fake_simulator, workers=1)
            cl2.run_level2_campaign(cfg, remote, poll_interval=0.05, log=lambda *a: None, max_polls=0)
            problems.append(f"config {b} accepted")
        except ValueError as e:
            key = next(iter(b))
            if key not in str(e):
                problems.append(f"config {b}: message does not name {key}: {e}")
        finally:
            cfg.c.update(saved)
    print(f"config errors: {len(bad)} cases, {len(problems)} problems")
    return problems


# file della campagna con orari o che dipendono dall'ordine in cui finiscono i chunk
CAMPAIGN_LOGS = ("campaign.json", "STATUS.md", "report.jsonl", "report.json", "parents.json", "stopped.json",
                 "checks.jsonl", "kept_snapshot.json")


def _normalised(path, root):
    with open(path, "rb") as f:
        return f.read().replace(root.encode(), b"<ROOT>")


def compare_trees(a_root, b_root, sub):
    """Ritorna la lista dei file diversi (contenuto, con i percorsi radice normalizzati)."""
    a, b = os.path.join(a_root, sub), os.path.join(b_root, sub)
    diffs, n = [], 0
    for dirpath, _, files in os.walk(a):
        if "/chunks" in dirpath:            # payload e tar dei chunk: copie di lavoro
            continue
        for fname in files:
            pa = os.path.join(dirpath, fname)
            rel = os.path.relpath(pa, a)
            pb = os.path.join(b, rel)
            n += 1
            if fname == "timing.json":      # tempi di esecuzione: diversi per natura
                continue
            if fname in CAMPAIGN_LOGS and os.path.basename(dirpath) != "sim":
                continue
            if not os.path.isfile(pb):
                diffs.append(rel)
                continue
            ra, rb = _normalised(pa, a_root), _normalised(pb, b_root)
            if fname.endswith(".jsonl"):
                # una riga per simulazione, scritte nell'ordine in cui finiscono
                # (diverso fra esecuzioni con piu' worker): conta l'insieme delle righe
                ra, rb = sorted(ra.splitlines()), sorted(rb.splitlines())
            if ra != rb:
                diffs.append(rel)
    return n, diffs


def check_structure(root):
    """Problemi strutturali di una run (lista vuota se tutto torna)."""
    problems, n_chunks, n_done, n_removed = [], 0, 0, 0
    out = os.path.join(root, "output")
    clustered = set()
    for dirpath, _, files in os.walk(out):
        if os.path.basename(dirpath) == "sim" and "ids.json" in files:
            with open(os.path.join(dirpath, "ids.json")) as f:
                clustered |= {(dirpath, i) for i in json.load(f)}
    for dirpath, _, files in os.walk(out):
        if "chunk.json" in files and "/chunks" in dirpath:
            n_chunks += 1
            with open(os.path.join(dirpath, "chunk.json")) as f:
                c = json.load(f)
            if "rule" not in c or "replicates" in c:
                problems.append(f"{dirpath}/chunk.json: rule={'rule' in c}, replicates={c.get('replicates')}")
        if os.path.basename(dirpath) == "state" and "/chunks" not in dirpath:
            sim = os.path.dirname(dirpath)
            for fname in files:
                with open(os.path.join(dirpath, fname)) as f:
                    st = json.load(f)
                if st["status"] == "removed":
                    n_removed += 1
                    if (sim, st["id"]) in clustered:
                        problems.append(f"{st['id']}: removed but clustered")
                    continue
                if st["status"] != "done":
                    continue
                n_done += 1
                n = st["replicates"]
                with open(os.path.join(sim, "counts", st["id"] + ".jsonl")) as f:
                    recs = [json.loads(line) for line in f]
                keys = {(x["r"], x["p"]) for x in recs}
                seeds = {x["r"]: x["seed"] for x in recs}
                if not 4 <= n <= 15:
                    problems.append(f"{st['id']}: {n} replicates")
                if st.get("cap_reached") and n != 15:
                    problems.append(f"{st['id']}: cap_reached with {n} replicates")
                if keys != {(r, p) for r in range(1, n + 1) for p in range(rr.N_PROTOCOLS)}:
                    problems.append(f"{st['id']}: {len(keys)} simulations, expected {n * rr.N_PROTOCOLS}")
                if len(set(seeds.values())) != n or not all(0 <= v <= rr.SEED_MAX for v in seeds.values()):
                    problems.append(f"{st['id']}: seeds {seeds}")
    if n_chunks == 0 or n_done == 0 or n_removed == 0:
        problems.append(f"nothing checked ({n_chunks} chunks, {n_done} complete, {n_removed} removed candidates)")
    return problems, n_chunks, n_done, n_removed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(SCRIPT_DIR, "..", "..", "config", "config.yaml"))
    ap.add_argument("--families", nargs="+", default=["cell_cycle", "tnf_cell_fate"])
    ap.add_argument("--keep", action="store_true", help="non cancellare le cartelle temporanee")
    args = ap.parse_args()
    # configurazione ridotta: livello 1 = 2 chunk da 8 candidati per famiglia; fase 1 N 3, B 4, M 16;
    # fase 2 N 2, B 4, M 12 a chunk da 4 mutanti
    small = {"CLUSTERING_M_FACTOR": 2, "clustering_candidates_per_chunk": 8, "CLUSTERING_CAMPAIGN_MAX_CHUNKS": 3,
             "CLUSTERING_TOTAL_MAX_CHUNKS": 3, "clustering_level2_candidates_per_chunk": 4,
             "CLUSTERING_L2_DRAW_BLOCK": 4,
             # le mappe per famiglia della config vera nominano famiglie che il test non ha
             "CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY": {}, "CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {},
             # turni di prima: un chunk per interfaccia, senza priorita' (change level2-fill-slots-fast-first)
             "CLUSTERING_L2_FAMILY_PRIORITY": [], "CLUSTERING_L2_MAX_OPEN_PER_INTERFACE": 1,
             "CLUSTERING_PHASE1": {"N": 3, "B": 4, "M": 16}, "CLUSTERING_PHASE2": {"N": 2, "B": 4, "M": 12}}
    small["CLUSTERING_FAMILIES"] = list(args.families)
    tmp = tempfile.mkdtemp(prefix="physibench_repro_")
    ok = True
    try:
        roots = [os.path.join(tmp, "run1"), os.path.join(tmp, "run2")]
        for r in roots:
            print(f"=== run in {r}")
            run_pipeline(r, args.config, small, args.families)
        problems, n_chunks, n_done, n_removed = check_structure(roots[0])
        print(f"structure: {n_chunks} chunks, {n_done} complete candidates, {n_removed} removed, "
              f"{len(problems)} problems")
        for pr in problems[:20]:
            print("   PROBLEM", pr)
        ok &= not problems
        for sub in ("output", "data"):
            n, diffs = compare_trees(roots[0], roots[1], sub)
            print(f"{sub}: {n} files compared, {len(diffs)} different")
            for d in diffs[:20]:
                print("   DIFF", d)
            ok &= not diffs
        # due account HPC (change two-hpc-accounts-level2): stessi risultati della run a un account
        r4 = os.path.join(tmp, "run4")
        print(f"=== two accounts in {r4}")
        _, problems2 = run_two_accounts(r4, args.config, small, args.families)
        for pr in problems2[:20]:
            print("   PROBLEM", pr)
        ok &= not problems2
        for sub in ("output", "data"):
            n, diffs = compare_trees(roots[0], r4, sub)
            print(f"two accounts vs one, {sub}: {n} files compared, {len(diffs)} different")
            for d in diffs[:20]:
                print("   DIFF", d)
            ok &= not diffs
        # chunk piu' grossi (change level2-bigger-chunks): stessi risultati con chunk da 12, con chunk
        # da 4 e poi da 12 dopo un riavvio, con un taglio per walltime al primo invio e una dimensione
        # diversa per una famiglia; guardia dell'estrazione, tempi ed errori di config
        # limite per famiglia (change level2-time-limit-by-family): run5 con un limite per fam_b, run6 con
        # limiti diversi prima e dopo il riavvio; i risultati non devono cambiare
        fam_a, fam_b = args.families[0], args.families[-1]
        plans = {"run5": ([({"clustering_level2_candidates_per_chunk": 12,
                             "CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY": {fam_b: 8},
                             "CLUSTERING_L2_CHUNK_TIME_LIMIT": "06:00:00",
                             "CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam_b: "02:15:00"}}, None)], True),
                 "run6": ([({"clustering_level2_candidates_per_chunk": 4,
                             "CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam_a: "01:00:00"}}, 3),
                           ({"clustering_level2_candidates_per_chunk": 12,
                             "CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY": {fam_b: "03:00:00"}}, None)], False)}
        for name, (plan, kill) in plans.items():
            r = os.path.join(tmp, name)
            print(f"=== chunk sizes {plan} (walltime cut: {kill}) in {r}")
            cfg_r, remote_r = run_chunk_sizes(r, args.config, small, args.families, plan, kill_first=kill)
            problems_r = compare_level2(roots[0], r)
            n, diffs = compare_trees(roots[0], r, "data")
            problems_r += [f"data/{d} differs" for d in diffs]
            if name == "run5":
                problems_r += check_timing_and_sizes(cfg_r, {fam_b: 8}, 12)
                problems_r += check_time_limits(cfg_r, remote_r, {fam_b: "02:15:00"}, "06:00:00")
                problems_r += check_config_errors(cfg_r)
                itf = sorted(os.listdir(os.path.join(cfg_r.out, "level2")))
                itf = [d for d in itf if os.path.isdir(os.path.join(cfg_r.out, "level2", d))][0]
                problems_r += check_guard_invariance(cfg_r, itf)
            print(f"{name} vs run1: data {n} files compared, {len(problems_r)} problems")
            for pr in problems_r[:20]:
                print("   PROBLEM", pr)
            ok &= not problems_r
        # posti pieni, prima le veloci (change level2-fill-slots-fast-first): run7 con piu' chunk per
        # interfaccia, priorita', ritorni fuori ordine e un taglio; i risultati non devono cambiare
        r7 = os.path.join(tmp, "run7")
        print(f"=== fill slots, fast first in {r7}")
        _, problems7 = run_fill_slots(r7, args.config, small, args.families)
        problems7 += compare_level2(roots[0], r7)
        n, diffs = compare_trees(roots[0], r7, "data")
        problems7 += [f"data/{d} differs" for d in diffs]
        print(f"run7 vs run1: data {n} files compared, {len(problems7)} problems")
        for pr in problems7[:20]:
            print("   PROBLEM", pr)
        ok &= not problems7
        # il test deve saper fallire: con un altro REPLICATE_SEED i conteggi cambiano
        r3 = os.path.join(tmp, "run3")
        run_pipeline(r3, args.config, dict(small, REPLICATE_SEED=small.get("REPLICATE_SEED", 47) + 1),
                     args.families[:1], levels=1)
        n, diffs = compare_trees(roots[0], r3, os.path.join("output", "clustering", "level1", args.families[0], "sim", "counts"))
        changed = len(diffs) == n and n > 0
        print(f"REPLICATE_SEED + 1: {len(diffs)}/{n} count files differ -> {'OK' if changed else 'FAIL'}")
        ok &= changed
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print("REPRODUCIBLE" if ok else "NOT REPRODUCIBLE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
