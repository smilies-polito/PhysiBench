"""
clustering_level2_campaign.py
-----------------------------
Campagna della fase 2 (livello 2): i mutanti delle interfacce genitore (change level2-campaign,
adattata dal change budget-batch-maxmin-selection, spec hpc-execution/level2-campaign). Gira sul
client (daredevil), in uno screen:

  cd src/tasks && python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml
  python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml --pilot --interface EGFTNF__I010

- Genitori: le interfacce di output/clustering/parents.json, scritto da clustering_phase1.py
  (selezione a batch della fase 1 rigiocata sui dati del livello 1). Nessun altro.
- Per ogni genitore i mutanti si simulano in ordine di estrazione, a chunk di
  clustering_level2_candidates_per_chunk, con la regola, i protocolli, gli interruttori e i seed
  del livello 1. Un chunk in volo per interfaccia, salvo CLUSTERING_L2_MAX_OPEN_PER_INTERFACE (sotto).
- Selezione a batch (CLUSTERING_PHASE2 = {N, B, M}, CLUSTERING_STOP_F): contano solo i mutanti
  EFFETTIVI (completi). Quando i primi j*B effettivi di un'interfaccia sono noti e tutti i mutanti
  prima di loro sono finiti (j >= 2), si fa il controllo: max-min a N sul pool, r, f sul batch.
  L'interfaccia si ferma DA SOLA se f < STOP_F o al tetto M: kept.json (i modelli scelti) e
  stopped.json (motivo). Una fermata non riceve altri chunk; i chunk in volo si recuperano e i loro
  mutanti restano su disco ma non entrano nella selezione. La campagna esce quando tutte sono
  ferme (o esaurite) e non c'e' nulla in volo.
- Limite TOTALE di chunk in volo (CLUSTERING_TOTAL_MAX_CHUNKS), livello 1 + livello 2 + piloti,
  contato dal disco sotto un lock condiviso con la campagna di livello 1.
- Piu' account HPC (change two-hpc-accounts-level2): oltre al default (remote_url, tetto
  CLUSTERING_TOTAL_MAX_CHUNKS), gli account di CLUSTERING_L2_EXTRA_ACCOUNTS, ciascuno col suo tetto.
  Un chunk nuovo va all'account con piu' posti liberi (a parita', l'ordine del config), il campo
  "account" di chunks.json lo lega a quell'account per sempre (risottomissioni, squeue, scarico);
  senza campo e' il default. All'avvio si confrontano gli sha256 dei file che decidono i risultati.
- Posti a turno fra le famiglie, poi fra le interfacce di ciascuna (ordine delle scelte di fase 1).
- Freni a mano (non sostituiscono la regola): level2/STOP ferma tutto; level2/stop_list (famiglie
  o interfacce, una per riga) ferma quelle, segnate come fermate a mano. I chunk in volo finiscono
  sempre. Un nuovo avvio riprende da cio' che c'e' su disco.
- Chunk piu' grossi (change level2-bigger-chunks): mutanti per chunk per famiglia
  (CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY, altrimenti clustering_level2_candidates_per_chunk) e limite
  SLURM della fase 2 (CLUSTERING_L2_CHUNK_TIME_LIMIT, clustering_pipeline.make_remotes).
- Limite per famiglia (change level2-time-limit-by-family): CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY
  (famiglia -> "HH:MM:SS"), scelto a ogni invio (anche i reinvii) e scritto nel record del chunk
  (time_limit); le famiglie non elencate usano il limite dell'account.
- Posti pieni, prima le veloci (change level2-fill-slots-fast-first): CLUSTERING_L2_FAMILY_PRIORITY
  (lista di famiglie) da' i posti liberi prima alle interfacce senza chunk aperti nell'ordine di
  quella lista (le non elencate dopo); CLUSTERING_L2_MAX_OPEN_PER_INTERFACE (default 1) permette piu'
  chunk aperti per interfaccia, aperti solo se nessuna interfaccia senza chunk aspetta e se i mutanti
  gia' assegnati non bastano, secondo la resa, ad arrivare al prossimo controllo. Senza le due chiavi
  i turni sono quelli di prima.
- Guardia sull'estrazione: l'estrazione avanza a blocchi di CLUSTERING_L2_DRAW_BLOCK mutanti (fino ai
  multipli del blocco), ognuno con al massimo CLUSTERING_L2_DRAW_ATTEMPTS_FACTOR x blocco tentativi;
  il primo blocco corto rende l'interfaccia "estrazione esaurita" (exhausted.json). Non dipende
  dalla dimensione dei chunk.
- Tempi: ogni run scaricato lascia una voce "timing" nel record del chunk, anche se tagliato dal
  walltime (run.json scritto da clustering_pool_job.sh) o se non torna nulla.
- --pilot --interface I: CLUSTERING_LEVEL2_PILOT.chunks chunk di quell'interfaccia, regola vera, in
  output/clustering/level2_pilot/; poi esce. Stessi mutanti e seed che la campagna estrarrebbe.
- I conteggi non si cancellano mai: clustering_hpc._merge_tar li accoda soltanto.
"""

import argparse
import json
import os
import re
import time

import numpy as np

import clustering_hpc as ch
import clustering_pipeline as cp
import clustering_selection as cs
from clustering_campaign import (FINISHED, _count_lines, _now, _read_json, _write_json, open_chunks_on_disk,
                                 read_name_list, slots_lock)

PARENTS_FILE = "parents.json"


def _draw_index(interface):
    m = re.search(r"__I(\d+)$", interface)
    return int(m.group(1)) if m else 0


class InterfaceSet:
    """Stato di un'interfaccia nella campagna: chunk, estrazione dei mutanti, report."""

    def __init__(self, cfg, interface, root, pilot):
        self.cfg, self.interface, self.pilot = cfg, interface, pilot
        self.family = interface.split("__I")[0]
        self.dir = os.path.join(root, interface)
        self.sim = os.path.join(self.dir, "sim")
        os.makedirs(os.path.join(self.sim, "chunks"), exist_ok=True)
        self.set_name = ("P2_" if pilot else "L2_") + interface
        self.chunks_path = os.path.join(self.sim, "chunks", "chunks.json")
        self.chunks = _read_json(self.chunks_path, {})
        self.records_path = os.path.join(self.dir, "report.jsonl")
        self.exhausted_path = os.path.join(self.dir, "exhausted.json")
        self.exhausted = os.path.isfile(self.exhausted_path)
        self.stopped_path = os.path.join(self.dir, "stopped.json")
        self.stopped = _read_json(self.stopped_path)          # None finche' la regola non la ferma
        self.checks_path = os.path.join(self.dir, "checks.jsonl")
        self.last_report = (self.history(1) or [None])[-1]     # ultima riga di report.jsonl, o None

    def expectation(self, phase):
        """(effettivi attesi con i mutanti gia' assegnati, prossimo controllo), dall'ultima riga del report
        (change level2-fill-slots-fast-first, design D3): done + y x pending, con y = done / finiti
        (1 se nessuno e' finito); il controllo e' il prossimo multiplo di B da 2B, al massimo M."""
        r = self.last_report or {}
        done = r.get("complete", 0)
        finished = done + r.get("removed", 0) + r.get("discarded", 0)
        pending = max(0, self.assigned() - finished)
        y = done / finished if finished else 1.0
        eff = r.get("effective_in_prefix", 0)
        target = min(phase["M"], max(2, eff // phase["B"] + 1) * phase["B"])
        return done + y * pending, target

    def save(self):
        _write_json(self.chunks_path, self.chunks)

    def assigned(self):
        return sum(len(c["ids"]) for c in self.chunks.values())

    def open_count(self):
        return sum(1 for c in self.chunks.values() if not c["complete"])

    def draw(self):
        return _read_json(os.path.join(self.dir, "draw.json"), {}) or {}

    def open_chunk(self, size, set_cfg, attempts_factor, log=print, account=None, block=60):
        """Nuovo chunk con i prossimi `size` mutanti non assegnati; None (e interfaccia esaurita) se la
        guardia scatta.
        account: l'account HPC su cui il chunk partira' e restera' (change two-hpc-accounts-level2);
        None = nessun campo, cioe' l'account di default.
        block (change level2-bigger-chunks, design D3): l'estrazione avanza a blocchi che finiscono ai
        multipli di `block`, ognuno con al massimo attempts_factor x block tentativi; il primo blocco
        corto rende l'interfaccia esaurita. Cosi' dove (e se) si esaurisce dipende solo dalla sequenza
        dei tentativi, non dalla dimensione dei chunk; con block 60 e' l'estrazione fatta finora
        (chunk da 60). I mutanti estratti oltre il chunk restano in draw.json per il chunk dopo."""
        start = self.assigned()
        need = start + size
        have = len(self.draw().get("candidates") or [])
        rec = None
        while have < need:
            target = (have // block + 1) * block
            rec = cp.mutant_draw(self.cfg, self.interface, self.dir, target, max_attempts=attempts_factor * block)
            if len(rec["candidates"]) < target:
                self.exhausted = True
                _write_json(self.exhausted_path, {"time": _now(), "interface": self.interface,
                                                  "accepted": len(rec["candidates"]), "requested": target,
                                                  "attempts": rec["attempts"], "rejected": rec["rejected"],
                                                  "max_attempts_per_block": attempts_factor * block,
                                                  "block": block, "chunk_size": size})
                log(f"[level2] {self.interface}: estrazione esaurita ({len(rec['candidates'])}/{target} "
                    f"dopo {rec['attempts']} tentativi, scarti {rec['rejected']})")
                return None
            have = len(rec["candidates"])
        if rec is None:
            rec = cp.mutant_draw(self.cfg, self.interface, self.dir, need)     # gia' estratti: non estrae nulla
        part = cp.mutant_items(rec, self.dir, self.family)[start:start + size]
        name = ch._chunk_name(self.set_name, len(self.chunks))
        local = os.path.join(self.sim, "chunks", name, "payload")
        ch._prepare_chunk(local, name, part, set_cfg)
        self.chunks[name] = {"ids": [c["id"] for c in part], "shipped": False, "job": None, "complete": False,
                             "submissions": 0, "no_progress": 0, "sims_seen": 0, "opened_at": _now()}
        if account is not None:
            self.chunks[name]["account"] = account
        self.save()
        return name

    def statuses(self):
        out = {}
        for c in self.chunks.values():
            for cid in c["ids"]:
                out[cid] = _read_json(os.path.join(self.sim, "state", cid + ".json"))
        return out

    def record(self, chunk_name, phase, stop_f, base_seed, base_draws):
        """Una riga di report (append-only) e, se ci sono controlli nuovi, la selezione a batch.

        Prefisso finito: i mutanti con indice di estrazione minore del primo non ancora finito.
        Gli effettivi (completi) di quel prefisso, in ordine di estrazione, vanno a
        clustering_selection.batch_maxmin: cosi' il controllo con j*B effettivi usa sempre gli
        stessi mutanti, qualunque sia l'ordine in cui i chunk sono finiti."""
        states = self.statuses()
        by = {"done": [], "removed": [], "discarded": [], "active": [], None: []}
        for cid, st in states.items():
            by[st["status"] if st else None].append(cid)
        idx = lambda c: int(c.rsplit("__M", 1)[1])
        order = sorted(states, key=idx)
        prefix = []
        for cid in order:
            st = states[cid]
            if not st or st["status"] not in FINISHED:
                break
            prefix.append(cid)
        effective = [c for c in prefix if states[c]["status"] == "done"]
        reps = [states[c]["replicates"] for c in by["done"]]
        draw = self.draw()
        rec = {"time": _now(), "chunk": chunk_name, "interface": self.interface, "family": self.family,
               "pilot": self.pilot, "drawn": len(states), "complete": len(by["done"]), "removed": len(by["removed"]),
               "discarded": len(by["discarded"]), "active": len(by["active"]) + len(by[None]),
               "cap_reached": sum(1 for c in by["done"] if states[c].get("cap_reached")),
               "replicate_distribution": {str(r): reps.count(r) for r in sorted(set(reps))},
               "rule": cp.rule_params(self.cfg), "params": phase, "stop_f": stop_f,
               "effective_in_prefix": len(effective), "draw_attempts": draw.get("attempts"),
               "draw_rejected": draw.get("rejected")}
        if self.stopped is None and len(effective) >= 2 * phase["B"]:
            sigs = cs.load_signatures(self.sim, effective)
            _, D, _ = cs.energy_matrix_cached(self.sim, effective, [sigs[i] for i in effective])
            res = cs.batch_maxmin(D, phase["N"], phase["B"], phase["M"], stop_f)
            done_checks = 0
            if os.path.isfile(self.checks_path):
                with open(self.checks_path) as f:
                    done_checks = sum(1 for ln in f if ln.strip())
            with open(self.checks_path, "a") as f:
                for c in res["checks"][done_checks:]:
                    f.write(json.dumps(dict(c, picks=[effective[i] for i in c["picks"]], time=_now())) + "\n")
            rec.update({"checks_done": len(res["checks"]), "state": res["state"]})
            if res["checks"]:
                last = res["checks"][-1]
                rec.update({"last_check": {k: last[k] for k in ("n_pool", "n_batch", "r", "cover", "n_far", "f")}})
            if res["final"] is not None:
                fin = res["final"]
                n_pool = fin["n_pool"]
                np.save(os.path.join(self.dir, "D.npy"), D[:n_pool, :n_pool])
                kept = {"interface": self.interface, "family": self.family,
                        "kept": [effective[i] for i in fin["picks"]], "r": fin["r"], "cover": fin["cover"],
                        "n_effective": n_pool, "params": phase, "stop_f": stop_f,
                        "random_baseline": cs.random_min_distance(D[:n_pool, :n_pool], phase["N"], base_draws, base_seed),
                        "inspect_first": [effective[i] for i in fin["picks"]],
                        "sim_dir": self.sim, "models_dir": os.path.join(self.dir, "models")}
                _write_json(os.path.join(self.dir, "kept.json"), kept)
                self.stopped = {"time": _now(), "reason": "f" if res["state"] == "stopped_f" else "cap",
                                "n_effective": n_pool, "checks": len(res["checks"]), "r": fin["r"]}
                _write_json(self.stopped_path, self.stopped)
                rec["stopped"] = self.stopped
        elif self.stopped is not None:
            rec["stopped"] = self.stopped
        with open(self.records_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _write_json(os.path.join(self.dir, "report.json"), rec)
        self.last_report = rec
        return rec

    def history(self, n=4):
        if not os.path.isfile(self.records_path):
            return []
        with open(self.records_path) as f:
            lines = [json.loads(ln) for ln in f if ln.strip()]
        return lines[-n:]

    def sims_done(self):
        return sum(_count_lines(os.path.join(self.sim, "counts", cid + ".jsonl"))
                   for c in self.chunks.values() for cid in c["ids"])


def read_parents(out):
    """[(famiglia, [interfacce nell'ordine delle scelte di fase 1])] da parents.json."""
    data = _read_json(os.path.join(out, PARENTS_FILE))
    if data is None:
        raise RuntimeError(f"{os.path.join(out, PARENTS_FILE)} not found: run clustering_phase1.py first")
    fams = {}
    for p in sorted(data["parents"], key=lambda p: p["position"]):
        fams.setdefault(p["family"], []).append(p["interface"])
    order = list(dict.fromkeys(p["family"] for p in data["parents"]))
    return [(f, fams[f]) for f in order]


def write_status(root, out, fams, sets, meta, cores_per_chunk, caps, pilot, phase, default):
    """STATUS.md in italiano: testa, poi per famiglia un riassunto e una riga per interfaccia.
    caps: account -> tetto, in ordine (default per primo; change two-hpc-accounts-level2)."""
    now = time.time()
    start = meta["starts"][-1]
    mine = sum(s.open_count() for s in sets.values())
    total = open_chunks_on_disk(out)
    total_max = sum(caps.values())
    per_account = ", ".join(f"{a} {open_chunks_on_disk(out, a, default)} su {cap}" for a, cap in caps.items())
    sims = sum(s.sims_done() for s in sets.values())
    hours = max(1e-9, (now - meta["started_epoch"]) / 3600)
    stops = read_name_list(os.path.join(root, "stop_list"))
    manual = lambda s: s.interface in stops or s.family in stops
    n_f = sum(1 for s in sets.values() if s.stopped and s.stopped["reason"] == "f")
    n_cap = sum(1 for s in sets.values() if s.stopped and s.stopped["reason"] == "cap")
    n_man = sum(1 for s in sets.values() if not s.stopped and manual(s))
    n_ex = sum(1 for s in sets.values() if s.exhausted and not s.stopped)
    L = [f"# Campagna della fase 2 (livello 2){' (PILOTA)' if pilot else ''}", "",
         f"Aggiornato: {_now()}  ",
         f"Partita: {meta['started']}  ",
         f"Regola: N = {phase['N']} scelti, controllo ogni B = {phase['B']} effettivi (dal secondo), tetto M = "
         f"{phase['M']}, stop se f < {meta['starts'][-1]['stop_f']}  ",
         f"Chunk della fase 2 in volo: {mine} ({mine * cores_per_chunk} core)  ",
         f"Chunk in volo in totale (livello 1 + livello 2 + piloti): {total} su {total_max}  ",
         f"Chunk in volo per account: {per_account}  ",
         f"Simulazioni fatte: {sims}; in media circa {sims / hours:.0f} all'ora dall'inizio  ",
         f"Interfacce: {len(sets)}; ferme per f {n_f}, al tetto {n_cap}, a mano {n_man}, estrazione esaurita {n_ex}, "
         f"in corso {len(sets) - n_f - n_cap - n_man - n_ex}  ",
         f"Stop globale: {'si' if os.path.exists(os.path.join(root, 'STOP')) else 'no'}  ",
         f"Stop selettivo: {', '.join(stops) if stops else 'nessuno'}  ",
         f"Turni: {'priorita ' + ', '.join(start['family_priority']) if start.get('family_priority') else 'a rotazione fra le famiglie'}; "
         f"chunk aperti per interfaccia al massimo {start.get('max_open_per_interface', 1)}  ", ""]
    for fam in fams:
        fs = [s for s in sets.values() if s.family == fam]
        last = {s.interface: (s.history() or [None])[-1] for s in fs}
        tot = {k: sum((r or {}).get(k, 0) for r in last.values())
               for k in ("drawn", "complete", "removed", "discarded", "cap_reached")}
        L += [f"## {fam}",
              f"- {len(fs)} interfacce: mutanti estratti {tot['drawn']}, effettivi {tot['complete']}, tolti dal filtro "
              f"zeri {tot['removed']}, scartati per fallimento {tot['discarded']}, arrivati a 15 repliche "
              f"{tot['cap_reached']}", "",
              "| interfaccia | estratti | effettivi | tolti | scartati | 15 rip. | verso il controllo | controlli (f) "
              "| r | cover | stato |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in fs:
            r = last[s.interface]
            if s.stopped:
                state = "ferma per f" if s.stopped["reason"] == "f" else "ferma al tetto"
            elif manual(s):
                state = "ferma a mano"
            elif s.exhausted:
                state = "esaurita"
            else:
                k = s.open_count()
                state = (f"in volo ({k})" if k > 1 else "in volo") if k else "in attesa"
            checks = []
            if os.path.isfile(s.checks_path):
                with open(s.checks_path) as f:
                    checks = [json.loads(ln) for ln in f if ln.strip()]
            fs_txt = ", ".join(f"{c['n_far']}/{c['n_batch']}" for c in checks) or "–"
            rr_ = f"{checks[-1]['r']:.3f}" if checks and checks[-1]["r"] is not None else "–"
            cv = f"{checks[-1]['cover']:.3f}" if checks else "–"
            if r is None:
                L.append(f"| {s.interface} | 0 | 0 | 0 | 0 | 0 | 0 / {2 * phase['B']} | – | – | – | {state} |")
                continue
            eff = r.get("effective_in_prefix", 0)
            nxt = "–" if s.stopped else f"{eff} / {min(phase['M'], (max(2, eff // phase['B'] + 1)) * phase['B'])}"
            L.append(f"| {s.interface} | {r['drawn']} | {r['complete']} | {r['removed']} | {r['discarded']} | "
                     f"{r['cap_reached']} | {nxt} | {fs_txt} | {rr_} | {cv} | {state} |")
        L.append("")
    tmp = os.path.join(root, "STATUS.md.tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, os.path.join(root, "STATUS.md"))


RUN_FILE = "run.json"


def run_info(tar_path):
    """run.json dell'archivio di un chunk (scritto da clustering_pool_job.sh a ogni uscita, change
    level2-bigger-chunks), o None se manca (script vecchio) o non si legge."""
    import tarfile
    try:
        with tarfile.open(tar_path) as t:
            f = t.extractfile(RUN_FILE)
            return json.load(f) if f is not None else None
    except (KeyError, OSError, ValueError, tarfile.TarError):
        return None


def timing_entry(job, account, fetched, run, summary, sims_delta):
    """Voce "timing" di un run scaricato (change level2-bigger-chunks, design D4).

    reason: done / walltime / exit dal run.json; nothing_fetched se non e' tornato nulla o se
    l'archivio e' di un run precedente (job diverso); unknown se manca run.json (script vecchio).
    Con summary.json del worker (run arrivato in fondo) si tengono i suoi campi, come prima della
    change; senza, simulazioni = aumento contato qui e durata = fine - inizio del job.
    Le voci scritte prima della change non hanno reason: erano tutte run arrivati in fondo (done)."""
    e = {"job": job, "account": account}
    if not fetched:
        return dict(e, reason="nothing_fetched")
    if run is not None and str(run.get("job")) != str(job):
        return dict(e, reason="nothing_fetched", stale_tar_of=run.get("job"))
    if run is not None:
        e.update(reason=run.get("reason"), exit_code=run.get("exit_code"), node=run.get("node"),
                 start=run.get("start"), end=run.get("end"))
    else:
        e["reason"] = "unknown"
    if summary is not None and e["reason"] != "walltime":
        e.update({k: summary.get(k) for k in ("simulations_this_run", "simulation_seconds_this_run",
                                               "wall_seconds_this_run", "workers", "complete")})
    else:
        e["simulations_this_run"] = sims_delta
        if run is not None and run.get("start") is not None and run.get("end") is not None:
            e["wall_seconds_this_run"] = float(run["end"]) - float(run["start"])
    return e


def _positive_int(value, key):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"[level2] {key} must be an integer >= 1, got {value!r}")
    return value


def chunk_sizes(cfg):
    """Dimensioni dei chunk della fase 2 (change level2-bigger-chunks, design D1), validate:
    (default, {famiglia: mutanti}, blocco dell'estrazione)."""
    default = _positive_int(cfg["clustering_level2_candidates_per_chunk"], "clustering_level2_candidates_per_chunk")
    by_family = cfg.c.get("CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY") or {}
    if not isinstance(by_family, dict):
        raise ValueError(f"[level2] CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY must be a mapping family -> size, "
                         f"got {by_family!r}")
    by_family = {str(f): _positive_int(n, f"CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY[{f}]") for f, n in by_family.items()}
    block = _positive_int(cfg.c.get("CLUSTERING_L2_DRAW_BLOCK", 60), "CLUSTERING_L2_DRAW_BLOCK")
    return default, by_family, block


MAX_TIME_LIMIT_SECONDS = 24 * 3600     # MaxTime della partizione cpu_sapphire


def _time_limit(value, key):
    """Un limite SLURM "H:MM:SS" o "HH:MM:SS", al massimo 24 h (change level2-time-limit-by-family)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", value) if isinstance(value, str) else None
    if m is None or int(m.group(2)) > 59 or int(m.group(3)) > 59:
        raise ValueError(f"[level2] {key} must be a string H:MM:SS or HH:MM:SS, got {value!r}")
    h, mi, se = (int(g) for g in m.groups())
    if h * 3600 + mi * 60 + se > MAX_TIME_LIMIT_SECONDS:
        raise ValueError(f"[level2] {key} must be at most 24:00:00 (partition MaxTime), got {value!r}")
    return value


def time_limits(cfg):
    """Limiti SLURM della fase 2 per famiglia (change level2-time-limit-by-family, design D2), validati:
    {famiglia: "HH:MM:SS"}. Valida anche CLUSTERING_L2_CHUNK_TIME_LIMIT, se c'e' (il limite delle
    famiglie non elencate, gia' messo negli account da clustering_pipeline.make_remotes)."""
    if cfg.c.get("CLUSTERING_L2_CHUNK_TIME_LIMIT") is not None:
        _time_limit(cfg.c["CLUSTERING_L2_CHUNK_TIME_LIMIT"], "CLUSTERING_L2_CHUNK_TIME_LIMIT")
    by_family = cfg.c.get("CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY") or {}
    if not isinstance(by_family, dict):
        raise ValueError(f"[level2] CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY must be a mapping family -> "
                         f"time limit, got {by_family!r}")
    return {str(f): _time_limit(t, f"CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY[{f}]") for f, t in by_family.items()}


def fill_rules(cfg):
    """Turni e chunk in piu' per interfaccia (change level2-fill-slots-fast-first, design D4), validati:
    (priorita' delle famiglie [lista, vuota = turni di prima], massimo di chunk aperti per interfaccia).
    Le famiglie sconosciute si controllano in run_level2_campaign, come per le altre mappe."""
    prio = cfg.c.get("CLUSTERING_L2_FAMILY_PRIORITY")
    if prio is None:
        prio = []
    if not isinstance(prio, list) or not all(isinstance(f, str) for f in prio):
        raise ValueError(f"[level2] CLUSTERING_L2_FAMILY_PRIORITY must be a list of base models, got {prio!r}")
    dup = sorted({f for f in prio if prio.count(f) > 1})
    if dup:
        raise ValueError(f"[level2] CLUSTERING_L2_FAMILY_PRIORITY names {dup} more than once")
    max_open = cfg.c.get("CLUSTERING_L2_MAX_OPEN_PER_INTERFACE")
    max_open = _positive_int(1 if max_open is None else max_open, "CLUSTERING_L2_MAX_OPEN_PER_INTERFACE")
    return prio, max_open


def run_level2_campaign(cfg, remote, pilot_interface=None, pilot_chunks=None, poll_interval=30,
                        max_no_progress=2, log=print, sleep=time.sleep, max_polls=None):
    """Campagna della fase 2; con pilot_interface fa solo il pilota su quell'interfaccia ed esce.
    Senza pilota esce quando ogni interfaccia e' ferma (regola, tetto, a mano o esaurita) e non c'e'
    nulla in volo, o dopo STOP. max_polls (per i test): esce dopo tanti giri, come un'interruzione.
    remote: un solo remote (account di default, tetto CLUSTERING_TOTAL_MAX_CHUNKS) oppure, change
    two-hpc-accounts-level2, gli account di clustering_pipeline.make_remotes: nome -> {"remote", "cap"},
    default per primo. Il pilota usa solo l'account di default."""
    pilot = pilot_interface is not None
    out = cfg.out
    root = os.path.join(out, "level2_pilot" if pilot else "level2")
    os.makedirs(root, exist_ok=True)
    set_cfg = cp.set_cfg(cfg)
    phase = {k: int(v) for k, v in cfg["CLUSTERING_PHASE2"].items()}
    stop_f = float(cfg["CLUSTERING_STOP_F"])
    base_seed, base_draws = int(cfg["CLUSTERING_RANDOM_BASELINE_SEED"]), int(cfg["CLUSTERING_RANDOM_BASELINE_DRAWS"])
    size, size_by_family, block = chunk_sizes(cfg)
    limit_by_family = time_limits(cfg)
    priority, max_open = fill_rules(cfg)
    total_max = int(cfg["CLUSTERING_TOTAL_MAX_CHUNKS"])
    factor = int(cfg["CLUSTERING_L2_DRAW_ATTEMPTS_FACTOR"])
    cores = int(cfg.c.get("CLUSTERING_CHUNK_CORES", 32))
    if pilot:
        pilot_chunks = int(pilot_chunks or cfg["CLUSTERING_LEVEL2_PILOT"]["chunks"])
    default = cp.default_account_name(cfg)
    accounts = dict(remote) if isinstance(remote, dict) else {default: {"remote": remote, "cap": total_max}}
    if next(iter(accounts)) != default:
        raise ValueError(f"[level2] the first account must be the default one ({default}), got {list(accounts)}")
    if pilot:
        accounts = {default: accounts[default]}
    caps = {a: int(v["cap"]) for a, v in accounts.items()}

    def account_of(c):
        """Account di un chunk: il campo account, o il default per i chunk scritti prima del change."""
        return c.get("account", default)

    def remote_of(c):
        return accounts[account_of(c)]["remote"]

    sets, fams, fam_itfs = {}, [], {}

    def add_family(fam, interfaces):
        fams.append(fam)
        fam_itfs[fam] = list(interfaces)
        for itf in interfaces:
            sets[itf] = InterfaceSet(cfg, itf, root, pilot)

    if pilot:
        add_family(pilot_interface.split("__I")[0], [pilot_interface])
    else:
        for fam, itfs in read_parents(out):
            add_family(fam, itfs)
        log(f"[level2] {len(sets)} parents from {PARENTS_FILE}")
    # un chunk su un account non (piu') configurato andrebbe perso in silenzio: meglio fermarsi subito
    unknown = [(name, account_of(c)) for s in sets.values() for name, c in s.chunks.items()
               if account_of(c) not in accounts]
    if unknown:
        raise RuntimeError(f"[level2] chunks on accounts that are not configured: {unknown[:5]}"
                           f"{' ...' if len(unknown) > 5 else ''} -- add the account back "
                           f"(CLUSTERING_L2_EXTRA_ACCOUNTS, max_chunks 0 to drain it) before resuming")
    log(f"[level2] accounts: " + ", ".join(f"{a} (cap {cap})" for a, cap in caps.items()))
    unknown_fams = sorted(set(size_by_family) - set(fams))
    if unknown_fams and not pilot:
        raise ValueError(f"[level2] CLUSTERING_L2_CHUNK_SIZE_BY_FAMILY: {unknown_fams} are not base models of "
                         f"the campaign ({fams})")
    unknown_fams = sorted(set(limit_by_family) - set(fams))
    if unknown_fams and not pilot:
        raise ValueError(f"[level2] CLUSTERING_L2_CHUNK_TIME_LIMIT_BY_FAMILY: {unknown_fams} are not base models "
                         f"of the campaign ({fams})")
    unknown_fams = sorted(set(priority) - set(fams))
    if unknown_fams and not pilot:
        raise ValueError(f"[level2] CLUSTERING_L2_FAMILY_PRIORITY: {unknown_fams} are not base models of the "
                         f"campaign ({fams})")
    if pilot:
        max_open = 1                            # il pilota resta a un chunk alla volta (design, Non-Goals)
    meta_path = os.path.join(root, "campaign.json")
    meta = _read_json(meta_path) or {"started": _now(), "started_epoch": time.time()}
    meta.setdefault("starts", []).append({"time": _now(), "pilot_interface": pilot_interface, "phase": phase,
                                          "stop_f": stop_f,
                                          "chunk_size": size, "chunk_size_by_family": size_by_family,
                                          "draw_block": block,
                                          "time_limit": getattr(accounts[default]["remote"], "time_limit", None),
                                          "time_limit_by_family": limit_by_family,
                                          "family_priority": priority, "max_open_per_interface": max_open,
                                          "total_max": total_max, "accounts": caps,
                                          "draw_attempts_factor": factor, "rule": set_cfg["rule"],
                                          "zero_fraction": set_cfg["zero_fraction"]})
    _write_json(meta_path, meta)

    def eligible(s, stops):
        """Senza chunk aperti: come prima. Con chunk aperti (change level2-fill-slots-fast-first, design
        D3): solo sotto il massimo per interfaccia e se i mutanti gia' assegnati non bastano, secondo la
        resa dell'interfaccia, ad arrivare al prossimo controllo (spreco al controllo limitato)."""
        if s.stopped or s.exhausted or s.interface in stops or s.family in stops:
            return False
        if pilot and len(s.chunks) >= pilot_chunks:
            return False
        n_open = s.open_count()
        if n_open == 0:
            return True
        if n_open >= max_open:
            return False
        expected, target = s.expectation(phase)
        return expected < target

    rank = {f: i for i, f in enumerate(priority)}

    def next_eligible(stops):
        """Turni ricavati dal disco (un riavvio li ritrova uguali). Prima le interfacce senza chunk aperti
        (change level2-fill-slots-fast-first, design D2). Senza priorita': poi l'interfaccia con meno
        chunk, la posizione nella sua famiglia, l'ordine di passaggio della famiglia (a ogni giro la 1a
        interfaccia di ogni famiglia, poi la 2a, ...). Con CLUSTERING_L2_FAMILY_PRIORITY: poi il rango
        della famiglia (le non elencate dopo, nell'ordine di parents.json), meno chunk, posizione."""
        best = None
        for fi, fam in enumerate(fams):
            r = rank.get(fam, len(priority) + fi)
            for pos, itf in enumerate(fam_itfs[fam]):
                s = sets[itf]
                if eligible(s, stops):
                    n_open = s.open_count()
                    key = (n_open, r, len(s.chunks), pos) if priority else (n_open, len(s.chunks), pos, fi)
                    if best is None or key < best[0]:
                        best = (key, s)
        return best[1] if best else None

    write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
    polls = 0
    while True:
        stop = (not pilot) and os.path.exists(os.path.join(root, "STOP"))
        stops = set(read_name_list(os.path.join(root, "stop_list")))
        if not stop:
            with slots_lock(out):
                # posti liberi per account, contati dal disco (livello 1 e piloti stanno sul default)
                free = {a: cap - open_chunks_on_disk(out, a, default) for a, cap in caps.items()}
                while True:
                    acc = max(free, key=free.get)       # piu' posti liberi; a parita' l'ordine del config
                    if free[acc] <= 0:
                        break
                    s = next_eligible(stops)
                    if s is None:
                        break
                    n_open = s.open_count()
                    expected, target = s.expectation(phase)
                    name = s.open_chunk(size_by_family.get(s.family, size), set_cfg, factor, log=log,
                                        account=acc, block=block)
                    if name is None:
                        write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
                        continue
                    # change level2-fill-slots-fast-first, design D3: per verificare il limite allo spreco
                    s.chunks[name].update({"open_at_open": n_open, "expected_at_open": round(expected, 3),
                                           "target_at_open": target})
                    s.save()
                    free[acc] -= 1
                    log(f"[level2] opened {name} ({len(s.chunks[name]['ids'])} mutants, account {acc}"
                        + (f", {n_open + 1} open, expected {expected:.0f}/{target}" if n_open else "") + ")")
        for s in sets.values():
            for name, c in s.chunks.items():
                if c["job"] is None and not c["complete"]:
                    rem = remote_of(c)                 # sempre l'account del chunk, anche per i parziali
                    if not c["shipped"]:
                        rem.ship(os.path.join(s.sim, "chunks", name, "payload"), name)
                        c["shipped"] = True
                    # limite della famiglia, altrimenti quello dell'account (change level2-time-limit-by-family)
                    limit = limit_by_family.get(s.family) or getattr(rem, "time_limit", None)
                    c["job"] = rem.submit(name, time_limit=limit)
                    c["submissions"] += 1
                    c["submitted_at"] = time.time()
                    c["time_limit"] = limit
                    s.save()
                    log(f"[level2] submitted {name} (submission {c['submissions']}, job {c['job']}, "
                        f"limit {limit}, account {account_of(c)})")
        in_flight = any(c["job"] is not None for s in sets.values() for c in s.chunks.values())
        if not in_flight:
            if stop:
                write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
                log("[level2] stopped (STOP)")
                return sets
            if pilot and all(len(s.chunks) >= pilot_chunks or s.exhausted or s.stopped for s in sets.values()):
                write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
                log("[level2] pilot finished")
                return sets
            stops_now = set(read_name_list(os.path.join(root, "stop_list")))
            if not pilot and all(s.stopped or s.exhausted or s.interface in stops_now or s.family in stops_now
                                 for s in sets.values()):
                write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
                meta["finished"] = {"time": _now(), "stopped_f": sum(1 for s in sets.values() if s.stopped and s.stopped["reason"] == "f"),
                                    "stopped_cap": sum(1 for s in sets.values() if s.stopped and s.stopped["reason"] == "cap")}
                _write_json(meta_path, meta)
                log("[level2] every interface has stopped: campaign finished")
                return sets
        polls += 1
        if max_polls is not None and polls > max_polls:
            return sets
        sleep(poll_interval)
        fetched_any = False
        for s in sets.values():
            for name, c in s.chunks.items():
                if c["job"] is None or remote_of(c).alive(c["job"]) is not False:
                    continue
                tar = os.path.join(s.sim, "chunks", name, "clustering.tar")
                job = c["job"]
                fetched = remote_of(c).fetch(name, tar)
                run = run_info(tar) if fetched else None
                summary = ch._merge_tar(tar, s.sim) if fetched else None
                c["job"] = None
                sims_before = c.get("sims_seen", 0)
                sims, statuses = ch._chunk_progress(s.sim, c["ids"])
                progressed = sims > sims_before
                c["sims_seen"] = sims
                c["no_progress"] = 0 if progressed else c["no_progress"] + 1
                c["complete"] = all(st in FINISHED for st in statuses.values())
                c.setdefault("timing", []).append(timing_entry(job, account_of(c), fetched, run, summary,
                                                               sims - sims_before))
                s.save()
                log(f"[level2] {name}: {'fetched' if fetched else 'NOTHING FETCHED'}, simulations {sims}, "
                    f"complete={c['complete']}")
                if not c["complete"] and c["no_progress"] >= max_no_progress:
                    raise RuntimeError(f"[level2] chunk {name}: {c['no_progress']} submissions without progress "
                                       f"-- check the HPC (container, tools, paths) before resuming")
                was_stopped = s.stopped is not None
                rec = s.record(name, phase, stop_f, base_seed, base_draws)
                fetched_any = True
                if "last_check" in rec:
                    lc = rec["last_check"]
                    log(f"[level2] {s.interface}: {rec['checks_done']} checks, last f {lc['n_far']}/{lc['n_batch']}, "
                        f"r {lc['r']:.3f}")
                if s.stopped and not was_stopped:
                    log(f"[level2] {s.interface}: STOPPED ({s.stopped['reason']}) at {s.stopped['n_effective']} effective")
        if fetched_any:
            write_status(root, out, fams, sets, meta, cores, caps, pilot, phase, default)
            _write_json(meta_path, meta)


def _account_manifest(remote, timeout=600):
    """Problemi e sha256 dei file che decidono i risultati, nella cartella base di un account HPC:
    script del pool, tools/ (senza __pycache__), config_template/, container.sif. Ritorna
    (mancanti, {percorso relativo: sha256})."""
    script = remote.script
    cmd = (f"cd {remote.base} || exit 3; "
           f"for d in jobs results logs; do test -d $d || echo MISSING $d; done; "
           f"test -f {script} || echo MISSING {script}; "
           f"test -f container.sif || echo MISSING container.sif; "
           f"{{ find {script} tools config_template -path '*/__pycache__' -prune -o -type f -print0 2>/dev/null "
           f"| LC_ALL=C sort -z | xargs -0 -r sha256sum; test -f container.sif && sha256sum container.sif; }}")
    out = remote._ssh(cmd, timeout=timeout)
    missing, hashes = [], {}
    for line in out.splitlines():
        if line.startswith("MISSING "):
            missing.append(line.split(" ", 1)[1])
        elif len(line) > 66 and line[64:66] == "  ":
            hashes[line[66:]] = line[:64]
    return missing, hashes


def preflight_accounts(accounts, default, log=print, manifest=_account_manifest):
    """Prima di partire (change two-hpc-accounts-level2, design D5): ogni account aggiuntivo deve
    avere jobs/, results/, logs/, lo script e il container, e gli stessi sha256 dell'account di
    default per script, tools/, config_template/ e container.sif. Altrimenti RuntimeError con il
    primo file che non torna. La sandbox non si controlla: si ricostruisce solo dal .sif."""
    if len(accounts) < 2:
        return
    ref_missing, ref = manifest(accounts[default]["remote"])
    if ref_missing or not ref:
        raise RuntimeError(f"[level2] preflight: default account {default}: missing {ref_missing or 'every file'}")
    for name, a in accounts.items():
        if name == default:
            continue
        missing, got = manifest(a["remote"])
        if missing:
            raise RuntimeError(f"[level2] preflight: account {name}: missing {', '.join(missing)}")
        for path in sorted(set(ref) | set(got)):
            if ref.get(path) != got.get(path):
                what = ("missing" if path not in got else "extra" if path not in ref else "different sha256")
                raise RuntimeError(f"[level2] preflight: account {name}: {path} {what} "
                                   f"(compared with {default})")
        log(f"[level2] preflight: account {name} ok ({len(got)} files identical to {default})")


def main():
    ap = argparse.ArgumentParser(description="Campagna del clustering di livello 2 (stop: level2/STOP, level2/stop_list)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilot", action="store_true", help="pilota su una sola interfaccia (--interface)")
    ap.add_argument("--interface", help="interfaccia del pilota, es. EGFTNF__I010")
    ap.add_argument("--chunks", type=int, help="chunk del pilota (default CLUSTERING_LEVEL2_PILOT.chunks)")
    args = ap.parse_args()
    if args.pilot and not args.interface:
        ap.error("--pilot needs --interface")
    cfg = cp.Cfg(args.config)
    if args.pilot:
        family, base = cp.find_interface_base(cfg, args.interface)
        if not os.path.isfile(base + ".bnd"):
            ap.error(f"{base}.bnd not found: is {args.interface} a level-1 interface?")
    accounts = cp.make_remotes(cfg)
    if not args.pilot:
        preflight_accounts(accounts, cp.default_account_name(cfg))
    run_level2_campaign(cfg, accounts, pilot_interface=args.interface if args.pilot else None,
                        pilot_chunks=args.chunks, poll_interval=float(cfg["local_pool_poll_interval"]))


if __name__ == "__main__":
    main()
