"""
clustering_level2_campaign.py
-----------------------------
Campagna del clustering di livello 2, i mutanti delle interfacce tenute (change level2-campaign,
spec hpc-execution/level2-campaign). Gira sul client (daredevil), in uno screen, accanto alla
campagna di livello 1:

  cd src/tasks && python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml
  python workflow/scripts/clustering_level2_campaign.py --config config/config.yaml --pilot --interface EGFTNF__I010

- Passaggio dal livello 1: l'utente scrive il nome di una famiglia in output/clustering/to_level2.
  La campagna di livello 1 smette di aprire chunk per quella famiglia, aspetta i suoi chunk in volo
  e fissa i medoidi in level1/<famiglia>/kept_frozen.json. Solo allora le interfacce di quella
  famiglia (i medoidi fissati, o tutte quelle tenute per una famiglia presa per intero) entrano qui.
- Per ogni interfaccia i mutanti si simulano in ordine di estrazione, a chunk di
  clustering_level2_candidates_per_chunk, con la regola, i protocolli, gli interruttori e i seed
  del livello 1. Un chunk in volo per interfaccia. Nessun M: dopo ogni chunk recuperato si rifa'
  il k-center dell'interfaccia a k2 = round(2122 / I) su tutti i suoi mutanti completi.
- Limite TOTALE di chunk in volo (CLUSTERING_TOTAL_MAX_CHUNKS), livello 1 + livello 2 + piloti,
  contato dal disco sotto un lock condiviso con la campagna di livello 1.
- Posti a turno fra le famiglie passate, poi fra le interfacce di ciascuna.
- Stop: level2/STOP ferma tutto; level2/stop_list (famiglie o interfacce, una per riga) ferma
  quelle. I chunk in volo finiscono sempre. Un nuovo avvio riprende da cio' che c'e' su disco.
- Guardia sull'estrazione: al massimo CLUSTERING_L2_DRAW_ATTEMPTS_FACTOR x mutanti richiesti di
  tentativi per chunk; oltre, l'interfaccia e' "estrazione esaurita" (exhausted.json) e non riceve
  altri chunk; la campagna continua.
- --pilot --interface I: CLUSTERING_LEVEL2_PILOT.chunks chunk di quell'interfaccia (non serve il
  passaggio), regola vera, in output/clustering/level2_pilot/; poi esce. Stessi mutanti e seed
  che la campagna estrarrebbe.
- I conteggi non si cancellano mai: clustering_hpc._merge_tar li accoda soltanto.
"""

import argparse
import json
import os
import re
import time

import clustering_hpc as ch
import clustering_pipeline as cp
import clustering_selection as cs
from clustering_campaign import (FINISHED, _count_lines, _now, _read_json, _write_json, open_chunks_on_disk,
                                 read_name_list, slots_lock)

HANDOVER_FILE = "to_level2"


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

    def save(self):
        _write_json(self.chunks_path, self.chunks)

    def assigned(self):
        return sum(len(c["ids"]) for c in self.chunks.values())

    def open_count(self):
        return sum(1 for c in self.chunks.values() if not c["complete"])

    def draw(self):
        return _read_json(os.path.join(self.dir, "draw.json"), {}) or {}

    def open_chunk(self, size, set_cfg, attempts_factor, log=print):
        """Nuovo chunk con i prossimi mutanti non assegnati; None (e interfaccia esaurita) se la guardia scatta."""
        start = self.assigned()
        rec = cp.mutant_draw(self.cfg, self.interface, self.dir, start + size, max_attempts=attempts_factor * size)
        if len(rec["candidates"]) < start + size:
            self.exhausted = True
            _write_json(self.exhausted_path, {"time": _now(), "interface": self.interface,
                                              "accepted": len(rec["candidates"]), "requested": start + size,
                                              "attempts": rec["attempts"], "rejected": rec["rejected"],
                                              "max_attempts_per_chunk": attempts_factor * size})
            log(f"[level2] {self.interface}: estrazione esaurita ({len(rec['candidates'])}/{start + size} "
                f"dopo {rec['attempts']} tentativi, scarti {rec['rejected']})")
            return None
        part = cp.mutant_items(rec, self.dir, self.family)[start:start + size]
        name = ch._chunk_name(self.set_name, len(self.chunks))
        local = os.path.join(self.sim, "chunks", name, "payload")
        ch._prepare_chunk(local, name, part, set_cfg)
        self.chunks[name] = {"ids": [c["id"] for c in part], "shipped": False, "job": None, "complete": False,
                             "submissions": 0, "no_progress": 0, "sims_seen": 0, "opened_at": _now()}
        self.save()
        return name

    def statuses(self):
        out = {}
        for c in self.chunks.values():
            for cid in c["ids"]:
                out[cid] = _read_json(os.path.join(self.sim, "state", cid + ".json"))
        return out

    def record(self, chunk_name, k2, I):
        """Selezione a k2 su tutti i mutanti completi e una riga di report (append-only)."""
        states = self.statuses()
        by = {"done": [], "removed": [], "discarded": [], "active": [], None: []}
        for cid, st in states.items():
            by[st["status"] if st else None].append(cid)
        done = sorted(by["done"], key=lambda c: int(c.rsplit("__M", 1)[1]))
        reps = [states[c]["replicates"] for c in done]
        draw = self.draw()
        rec = {"time": _now(), "chunk": chunk_name, "interface": self.interface, "family": self.family,
               "pilot": self.pilot, "drawn": len(states), "complete": len(done), "removed": len(by["removed"]),
               "discarded": len(by["discarded"]), "active": len(by["active"]) + len(by[None]),
               "cap_reached": sum(1 for c in done if states[c].get("cap_reached")),
               "replicate_distribution": {str(r): reps.count(r) for r in sorted(set(reps))},
               "rule": cp.rule_params(self.cfg), "k_target": k2, "I": I,
               "draw_attempts": draw.get("attempts"), "draw_rejected": draw.get("rejected")}
        prev = None
        if os.path.isfile(self.records_path):
            with open(self.records_path) as f:
                lines = [ln for ln in f if ln.strip()]
            prev = json.loads(lines[-1]) if lines else None
        if len(done) >= 2:
            selection, report = cs.select(self.sim, done, k2)
            meds = selection["medoids"]
            sizes = {selection["medoid_of_cluster"][c]: len(m) for c, m in selection["clusters"].items()}
            sil = {selection["medoid_of_cluster"][c]: v for c, v in report["silhouette_per_cluster"].items()}
            old = set(prev.get("medoids", [])) if prev else set()
            rec.update({"k": selection["k"], "silhouette_mean": report["silhouette_mean"],
                        "clusters": [{"medoid": m, "size": sizes[m], "silhouette": sil[m]} for m in meds],
                        "covering_radius": report["covering_radius"], "medoids": meds,
                        "medoids_added": sorted(set(meds) - old), "medoids_gone": sorted(old - set(meds))})
            _write_json(os.path.join(self.dir, "kept.json"),
                        {"interface": self.interface, "family": self.family, "kept": sorted(meds), "k": k2, "I": I,
                         "sim_dir": self.sim, "models_dir": os.path.join(self.dir, "models")})
        with open(self.records_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _write_json(os.path.join(self.dir, "report.json"), rec)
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


def frozen_interfaces(cfg, family):
    """Interfacce fissate dal livello 1 per la famiglia (kept_frozen.json), in ordine di estrazione; None se non ancora."""
    data = _read_json(os.path.join(cp.l1_dir(cfg, family), "kept_frozen.json"))
    if data is None:
        return None
    return sorted(data["kept"], key=_draw_index)


def write_status(root, out, fams, sets, meta, cores_per_chunk, total_max, pilot, waiting):
    """STATUS.md in italiano: testa, poi per famiglia un riassunto e una riga per interfaccia."""
    now = time.time()
    mine = sum(s.open_count() for s in sets.values())
    total = open_chunks_on_disk(out)
    sims = sum(s.sims_done() for s in sets.values())
    hours = max(1e-9, (now - meta["started_epoch"]) / 3600)
    stops = read_name_list(os.path.join(root, "stop_list"))
    L = [f"# Campagna di livello 2{' (PILOTA)' if pilot else ''}", "",
         f"Aggiornato: {_now()}  ",
         f"Partita: {meta['started']}  ",
         f"Chunk del livello 2 in volo: {mine} ({mine * cores_per_chunk} core)  ",
         f"Chunk in volo in totale (livello 1 + livello 2 + piloti): {total} su {total_max}  ",
         f"Simulazioni fatte: {sims}; in media circa {sims / hours:.0f} all'ora dall'inizio  ",
         f"Stop globale: {'si' if os.path.exists(os.path.join(root, 'STOP')) else 'no'}  ",
         f"Stop selettivo: {', '.join(stops) if stops else 'nessuno'}  "]
    for h in meta.get("handovers", []):
        L.append(f"Passata al livello 2: {h['family']} alle {h['time']} ({h['interfaces']} interfacce)  ")
    for fam in waiting:
        L.append(f"In attesa del blocco del livello 1: {fam}  ")
    L.append("")
    for fam in fams:
        fs = [s for s in sets.values() if s.family == fam]
        last = {s.interface: (s.history() or [None])[-1] for s in fs}
        tot = {k: sum((r or {}).get(k, 0) for r in last.values())
               for k in ("drawn", "complete", "removed", "discarded", "cap_reached")}
        n_ex = sum(1 for s in fs if s.exhausted)
        n_st = sum(1 for s in fs if s.interface in stops or fam in stops)
        L += [f"## {fam}",
              f"- {len(fs)} interfacce: mutanti estratti {tot['drawn']}, completi {tot['complete']}, tolti dal filtro "
              f"zeri {tot['removed']}, scartati per fallimento {tot['discarded']}, arrivati a 15 repliche "
              f"{tot['cap_reached']}; interfacce esaurite {n_ex}, fermate {n_st}", "",
              "| interfaccia | estratti | completi | tolti | scartati | 15 rip. | raggio (ultimi giri) | silhouette "
              "| medoidi cambiati | stato |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in sorted(fs, key=lambda x: _draw_index(x.interface)):
            h = s.history()
            r = h[-1] if h else None
            state = ("esaurita" if s.exhausted else "fermata" if (s.interface in stops or fam in stops)
                     else "in volo" if s.open_count() else "in attesa")
            if r is None:
                L.append(f"| {s.interface} | 0 | 0 | 0 | 0 | 0 | – | – | – | {state} |")
                continue
            radius = ", ".join(f"{x['covering_radius']:.3f}" for x in h if "covering_radius" in x) or "–"
            sil = f"{r['silhouette_mean']:.3f}" if "silhouette_mean" in r else "–"
            ch_ = f"+{len(r['medoids_added'])}/-{len(r['medoids_gone'])}" if "medoids_added" in r else "–"
            L.append(f"| {s.interface} | {r['drawn']} | {r['complete']} | {r['removed']} | {r['discarded']} | "
                     f"{r['cap_reached']} | {radius} | {sil} | {ch_} | {state} |")
        L.append("")
    tmp = os.path.join(root, "STATUS.md.tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, os.path.join(root, "STATUS.md"))


def run_level2_campaign(cfg, remote, pilot_interface=None, pilot_chunks=None, poll_interval=30,
                        max_no_progress=2, log=print, sleep=time.sleep, max_polls=None):
    """Campagna di livello 2; con pilot_interface fa solo il pilota su quell'interfaccia ed esce.
    max_polls (per i test): esce dopo tanti giri, come un'interruzione del processo."""
    pilot = pilot_interface is not None
    out = cfg.out
    root = os.path.join(out, "level2_pilot" if pilot else "level2")
    os.makedirs(root, exist_ok=True)
    set_cfg = cp.set_cfg(cfg)
    I, k2, _ = cp.level2_quota(cfg)
    size = int(cfg["clustering_level2_candidates_per_chunk"])
    total_max = int(cfg["CLUSTERING_TOTAL_MAX_CHUNKS"])
    factor = int(cfg["CLUSTERING_L2_DRAW_ATTEMPTS_FACTOR"])
    cores = int(cfg.c.get("CLUSTERING_CHUNK_CORES", 32))
    if pilot:
        pilot_chunks = int(pilot_chunks or cfg["CLUSTERING_LEVEL2_PILOT"]["chunks"])
    meta_path = os.path.join(root, "campaign.json")
    meta = _read_json(meta_path) or {"started": _now(), "started_epoch": time.time(), "handovers": []}
    meta.setdefault("starts", []).append({"time": _now(), "pilot_interface": pilot_interface, "k2": k2, "I": I,
                                          "chunk_size": size, "total_max": total_max,
                                          "draw_attempts_factor": factor, "rule": set_cfg["rule"],
                                          "zero_fraction": set_cfg["zero_fraction"]})
    _write_json(meta_path, meta)

    sets, fams, fam_itfs = {}, [], {}

    def add_family(fam, interfaces):
        fams.append(fam)
        fam_itfs[fam] = list(interfaces)
        for itf in interfaces:
            sets[itf] = InterfaceSet(cfg, itf, root, pilot)

    if pilot:
        add_family(pilot_interface.split("__I")[0], [pilot_interface])
    known = {h["family"] for h in meta.get("handovers", [])}

    def refresh_handover():
        """Famiglie passate al livello 2 e gia' fissate dal livello 1 entrano; le altre aspettano."""
        waiting = []
        for fam in read_name_list(os.path.join(out, HANDOVER_FILE)):
            if fam in fam_itfs:
                continue
            itfs = frozen_interfaces(cfg, fam)
            if itfs is None:
                waiting.append(fam)
                continue
            add_family(fam, itfs)
            if fam not in known:
                known.add(fam)
                meta["handovers"].append({"family": fam, "time": _now(), "interfaces": len(itfs)})
                _write_json(meta_path, meta)
                log(f"[level2] {fam}: passata al livello 2 con {len(itfs)} interfacce")
        return waiting

    def eligible(s, stops):
        if s.exhausted or s.open_count() or s.interface in stops or s.family in stops:
            return False
        return not (pilot and len(s.chunks) >= pilot_chunks)

    def next_eligible(stops):
        """Turni ricavati dal disco (un riavvio li ritrova uguali): prima l'interfaccia con meno chunk,
        poi la posizione nella sua famiglia, poi l'ordine di passaggio della famiglia. Cosi' a ogni giro
        si serve la 1a interfaccia di ogni famiglia, poi la 2a di ognuna, e cosi' via."""
        best = None
        for fi, fam in enumerate(fams):
            for pos, itf in enumerate(fam_itfs[fam]):
                s = sets[itf]
                if eligible(s, stops):
                    key = (len(s.chunks), pos, fi)
                    if best is None or key < best[0]:
                        best = (key, s)
        return best[1] if best else None

    waiting = [] if pilot else refresh_handover()
    write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
    polls = 0
    while True:
        stop = (not pilot) and os.path.exists(os.path.join(root, "STOP"))
        stops = set(read_name_list(os.path.join(root, "stop_list")))
        if not pilot:
            before = len(fams)
            waiting = refresh_handover()
            if len(fams) != before:
                write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
        if not stop:
            with slots_lock(out):
                total = open_chunks_on_disk(out)
                while total < total_max:
                    s = next_eligible(stops)
                    if s is None:
                        break
                    name = s.open_chunk(size, set_cfg, factor, log=log)
                    if name is None:
                        write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
                        continue
                    total += 1
                    log(f"[level2] opened {name} ({len(s.chunks[name]['ids'])} mutants)")
        for s in sets.values():
            for name, c in s.chunks.items():
                if c["job"] is None and not c["complete"]:
                    if not c["shipped"]:
                        remote.ship(os.path.join(s.sim, "chunks", name, "payload"), name)
                        c["shipped"] = True
                    c["job"] = remote.submit(name)
                    c["submissions"] += 1
                    c["submitted_at"] = time.time()
                    s.save()
                    log(f"[level2] submitted {name} (submission {c['submissions']}, job {c['job']})")
        in_flight = any(c["job"] is not None for s in sets.values() for c in s.chunks.values())
        if not in_flight:
            if stop:
                write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
                log("[level2] stopped")
                return sets
            if pilot and all(len(s.chunks) >= pilot_chunks or s.exhausted for s in sets.values()):
                write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
                log("[level2] pilot finished")
                return sets
        polls += 1
        if max_polls is not None and polls > max_polls:
            return sets
        sleep(poll_interval)
        fetched_any = False
        for s in sets.values():
            for name, c in s.chunks.items():
                if c["job"] is None or remote.alive(c["job"]) is not False:
                    continue
                tar = os.path.join(s.sim, "chunks", name, "clustering.tar")
                fetched = remote.fetch(name, tar)
                summary = ch._merge_tar(tar, s.sim) if fetched else None
                c["job"] = None
                sims, statuses = ch._chunk_progress(s.sim, c["ids"])
                progressed = sims > c.get("sims_seen", 0)
                c["sims_seen"] = sims
                c["no_progress"] = 0 if progressed else c["no_progress"] + 1
                c["complete"] = all(st in FINISHED for st in statuses.values())
                if summary is not None:
                    c.setdefault("timing", []).append({k: summary.get(k) for k in (
                        "simulations_this_run", "simulation_seconds_this_run", "wall_seconds_this_run",
                        "workers", "complete")})
                s.save()
                log(f"[level2] {name}: {'fetched' if fetched else 'NOTHING FETCHED'}, simulations {sims}, "
                    f"complete={c['complete']}")
                if not c["complete"] and c["no_progress"] >= max_no_progress:
                    raise RuntimeError(f"[level2] chunk {name}: {c['no_progress']} submissions without progress "
                                       f"-- check the HPC (container, tools, paths) before resuming")
                rec = s.record(name, k2, I)
                fetched_any = True
                if "covering_radius" in rec:
                    log(f"[level2] {s.interface}: {rec['complete']} complete, k {rec['k']}, silhouette "
                        f"{rec['silhouette_mean']:.3f}, covering radius {rec['covering_radius']:.3f}")
        if fetched_any:
            write_status(root, out, fams, sets, meta, cores, total_max, pilot, waiting)
            _write_json(meta_path, meta)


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
    run_level2_campaign(cfg, cp.make_remote(cfg), pilot_interface=args.interface if args.pilot else None,
                        pilot_chunks=args.chunks, poll_interval=float(cfg["local_pool_poll_interval"]))


if __name__ == "__main__":
    main()
