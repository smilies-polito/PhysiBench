"""
clustering_campaign.py
----------------------
Campagna del clustering di livello 1 (change level1-campaign-hoad-capped, spec
hpc-execution/level1-campaign). Gira sul client (daredevil), in uno screen:

  cd src/tasks && python workflow/scripts/clustering_campaign.py --config config/config.yaml
  python workflow/scripts/clustering_campaign.py --config config/config.yaml --pilot   # pilota

- Nessun M fisso: per ogni famiglia di CLUSTERING_FAMILIES le interfacce candidate si
  simulano in ordine di estrazione (la stessa estrazione seminata e prefix-stable del
  livello 1), a chunk di clustering_candidates_per_chunk.
- Al massimo CLUSTERING_CAMPAIGN_MAX_CHUNKS chunk non finiti alla volta, sommati su
  tutte le famiglie, servite a turno.
- Dopo ogni chunk recuperato: selezione k-center della famiglia su tutti i suoi candidati
  completi, una riga in <famiglia>/report.jsonl, kept.json aggiornato, STATUS.md riscritto.
- Nessuno stop automatico: lo stop lo decide l'utente creando il file STOP nella cartella
  della campagna. Si smette di sottomettere, si aspettano i chunk in corso, si esce. Un
  nuovo avvio riprende da cio' che c'e' su disco (stessa estrazione, stessi seed).
- I conteggi non si cancellano mai: clustering_hpc._merge_tar li accoda soltanto.
- --pilot: i candidati del campione (CLUSTERING_PILOT) ricevono esattamente 15
  ripetizioni, senza regola e senza filtro, in output/clustering/level1_pilot/. Uso interno.

Le famiglie con |V| <= k (macrophage, tnf_cell_fate) si simulano tutte, come prima,
senza k-center: si tengono tutte le interfacce complete (non quelle tolte dal filtro
zeri o scartate per fallimento). Le loro firme servono al report fra i rami e al livello 2.
"""

import argparse
import contextlib
import datetime
import fcntl
import glob
import json
import os
import sys
import time

import clustering_hpc as ch
import clustering_pipeline as cp
import clustering_selection as cs

FINISHED = ("done", "discarded", "removed")


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def _read_json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        return json.load(f)


@contextlib.contextmanager
def slots_lock(out_dir):
    """Lock esclusivo (flock) sull'apertura dei chunk, condiviso dalle campagne dei due livelli
    (change level2-campaign): contare i chunk aperti e registrarne uno nuovo e' una sezione critica."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ".slots.lock"), "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def open_chunks_on_disk(out_dir, account=None, default_account=None):
    """Chunk non completi su disco in tutte le campagne e i piloti (level1, level1_pilot, level2,
    level2_pilot): out_dir/*/*/sim/chunks/chunks.json. chunks.json si scrive con tmp + rename.
    Una campagna ferma (file STOP nella sua cartella, es. level1/STOP) non risottomette i suoi
    chunk incompleti: quelli senza job in volo non contano (change budget-batch-maxmin-selection:
    i chunk del livello 1 lasciati a meta' il 2026-11-12 occupavano 6 posti su 15).
    Con account (change two-hpc-accounts-level2) conta solo i chunk di quell'account: un chunk senza
    campo "account" (livello 1, piloti, livello 2 prima del change) e' dell'account di default."""
    n = 0
    for path in glob.glob(os.path.join(out_dir, "*", "*", "sim", "chunks", "chunks.json")):
        campaign_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path))))
        stopped = os.path.exists(os.path.join(campaign_root, "STOP"))
        n += sum(1 for c in (_read_json(path, {}) or {}).values()
                 if not c.get("complete") and not (stopped and c.get("job") is None)
                 and (account is None or c.get("account", default_account) == account))
    return n


def read_name_list(path):
    """Nomi (famiglie o interfacce) da un file di testo, uno per riga, '#' commento; ordine conservato."""
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            name = line.split("#", 1)[0].strip()
            if name and name not in out:
                out.append(name)
    return out


def _count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


class Family:
    """Stato di una famiglia nella campagna: chunk aperti, estrazione, report."""

    def __init__(self, cfg, family, root, pilot, sample):
        self.cfg, self.family, self.pilot, self.sample = cfg, family, pilot, sample
        self.dir = os.path.join(root, family)
        self.sim = os.path.join(self.dir, "sim")
        os.makedirs(os.path.join(self.sim, "chunks"), exist_ok=True)
        self.set_name = ("P1_" if pilot else "L1_") + family
        self.provider = cp.interface_provider(cfg, family, base_dir=self.dir)
        first = self.provider(1)
        rec = self.provider.record(1)
        self.n_valid, self.take_all = rec["n_valid"], rec["take_all"]
        self.chunks_path = os.path.join(self.sim, "chunks", "chunks.json")
        self.chunks = _read_json(self.chunks_path, {})
        self.exhausted = False
        self.records_path = os.path.join(self.dir, "report.jsonl")
        del first

    def save(self):
        _write_json(self.chunks_path, self.chunks)

    def assigned(self):
        return sum(len(c["ids"]) for c in self.chunks.values())

    def open_chunk(self, size, set_cfg):
        """Nuovo chunk con i prossimi candidati non assegnati; None se non ce ne sono."""
        if self.exhausted:
            return None
        start = self.assigned()
        want = start + size
        if self.sample is not None:
            want = min(want, self.sample)
        if self.take_all:
            want = min(want, self.n_valid)
        if want <= start:
            self.exhausted = True
            return None
        cands = self.provider(want)
        part = cands[start:want]
        if len(cands) < want:
            self.exhausted = True                  # spazio delle interfacce esaurito
        if not part:
            return None
        name = ch._chunk_name(self.set_name, len(self.chunks))
        local = os.path.join(self.sim, "chunks", name, "payload")
        ch._prepare_chunk(local, name, part, set_cfg)
        self.chunks[name] = {"ids": [c["id"] for c in part], "shipped": False, "job": None, "complete": False,
                             "submissions": 0, "no_progress": 0, "sims_seen": 0, "opened_at": _now()}
        self.save()
        return name

    def statuses(self):
        """{id: stato} in ordine di estrazione, per i candidati assegnati."""
        out = {}
        for c in self.provider(self.assigned()) if self.assigned() else []:
            st = _read_json(os.path.join(self.sim, "state", c["id"] + ".json"))
            out[c["id"]] = st
        return out

    def record(self, chunk_name):
        """Selezione su tutti i completi e una riga di report (append-only)."""
        states = self.statuses()
        by = {"done": [], "removed": [], "discarded": [], "active": [], None: []}
        for cid, st in states.items():
            by[st["status"] if st else None].append(cid)
        done = by["done"]
        reps = [states[c]["replicates"] for c in done]
        rec = {"time": _now(), "chunk": chunk_name, "family": self.family, "pilot": self.pilot,
               "drawn": len(states), "complete": len(done), "removed": len(by["removed"]),
               "discarded": len(by["discarded"]), "active": len(by["active"]) + len(by[None]),
               "cap_reached": sum(1 for c in done if states[c].get("cap_reached")),
               "replicate_distribution": {str(r): reps.count(r) for r in sorted(set(reps))},
               "rule": cp.rule_params(self.cfg)}
        prev = None
        if os.path.isfile(self.records_path):
            with open(self.records_path) as f:
                lines = [ln for ln in f if ln.strip()]
            prev = json.loads(lines[-1]) if lines else None
        if not self.pilot and self.take_all:
            rec.update({"take_all": True, "medoids": sorted(done)})
            _write_json(os.path.join(self.dir, "kept.json"),
                        {"family": self.family, "kept": sorted(done), "models_dir": os.path.join(self.dir, "models"),
                         "sim_dir": self.sim, "take_all": True, "n_valid": self.n_valid})
        elif not self.pilot and len(done) >= 2:
            selection, report = cs.select(self.sim, done, self.cfg.k1)
            meds = selection["medoids"]
            sizes = {selection["medoid_of_cluster"][c]: len(m) for c, m in selection["clusters"].items()}
            sil = {selection["medoid_of_cluster"][c]: v for c, v in report["silhouette_per_cluster"].items()}
            old = set(prev.get("medoids", [])) if prev else set()
            rec.update({"k": selection["k"], "silhouette_mean": report["silhouette_mean"],
                        "clusters": [{"medoid": m, "size": sizes[m], "silhouette": sil[m]} for m in meds],
                        "covering_radius": report["covering_radius"], "medoids": meds,
                        "medoids_added": sorted(set(meds) - old), "medoids_gone": sorted(old - set(meds))})
            _write_json(os.path.join(self.dir, "kept.json"),
                        {"family": self.family, "kept": sorted(meds), "models_dir": os.path.join(self.dir, "models"),
                         "sim_dir": self.sim})
        with open(self.records_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _write_json(os.path.join(self.dir, "report.json"), rec)
        return rec

    def history(self, n=6):
        if not os.path.isfile(self.records_path):
            return []
        with open(self.records_path) as f:
            lines = [json.loads(ln) for ln in f if ln.strip()]
        return lines[-n:]

    def sims_done(self):
        return sum(_count_lines(os.path.join(self.sim, "counts", cid + ".jsonl"))
                   for c in self.chunks.values() for cid in c["ids"])


def write_status(root, fams, meta, cores_per_chunk, pilot):
    """STATUS.md in italiano (spec "A readable status is written after every chunk")."""
    now = time.time()
    running = sum(1 for f in fams for c in f.chunks.values() if c["job"] is not None)
    sims = sum(f.sims_done() for f in fams)
    last = meta.get("last_status", {"t": meta["started_epoch"], "sims": 0})
    rate = (sims - last["sims"]) / max(1.0, now - last["t"]) * 3600
    meta["last_status"] = {"t": now, "sims": sims}
    L = [f"# Campagna di livello 1{' (PILOTA)' if pilot else ''}", "",
         f"Aggiornato: {_now()}  ",
         f"Partita: {meta['started']}  ",
         f"Chunk in esecuzione: {running} ({running * cores_per_chunk} core)  ",
         f"Simulazioni fatte: {sims}; nell'ultimo intervallo circa {rate:.0f} all'ora  ",
         f"Stop richiesto: {'si' if os.path.exists(os.path.join(root, 'STOP')) else 'no'}", ""]
    for f in fams:
        L.append(f"## {f.family}")
        h = f.history()
        if f.take_all:
            L.append(f"Presa tutta, senza clustering: |V| = {f.n_valid} <= k.")
        if not h:
            L += ["Nessun chunk ancora recuperato.", ""]
            continue
        r = h[-1]
        L += [f"- candidati estratti {r['drawn']}: completi {r['complete']}, tolti dal filtro zeri {r['removed']}, "
              f"scartati per fallimento {r['discarded']}, in corso {r['active']}; arrivati al tetto di 15 "
              f"{r['cap_reached']}",
              "- ripetizioni dei completi: " + ", ".join(f"{k}: {v}" for k, v in r["replicate_distribution"].items())]
        if "clusters" in r:
            trend = ", ".join(f"{x['covering_radius']:.3f}" for x in h if "covering_radius" in x)
            L += [f"- k = {r['k']}, silhouette media {r['silhouette_mean']:.3f}",
                  f"- raggio di copertura {r['covering_radius']:.3f} (ultimi giri: {trend})",
                  f"- cambiamenti dall'ultimo giro: medoidi nuovi {r['medoids_added'] or 'nessuno'}, "
                  f"spariti {r['medoids_gone'] or 'nessuno'}", "",
                  "| medoide | dimensione | silhouette |", "|---|---|---|"]
            L += [f"| {c['medoid']} | {c['size']} | {c['silhouette']:.3f} |" for c in r["clusters"]]
        L.append("")
    tmp = os.path.join(root, "STATUS.md.tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, os.path.join(root, "STATUS.md"))


def run_campaign(cfg, families, remote, pilot=False, poll_interval=30, max_no_progress=2, log=print,
                 max_chunks=None, chunk_size=None, stop_after_chunks=None, sleep=time.sleep):
    """Esegue la campagna finche' non c'e' il file STOP.

    stop_after_chunks (per i test): al massimo questi chunk per famiglia; quelli aperti si
    finiscono (anche risottomettendoli), poi la campagna esce."""
    root = os.path.join(cfg.out, "level1_pilot" if pilot else "level1")
    os.makedirs(root, exist_ok=True)
    stop_path = os.path.join(root, "STOP")
    set_cfg = cp.set_cfg(cfg, pilot)
    max_chunks = int(max_chunks or cfg["CLUSTERING_CAMPAIGN_MAX_CHUNKS"])
    chunk_size = int(chunk_size or cfg["clustering_candidates_per_chunk"])
    cores = int(cfg.c.get("CLUSTERING_CHUNK_CORES", 32))
    sample = int(cfg["CLUSTERING_PILOT"]["candidates_per_family"]) if pilot else None
    meta_path = os.path.join(root, "campaign.json")
    meta = _read_json(meta_path) or {"started": _now(), "started_epoch": time.time()}
    meta.setdefault("starts", []).append({"time": _now(), "families": families, "rule": set_cfg["rule"],
                                          "zero_fraction": set_cfg["zero_fraction"], "chunk_size": chunk_size,
                                          "max_chunks": max_chunks})
    _write_json(meta_path, meta)
    fams = [Family(cfg, f, root, pilot, sample) for f in families]
    for f in fams:
        if f.take_all:
            log(f"[campaign] {f.family}: |V| = {f.n_valid} <= k: all simulated, none clustered")
    turn = 0
    write_status(root, fams, meta, cores, pilot)
    _write_json(meta_path, meta)
    while True:
        stop = os.path.exists(stop_path)
        open_ = [(f, n) for f in fams for n, c in f.chunks.items() if not c["complete"]]
        if not stop:
            tries = 0
            while len(open_) < max_chunks and tries < len(fams):
                f = fams[turn % len(fams)]
                turn += 1
                if stop_after_chunks is not None and len(f.chunks) >= stop_after_chunks and not f.take_all:
                    tries += 1
                    continue
                name = f.open_chunk(chunk_size, set_cfg)
                if name is None:
                    tries += 1
                    continue
                tries = 0
                open_.append((f, name))
                log(f"[campaign] opened {name} ({len(f.chunks[name]['ids'])} candidates)")
            for f, name in open_:
                c = f.chunks[name]
                if c["job"] is None:
                    if not c["shipped"]:
                        remote.ship(os.path.join(f.sim, "chunks", name, "payload"), name)
                        c["shipped"] = True
                    c["job"] = remote.submit(name)
                    c["submissions"] += 1
                    c["submitted_at"] = time.time()
                    f.save()
                    log(f"[campaign] submitted {name} (submission {c['submissions']}, job {c['job']})")
        if not any(c["job"] is not None for f in fams for c in f.chunks.values()):
            if stop or not open_:
                write_status(root, fams, meta, cores, pilot)
                _write_json(meta_path, meta)
                log("[campaign] stopped" if stop else "[campaign] nothing left to simulate")
                return fams
        sleep(poll_interval)
        fetched_any = False
        for f in fams:
            for name, c in f.chunks.items():
                if c["job"] is None or remote.alive(c["job"]) is not False:
                    continue
                tar = os.path.join(f.sim, "chunks", name, "clustering.tar")
                fetched = remote.fetch(name, tar)
                summary = ch._merge_tar(tar, f.sim) if fetched else None
                c["job"] = None
                sims, statuses = ch._chunk_progress(f.sim, c["ids"])
                progressed = sims > c.get("sims_seen", 0)
                c["sims_seen"] = sims
                c["no_progress"] = 0 if progressed else c["no_progress"] + 1
                c["complete"] = all(s in FINISHED for s in statuses.values())
                if summary is not None:
                    c.setdefault("timing", []).append({k: summary.get(k) for k in (
                        "simulations_this_run", "simulation_seconds_this_run", "wall_seconds_this_run",
                        "workers", "complete")})
                f.save()
                log(f"[campaign] {name}: {'fetched' if fetched else 'NOTHING FETCHED'}, simulations {sims}, "
                    f"complete={c['complete']}")
                if not c["complete"] and c["no_progress"] >= max_no_progress:
                    raise RuntimeError(f"[campaign] chunk {name}: {c['no_progress']} submissions without progress "
                                       f"-- check the HPC (container, tools, paths) before resuming")
                rec = f.record(name)
                fetched_any = True
                if "covering_radius" in rec:
                    log(f"[campaign] {f.family}: {rec['complete']} complete, silhouette {rec['silhouette_mean']:.3f}, "
                        f"covering radius {rec['covering_radius']:.3f}, medoids changed "
                        f"+{len(rec['medoids_added'])}/-{len(rec['medoids_gone'])}")
        if fetched_any:
            write_status(root, fams, meta, cores, pilot)
            _write_json(meta_path, meta)


def main():
    ap = argparse.ArgumentParser(description="Campagna del clustering di livello 1 (stop: file STOP)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilot", action="store_true", help="pilota interno: 15 ripetizioni fisse per il campione")
    args = ap.parse_args()
    cfg = cp.Cfg(args.config)
    families = list(cfg["CLUSTERING_PILOT"]["families"] if args.pilot else cfg["CLUSTERING_FAMILIES"])
    run_campaign(cfg, families, cp.make_remote(cfg), pilot=args.pilot,
                 poll_interval=float(cfg["local_pool_poll_interval"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
