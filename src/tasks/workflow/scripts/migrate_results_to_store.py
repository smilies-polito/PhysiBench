#!/usr/bin/env python3
"""
migrate_results_to_store.py
---------------------------
Porta una volta sola nello store dell'offline le simulazioni gia' scompattate in
results/ (change offline-compact-chunk-storage, design D8). Gira in background,
anche a client acceso.

  - Ogni job di results/ va nello store del tentativo che l'ha sottomesso, letto da
    chunk_logs/<tentativo>/submitted.json. Se e' in piu' tentativi vince l'ultimo
    sottomesso. Un job di nessun tentativo noto va in store/legacy.
  - Gli store si chiamano <tentativo>.migrated: puo' girare a client acceso (decisione
    dell'utente del 2026-12-04), e il client non salva mai un job che e' in results/,
    quindi i due non scrivono mai lo stesso file ne' la stessa simulazione.
  - Salta i job gia' in un indice: si puo' fermare e rilanciare.
  - Ogni tentativo si scrive prima in store/.migrating/, poi si rilegge e si
    confronta con l'originale: cell_data uguale dopo l'arrotondamento
    (cell_positions), gli altri file uguali byte per byte. Solo se tutto coincide
    store e indice passano in store/, lo store per primo. Alla prima differenza si
    ferma e la riporta; quel tentativo non viene pubblicato.
  - Legge results/ e non ci scrive mai.

Uso:
  python migrate_results_to_store.py --sampling-dir output/sampling [--workers 4]
"""

import argparse
import glob
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from cell_positions import round_cell_data
import offline_store as ostore

LEGACY = "legacy"
SUFFIX = ".migrated"
STAGING = ".migrating"


def attempt_of_jobs(chunk_logs):
    """{job: tentativo} da chunk_logs/*/submitted.json; vince l'ultimo sottomesso."""
    recs = []
    for path in glob.glob(os.path.join(chunk_logs, "*", "submitted.json")):
        with open(path) as f:
            r = json.load(f)
        recs.append((float(r.get("submitted_at") or 0), r["attempt"], r.get("job_names") or []))
    out = {}
    for _, attempt, jobs in sorted(recs):
        for j in jobs:
            out[j] = attempt
    return out


def verify(store_path, originals):
    """Rilegge lo store e confronta ogni riga con l'impronta dell'originale.
    Ritorna None o la prima differenza."""
    seen = set()
    with gzip.open(store_path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            job = rec["job"]
            if job not in originals:
                return f"{job}: nello store ma non fra i job letti"
            if ostore.record_digest(ostore.decode_cell_data(rec), rec["files"]) != originals[job]:
                return f"{job}: la ricostruzione differisce dall'originale"
            seen.add(job)
    if seen != set(originals):
        return f"{len(set(originals) - seen)} job letti ma non nello store (es. {sorted(set(originals) - seen)[0]})"
    return None


def migrate_attempt(results_dir, store_dir, name, jobs):
    """Store e indice del tentativo `name` con i job dati. Ritorna (nome, n, secondi, errore)."""
    t0 = time.time()
    staging = os.path.join(store_dir, STAGING)
    originals = {}

    def remember(job, cell_data, files):
        originals[job] = ostore.record_digest(round_cell_data(cell_data), files)

    name = name + SUFFIX
    published = ostore.store_from_dir(results_dir, staging, name, jobs=jobs, on_record=remember)
    if not published:
        return name, 0, time.time() - t0, None
    err = verify(os.path.join(staging, name + ostore.STORE_SUFFIX), originals)
    if err is not None:
        return name, len(published), time.time() - t0, err
    final = ostore.free_name(store_dir, name)
    os.replace(os.path.join(staging, name + ostore.STORE_SUFFIX), os.path.join(store_dir, final + ostore.STORE_SUFFIX))
    os.replace(os.path.join(staging, name + ostore.INDEX_SUFFIX), os.path.join(store_dir, final + ostore.INDEX_SUFFIX))
    return final, len(published), time.time() - t0, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling-dir", required=True, help="output/sampling (results/, chunk_logs/, store/)")
    ap.add_argument("--workers", type=int, default=4, help="tentativi convertiti in parallelo")
    args = ap.parse_args()

    results_dir = os.path.join(args.sampling_dir, "results")
    store_dir = os.path.join(args.sampling_dir, "store")
    t0 = time.time()
    print(f"[migrate] lettura di {results_dir}", flush=True)
    in_results = sorted(e.name for e in os.scandir(results_dir) if e.is_dir())
    print(f"[migrate] {len(in_results):,} cartelle in results/ ({time.time() - t0:.0f} s)", flush=True)

    store = ostore.OfflineStore(store_dir)
    owner = attempt_of_jobs(os.path.join(args.sampling_dir, "chunk_logs"))
    groups = {}
    skipped = 0
    for job in in_results:
        if store.has(job):
            skipped += 1
            continue
        groups.setdefault(owner.get(job, LEGACY), []).append(job)
    print(f"[migrate] {skipped:,} gia' nello store; da convertire {sum(map(len, groups.values())):,} "
          f"in {len(groups)} tentativi", flush=True)

    os.makedirs(os.path.join(store_dir, STAGING), exist_ok=True)
    total, failed = 0, None
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(migrate_attempt, results_dir, store_dir, name, jobs): name
                for name, jobs in sorted(groups.items())}
        for fut in as_completed(futs):
            name, n, secs, err = fut.result()
            if err is not None:
                failed = failed or f"{futs[fut]}: {err}"
                print(f"[migrate] DIFFERENZA in {futs[fut]}: {err}. Non pubblicato.", flush=True)
                for f in futs:
                    f.cancel()
                continue
            total += n
            print(f"[migrate] {name}: {n:,} job verificati e salvati in {secs:.0f} s "
                  f"(totale {total:,}, {time.time() - t0:.0f} s)", flush=True)

    try:
        os.rmdir(os.path.join(store_dir, STAGING))
    except OSError:
        pass
    # Ricontrollo finale: nessun job in due indici (OfflineStore solleva StoreError).
    final = ostore.OfflineStore(store_dir)
    missing = [j for j in in_results if not final.has(j)]
    print(f"[migrate] store: {len(final.where):,} job in {len(final.names())} indici; "
          f"di results/ non nello store: {len(missing):,}"
          + (f" (es. {missing[:3]}: senza finished.ok o cell_data, come per il client)" if missing else ""),
          flush=True)
    if failed:
        print(f"[migrate] FERMATA: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
