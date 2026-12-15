"""
offline_store.py
----------------
Archivio compatto dei risultati dell'offline (change offline-compact-chunk-storage).

Invece di una cartella e quattro file per simulazione in results/ (~50.000 file
per chunk sul disco NFS condiviso), ogni tentativo di chunk recuperato diventa
due file in store/ (design D1, D2):

  <nome>.jsonl.gz   una riga JSON per simulazione:
                    {"job": ..., "frames": [[t, [id...], [x...], [y...], "apn..."], ...],
                     "files": {"input_parameters_<job>.json": "<testo>", ...}}
                    x e y in centesimi di micrometro (cell_positions), fase in una
                    lettera (a = alive, p = apoptotic, n = necrotic), niente z (sempre
                    0 in 2D, verificato). "files" tiene il testo esatto degli altri file
                    di post_json (parametri, run_info, tempi CPU).
  <nome>.index.csv  una riga per simulazione: job, stop, n_frames, cellule vive
                    all'ultimo frame e nei 9 settori della griglia 3x3 (design D4).

Lo stesso formato serve al dataset dell'estrazione (change extraction-compact-storage,
D1): uno store per modello, con la chiave "sim_id" (<condizione>_<contesto>_<replica>)
invece del nome del job. Le righe portano entrambi; l'indice ha la colonna sim_id in
testa. Per l'offline la chiave resta "job" e niente cambia.

L'indice si scrive DOPO lo store, entrambi in .tmp e poi rinominati: un indice
esiste solo se il suo store e' completo, e una simulazione conta come fatta solo
se e' in un indice (D5). Da una riga si ricostruiscono i file per simulazione nel
formato attuale, con le posizioni a 0,01 um e z = 0 (D6).
"""

import csv
import glob
import gzip
import hashlib
import io
import json
import os
import tarfile

from cell_positions import from_hundredths, to_hundredths
from initial_positions import SECTOR_GRID, sector_counts

PHASE_CODE = {"alive": "a", "apoptotic": "p", "necrotic": "n"}
CODE_PHASE = {v: k for k, v in PHASE_CODE.items()}
N_SECTORS = SECTOR_GRID * SECTOR_GRID
INDEX_FIELDS = ["job", "stop", "n_frames", "live_last"] + [f"s{k}" for k in range(N_SECTORS)]
KEYS = ("job", "sim_id")


def index_fields(key="job"):
    return INDEX_FIELDS if key == "job" else ["sim_id"] + INDEX_FIELDS
STORE_SUFFIX = ".jsonl.gz"
INDEX_SUFFIX = ".index.csv"


class StoreError(RuntimeError):
    pass


# ==================== CODIFICA ====================

def cell_data_name(job):
    return f"cell_data_{job}.json.gz"


def encode_simulation(job, cell_data, files, sim_id=None):
    """(riga dello store, riga dell'indice) di una simulazione. sim_id: solo per il
    dataset (chiave "sim_id"), aggiunto alla riga e in testa alla riga dell'indice.
    cell_data: {tempo: {"ID", "x_position", "y_position", "z_position", "current_phase"}}
    files: {nome file: testo} degli altri file di post_json."""
    frames = []
    for t in sorted(cell_data, key=float):
        f = cell_data[t]
        ids, xs, ys, ph = f["ID"], f["x_position"], f["y_position"], f["current_phase"]
        zs = f.get("z_position", [0.0] * len(ids))
        if not (len(ids) == len(xs) == len(ys) == len(zs) == len(ph)):
            raise StoreError(f"{job}: campi di lunghezza diversa al tempo {t}")
        if any(z != 0 for z in zs):
            raise StoreError(f"{job}: z diversa da 0 al tempo {t}, non si puo' scartare")
        try:
            codes = "".join(PHASE_CODE[p] for p in ph)
        except KeyError as exc:
            raise StoreError(f"{job}: fase sconosciuta {exc.args[0]!r} al tempo {t}") from None
        frames.append([t, list(ids), [to_hundredths(v) for v in xs], [to_hundredths(v) for v in ys], codes])

    run_info = {}
    ri_text = files.get(f"run_info_{job}.json")
    if ri_text is not None:
        try:
            run_info = json.loads(ri_text)
        except ValueError:
            raise StoreError(f"{job}: run_info illeggibile") from None
    live = []
    if frames:
        _, _, xs, ys, codes = frames[-1]
        live = [(from_hundredths(x), from_hundredths(y)) for x, y, c in zip(xs, ys, codes) if c == "a"]
    sectors = sector_counts(live)
    index_row = [job, run_info.get("stop", ""), run_info.get("n_frames", len(frames)), len(live)] + sectors
    record = {"job": job, "frames": frames, "files": dict(sorted(files.items()))}
    if sim_id is not None:
        record = {"sim_id": sim_id, **record}
        index_row = [sim_id] + index_row
    return json.dumps(record, separators=(",", ":")), index_row


def decode_cell_data(record):
    """cell_data nel formato attuale da una riga dello store: posizioni a 0,01 um, z = 0."""
    out = {}
    for t, ids, xs, ys, codes in record["frames"]:
        out[t] = {
            "ID": ids,
            "x_position": [from_hundredths(x) for x in xs],
            "y_position": [from_hundredths(y) for y in ys],
            "z_position": [0.0] * len(ids),
            "current_phase": [CODE_PHASE[c] for c in codes],
        }
    return out


def cell_data_gz_bytes(cell_data):
    """cell_data compresso. mtime=0: stessi dati, stessi byte (niente ora nell'intestazione gzip)."""
    return gzip.compress(json.dumps(cell_data).encode("utf-8"), mtime=0)


def write_post_json(record, post_dir):
    """I file per simulazione di una riga dello store, con i nomi di post_json."""
    os.makedirs(post_dir, exist_ok=True)
    job = record["job"]
    with open(os.path.join(post_dir, cell_data_name(job)), "wb") as f:
        f.write(cell_data_gz_bytes(decode_cell_data(record)))
    for name, text in record["files"].items():
        with open(os.path.join(post_dir, name), "w", encoding="utf-8", newline="") as f:
            f.write(text)


DATASET_FOLDERS = ("cell_data", "input_parameters")


def dataset_store_dir(model_dir):
    """Store di un modello del dataset: <dataset>/<modello>/data/store (extraction-compact-storage, D2)."""
    return os.path.join(model_dir, "data", "store")


def dataset_file_contents(record):
    """{(cartella, nome file): bytes} dei file per simulazione del dataset di una riga
    con sim_id (change extraction-compact-storage, D8): nomi per sim_id come nel
    layout attuale, cell_data con lo stesso scrittore dello store, input_parameters il
    testo originale. run_info non si rilascia (change dataset-release-export, D2):
    stop e n_frames sono nell'indice dello store e nel manifest."""
    sim_id, job, files = record["sim_id"], record["job"], record["files"]
    return {
        ("cell_data", f"cell_data_{sim_id}.json.gz"): cell_data_gz_bytes(decode_cell_data(record)),
        ("input_parameters", f"input_parameters_{sim_id}.json"): files[f"input_parameters_{job}.json"].encode("utf-8"),
    }


def write_dataset_files(record, data_dir):
    """Scrive i file per simulazione di una riga in data_dir/<cartella>/. Salta quelli
    gia' presenti con lo stesso contenuto; cell_data per ultimo (dice "presente").
    Ritorna quanti file ha scritto."""
    written = 0
    items = sorted(dataset_file_contents(record).items(), key=lambda kv: kv[0][0] == "cell_data")
    for (folder, name), data in items:
        path = os.path.join(data_dir, folder, name)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                if f.read() == data:
                    continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        written += 1
    return written


def record_digest(cell_data_rounded, files):
    """Impronta di una simulazione: cell_data arrotondato e testo degli altri file.
    Serve alla migrazione per verificare lo store senza rileggere gli originali."""
    h = hashlib.sha256()
    h.update(json.dumps(cell_data_rounded, sort_keys=True).encode())
    for name in sorted(files):
        h.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    return h.hexdigest()


# ==================== SCRITTURA ====================

def free_name(store_dir, name):
    """Nome per un nuovo store del tentativo `name`: name stesso se non ha ancora un
    indice, altrimenti name.r1, name.r2, ... Un secondo recupero dello stesso
    tentativo (client riavviato fra indice e pulizia remota) non sovrascrive mai
    uno store pubblicato. Uno store senza indice non conta e si riscrive (D2)."""
    cand, k = name, 0
    while os.path.exists(os.path.join(store_dir, cand + INDEX_SUFFIX)):
        k += 1
        cand = f"{name}.r{k}"
    return cand


class StoreWriter:
    """Scrive <nome>.jsonl.gz e <nome>.index.csv in store_dir (D2). key: "job"
    (offline) o "sim_id" (dataset): la chiave delle righe e del controllo dei doppioni."""

    def __init__(self, store_dir, name, key="job"):
        if key not in KEYS:
            raise ValueError(f"chiave {key!r} non prevista")
        self.key = key
        self.job_of = {}     # chiave -> job
        os.makedirs(store_dir, exist_ok=True)
        self.store_path = os.path.join(store_dir, name + STORE_SUFFIX)
        self.index_path = os.path.join(store_dir, name + INDEX_SUFFIX)
        self._tmp_store = self.store_path + ".tmp"
        self._gz = gzip.open(self._tmp_store, "wt", encoding="utf-8", compresslevel=6)
        self.rows = {}

    def add(self, job, cell_data, files, sim_id=None):
        if (self.key == "sim_id") != (sim_id is not None):
            raise StoreError(f"{job}: sim_id {'mancante' if sim_id is None else 'inatteso'} per la chiave {self.key}")
        k = job if self.key == "job" else sim_id
        if k in self.rows:
            raise StoreError(f"{k}: due volte nello stesso tentativo")
        line, row = encode_simulation(job, cell_data, files, sim_id=sim_id)
        self._gz.write(line + "\n")
        self.rows[k] = row
        self.job_of[k] = job

    def close(self, keep=None):
        """Chiude e pubblica. keep: insieme dei job da tenere (gli altri vengono tolti
        riscrivendo lo store). Nessun job: niente file. Ritorna i job pubblicati."""
        self._gz.close()
        keep = None if keep is None else set(keep)
        drop = {k for k, j in self.job_of.items() if j not in keep} if keep is not None else set()
        if drop:
            drop_jobs = {self.job_of[k] for k in drop}
            tmp2 = self._tmp_store + "2"
            with gzip.open(self._tmp_store, "rt", encoding="utf-8") as fin, \
                    gzip.open(tmp2, "wt", encoding="utf-8", compresslevel=6) as fout:
                for line in fin:
                    if json.loads(line)["job"] not in drop_jobs:
                        fout.write(line)
            os.replace(tmp2, self._tmp_store)
            for k in drop:
                del self.rows[k]
                del self.job_of[k]
        if not self.rows:
            os.remove(self._tmp_store)
            return []
        os.replace(self._tmp_store, self.store_path)
        tmp_index = self.index_path + ".tmp"
        with open(tmp_index, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(index_fields(self.key))
            for k in sorted(self.rows):
                w.writerow(self.rows[k])
        os.replace(tmp_index, self.index_path)
        return sorted(self.rows)

    def abort(self):
        try:
            self._gz.close()
        finally:
            for p in (self._tmp_store, self._tmp_store + "2"):
                if os.path.exists(p):
                    os.remove(p)


def _read_post_json_dir(post_dir, job):
    """(cell_data, files) di una cartella post_json."""
    with gzip.open(os.path.join(post_dir, cell_data_name(job)), "rt", encoding="utf-8") as f:
        cell_data = json.load(f)
    files = {}
    for name in sorted(os.listdir(post_dir)):
        if name == cell_data_name(job):
            continue
        with open(os.path.join(post_dir, name), encoding="utf-8", newline="") as f:
            files[name] = f.read()
    return cell_data, files


def _key_of(job, sim_ids):
    """Chiave di un job: il job stesso (offline) o il suo sim_id (dataset); None se il
    dataset non lo aspetta (job di un altro modello o di un altro tentativo)."""
    return job if sim_ids is None else sim_ids.get(job)


def store_from_dir(jobs_dir, store_dir, name, skip=frozenset(), jobs=None, on_record=None, sim_ids=None):
    """Store di un tentativo da una cartella di job (fallback per-file, migrazione,
    backend remoto): solo i job con finished.ok e post_json, esclusi quelli in skip.
    jobs: se dato, solo questi. on_record(job, cell_data, files): solo per la migrazione.
    sim_ids: {job: sim_id} per il dataset (chiave "sim_id"; skip e' allora un insieme
    di sim_id, e i job fuori dalla mappa si ignorano). Ritorna le chiavi pubblicate."""
    names = sorted(jobs) if jobs is not None else sorted(os.listdir(jobs_dir))
    writer = StoreWriter(store_dir, name, key="job" if sim_ids is None else "sim_id")
    try:
        for job in names:
            k = _key_of(job, sim_ids)
            if k is None or k in skip:
                continue
            d = os.path.join(jobs_dir, job)
            post = os.path.join(d, "post_json")
            if not (os.path.isfile(os.path.join(d, "finished.ok"))
                    and os.path.isfile(os.path.join(post, cell_data_name(job)))):
                continue
            cell_data, files = _read_post_json_dir(post, job)
            writer.add(job, cell_data, files, sim_id=None if sim_ids is None else k)
            if on_record is not None:
                on_record(job, cell_data, files)
    except BaseException:
        writer.abort()
        raise
    return writer.close()


def store_from_tar(tar_path, store_dir, name, records_dir, skip=frozenset(), sim_ids=None, on_record=None):
    """Store di un tentativo dal suo post_json.tar, letto in streaming senza
    scompattarlo (D7). I membri di un job sono contigui nel tar (harvest passa una
    cartella per job), quindi un job e' completo quando il tar passa al successivo.
    I job senza finished.ok si scartano alla fine. run.json, failed_logs/ e markers/
    si scrivono in records_dir, come prima li lasciava l'estrazione.
    sim_ids: come in store_from_dir. on_record(job, cell_data, files): per ogni job
    aggiunto, prima del filtro su finished.ok (il chiamante tiene solo le chiavi
    pubblicate). Ritorna le chiavi pubblicate."""
    writer = StoreWriter(store_dir, name, key="job" if sim_ids is None else "sim_id")
    finished = set()
    current, cell_bytes, files = None, None, {}

    def flush():
        k = None if current is None else _key_of(current, sim_ids)
        if k is not None and k not in skip and cell_bytes is not None:
            cell_data = json.loads(gzip.decompress(cell_bytes).decode("utf-8"))
            writer.add(current, cell_data, files, sim_id=None if sim_ids is None else k)
            if on_record is not None:
                on_record(current, cell_data, files)

    try:
        with tarfile.open(tar_path, "r|*") as tf:
            for m in tf:
                parts = m.name.lstrip("./").split("/")
                top = parts[0]
                if top in ("run.json", "failed_logs", "markers"):
                    if m.isfile():
                        dst = os.path.join(records_dir, *parts)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        with open(dst, "wb") as out:
                            out.write(tf.extractfile(m).read())
                    continue
                if len(parts) == 2 and parts[1] == "finished.ok":
                    finished.add(top)
                    continue
                if len(parts) != 3 or parts[1] != "post_json" or not m.isfile():
                    continue
                if top != current:
                    flush()
                    current, cell_bytes, files = top, None, {}
                data = tf.extractfile(m).read()
                if parts[2] == cell_data_name(top):
                    cell_bytes = data
                else:
                    files[parts[2]] = data.decode("utf-8")
            flush()
        return writer.close(keep=finished)
    except BaseException:
        writer.abort()
        raise


# ==================== LETTURA ====================

class OfflineStore:
    """Indici di store_dir: quali simulazioni sono fatte e i loro dati di riepilogo (D5).
    key: "job" (offline) o "sim_id" (store di un modello del dataset)."""

    def __init__(self, store_dir, key="job"):
        if key not in KEYS:
            raise ValueError(f"chiave {key!r} non prevista")
        self.store_dir = store_dir
        self.key = key
        self.rows = {}       # chiave -> dict della riga dell'indice
        self.where = {}      # chiave -> nome del tentativo
        self.load()

    def names(self):
        """Tentativi con indice (uno store senza indice non conta: scrittura interrotta)."""
        out = []
        for p in sorted(glob.glob(os.path.join(self.store_dir, "*" + INDEX_SUFFIX))):
            name = os.path.basename(p)[:-len(INDEX_SUFFIX)]
            if os.path.isfile(os.path.join(self.store_dir, name + STORE_SUFFIX)):
                out.append(name)
        return out

    def load(self):
        self.rows, self.where = {}, {}
        for name in self.names():
            self._load_index(name)

    def _load_index(self, name):
        with open(os.path.join(self.store_dir, name + INDEX_SUFFIX), newline="") as f:
            for row in csv.DictReader(f):
                k = row[self.key]
                if k in self.where:
                    raise StoreError(f"{k} compare in due indici: {self.where[k]} e {name}")
                self.where[k] = name
                self.rows[k] = row

    def add_published(self, name):
        """Dopo aver scritto un tentativo: aggiunge il suo indice senza rileggere gli altri."""
        self._load_index(name)

    def has(self, job):
        return job in self.where

    def stop(self, job):
        row = self.rows.get(job)
        return None if row is None else row["stop"]

    def iter_records(self, jobs=None):
        """(chiave, riga dello store) per le chiavi volute (tutte se jobs e' None),
        leggendo ogni store una volta sola e solo quelli che ne contengono qualcuna."""
        wanted = None if jobs is None else set(jobs)
        names = self.names() if wanted is None else sorted({self.where[j] for j in wanted if j in self.where})
        for name in names:
            with gzip.open(os.path.join(self.store_dir, name + STORE_SUFFIX), "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if wanted is None or rec[self.key] in wanted:
                        yield rec[self.key], rec
