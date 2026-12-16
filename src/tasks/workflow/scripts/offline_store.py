"""
offline_store.py
----------------
Compact archive of the offline results (change offline-compact-chunk-storage).

Instead of one folder and four files per simulation in results/ (~50,000 files
per chunk on the shared NFS disk), every retrieved chunk attempt becomes
two files in store/ (design D1, D2):

  <name>.jsonl.gz   one JSON line per simulation:
                    {"job": ..., "frames": [[t, [id...], [x...], [y...], "apn..."], ...],
                     "files": {"input_parameters_<job>.json": "<testo>", ...}}
                    x and y in hundredths of a micrometre (cell_positions), phase in one
                    letter (a = alive, p = apoptotic, n = necrotic), no z (always
                    0 in 2D, verified). "files" keeps the exact text of the other files
                    of post_json (parameters, run_info, CPU times).
  <name>.index.csv  one row per simulation: job, stop, n_frames, live cells
                    at the last frame and in the 9 sectors of the 3x3 grid (design D4).

The same format serves the extraction dataset (change extraction-compact-storage,
D1): one store per model, with the key "sim_id" (<condition>_<context>_<replica>)
instead of the job name. The rows carry both; the index has the sim_id column at
the front. For the offline the key stays "job" and nothing changes.

The index is written AFTER the store, both as .tmp and then renamed: an index
exists only if its store is complete, and a simulation counts as done only
if it is in an index (D5). From a row the per-simulation files are rebuilt in the
current format, with positions at 0.01 um and z = 0 (D6).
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


# ==================== ENCODING ====================

def cell_data_name(job):
    return f"cell_data_{job}.json.gz"


def encode_simulation(job, cell_data, files, sim_id=None):
    """(store row, index row) of a simulation. sim_id: only for the dataset (key
    "sim_id"), added to the row and at the front of the index row.
    cell_data: {time: {"ID", "x_position", "y_position", "z_position", "current_phase"}}
    files: {file name: text} of the other files of post_json."""
    frames = []
    for t in sorted(cell_data, key=float):
        f = cell_data[t]
        ids, xs, ys, ph = f["ID"], f["x_position"], f["y_position"], f["current_phase"]
        zs = f.get("z_position", [0.0] * len(ids))
        if not (len(ids) == len(xs) == len(ys) == len(zs) == len(ph)):
            raise StoreError(f"{job}: fields of different length at time {t}")
        if any(z != 0 for z in zs):
            raise StoreError(f"{job}: z different from 0 at time {t}, it cannot be dropped")
        try:
            codes = "".join(PHASE_CODE[p] for p in ph)
        except KeyError as exc:
            raise StoreError(f"{job}: unknown phase {exc.args[0]!r} at time {t}") from None
        frames.append([t, list(ids), [to_hundredths(v) for v in xs], [to_hundredths(v) for v in ys], codes])

    run_info = {}
    ri_text = files.get(f"run_info_{job}.json")
    if ri_text is not None:
        try:
            run_info = json.loads(ri_text)
        except ValueError:
            raise StoreError(f"{job}: run_info unreadable") from None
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
    """cell_data in the current format from a store row: positions at 0.01 um, z = 0."""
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
    """Compressed cell_data. mtime=0: same data, same bytes (no time in the gzip header)."""
    return gzip.compress(json.dumps(cell_data).encode("utf-8"), mtime=0)


def write_post_json(record, post_dir):
    """The per-simulation files of a store row, with the post_json names."""
    os.makedirs(post_dir, exist_ok=True)
    job = record["job"]
    with open(os.path.join(post_dir, cell_data_name(job)), "wb") as f:
        f.write(cell_data_gz_bytes(decode_cell_data(record)))
    for name, text in record["files"].items():
        with open(os.path.join(post_dir, name), "w", encoding="utf-8", newline="") as f:
            f.write(text)


DATASET_FOLDERS = ("cell_data", "input_parameters")


def dataset_store_dir(model_dir):
    """Store of a dataset model: <dataset>/<model>/data/store (extraction-compact-storage, D2)."""
    return os.path.join(model_dir, "data", "store")


def dataset_file_contents(record):
    """{(folder, file name): bytes} of the per-simulation dataset files of a row
    with sim_id (change extraction-compact-storage, D8): names by sim_id as in the
    current layout, cell_data with the same writer as the store, input_parameters the
    original text. run_info is not released (change dataset-release-export, D2):
    stop and n_frames are in the store index and in the manifest."""
    sim_id, job, files = record["sim_id"], record["job"], record["files"]
    return {
        ("cell_data", f"cell_data_{sim_id}.json.gz"): cell_data_gz_bytes(decode_cell_data(record)),
        ("input_parameters", f"input_parameters_{sim_id}.json"): files[f"input_parameters_{job}.json"].encode("utf-8"),
    }


def write_dataset_files(record, data_dir):
    """Write the per-simulation files of a row in data_dir/<folder>/. Skip those
    already present with the same content; cell_data last (it says "present").
    Return how many files it wrote."""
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
    """Fingerprint of a simulation: rounded cell_data and text of the other files.
    The migration uses it to verify the store without re-reading the originals."""
    h = hashlib.sha256()
    h.update(json.dumps(cell_data_rounded, sort_keys=True).encode())
    for name in sorted(files):
        h.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    return h.hexdigest()


# ==================== WRITING ====================

def free_name(store_dir, name):
    """Name for a new store of the attempt `name`: name itself if it has no
    index yet, otherwise name.r1, name.r2, ... A second retrieval of the same
    attempt (client restarted between index and remote cleanup) never overwrites
    a published store. A store without an index does not count and is rewritten (D2)."""
    cand, k = name, 0
    while os.path.exists(os.path.join(store_dir, cand + INDEX_SUFFIX)):
        k += 1
        cand = f"{name}.r{k}"
    return cand


class StoreWriter:
    """Write <name>.jsonl.gz and <name>.index.csv in store_dir (D2). key: "job"
    (offline) or "sim_id" (dataset): the key of the rows and of the duplicate check."""

    def __init__(self, store_dir, name, key="job"):
        if key not in KEYS:
            raise ValueError(f"key {key!r} not expected")
        self.key = key
        self.job_of = {}     # key -> job
        os.makedirs(store_dir, exist_ok=True)
        self.store_path = os.path.join(store_dir, name + STORE_SUFFIX)
        self.index_path = os.path.join(store_dir, name + INDEX_SUFFIX)
        self._tmp_store = self.store_path + ".tmp"
        self._gz = gzip.open(self._tmp_store, "wt", encoding="utf-8", compresslevel=6)
        self.rows = {}

    def add(self, job, cell_data, files, sim_id=None):
        if (self.key == "sim_id") != (sim_id is not None):
            raise StoreError(f"{job}: sim_id {'missing' if sim_id is None else 'unexpected'} for the key {self.key}")
        k = job if self.key == "job" else sim_id
        if k in self.rows:
            raise StoreError(f"{k}: twice in the same attempt")
        line, row = encode_simulation(job, cell_data, files, sim_id=sim_id)
        self._gz.write(line + "\n")
        self.rows[k] = row
        self.job_of[k] = job

    def close(self, keep=None):
        """Close and publish. keep: set of the jobs to keep (the others are removed
        by rewriting the store). No job: no file. Return the published jobs."""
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
    """(cell_data, files) of a post_json folder."""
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
    """Key of a job: the job itself (offline) or its sim_id (dataset); None if the
    dataset does not expect it (job of another model or of another attempt)."""
    return job if sim_ids is None else sim_ids.get(job)


def store_from_dir(jobs_dir, store_dir, name, skip=frozenset(), jobs=None, on_record=None, sim_ids=None):
    """Store of an attempt from a folder of jobs (per-file fallback, migration,
    remote backend): only the jobs with finished.ok and post_json, excluding those in skip.
    jobs: if given, only these. on_record(job, cell_data, files): only for the migration.
    sim_ids: {job: sim_id} for the dataset (key "sim_id"; skip is then a set
    of sim_id, and the jobs outside the map are ignored). Return the published keys."""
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
    """Store of an attempt from its post_json.tar, read in streaming without
    unpacking it (D7). The members of a job are contiguous in the tar (harvest passes one
    folder per job), so a job is complete when the tar moves on to the next.
    Jobs without finished.ok are discarded at the end. run.json, failed_logs/ and markers/
    are written in records_dir, as the extraction used to leave them.
    sim_ids: as in store_from_dir. on_record(job, cell_data, files): for every job
    added, before the filter on finished.ok (the caller keeps only the published
    keys). Return the published keys."""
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


# ==================== READING ====================

class OfflineStore:
    """Indexes of store_dir: which simulations are done and their summary data (D5).
    key: "job" (offline) or "sim_id" (store of a dataset model)."""

    def __init__(self, store_dir, key="job"):
        if key not in KEYS:
            raise ValueError(f"key {key!r} not expected")
        self.store_dir = store_dir
        self.key = key
        self.rows = {}       # key -> dict of the index row
        self.where = {}      # key -> name of the attempt
        self.load()

    def names(self):
        """Attempts with an index (a store without an index does not count: interrupted write)."""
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
                    raise StoreError(f"{k} appears in two indexes: {self.where[k]} and {name}")
                self.where[k] = name
                self.rows[k] = row

    def add_published(self, name):
        """After writing an attempt: add its index without re-reading the others."""
        self._load_index(name)

    def has(self, job):
        return job in self.where

    def stop(self, job):
        row = self.rows.get(job)
        return None if row is None else row["stop"]

    def iter_records(self, jobs=None):
        """(key, store row) for the wanted keys (all if jobs is None),
        reading each store only once and only those that contain some of them."""
        wanted = None if jobs is None else set(jobs)
        names = self.names() if wanted is None else sorted({self.where[j] for j in wanted if j in self.where})
        for name in names:
            with gzip.open(os.path.join(self.store_dir, name + STORE_SUFFIX), "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if wanted is None or rec[self.key] in wanted:
                        yield rec[self.key], rec
