"""
selection_driver.py
-------------------
Model selection in two phases, with a single driver (change interface-mutation-selection,
spec benchmark-construction/model-selection-workflow):

  interface  unit = base model, candidates = its interfaces (INTERFACE: N 10 / B 100 / M 1000)
  mutation   unit = kept interface, candidates = its mutants (MUTATION: N 35 / B 350 / M 1050)

For each unit the candidates are simulated in draw order, in chunks on the HPC
(selection_pool_job.sh, selection_chunk_worker.py with Hoad's rule on the node). As soon as the first
j*B EFFECTIVE candidates are known (j >= 2) and all those drawn before them have finished, the
batch check with max-min is run (selection_maxmin.batch_maxmin): the unit stops by itself if
f < SELECTION_STOP_F or at the cap M. A stopped unit receives no more chunks; chunks in flight are
fetched and their candidates stay on disk outside the selection. Families with at most
NUM_GENERICS_BY_FAMILY valid interfaces are taken whole (interface phase).

Usage (from src/tasks; the Snakemake rule does the same):

  python workflow/scripts/selection_driver.py run --phase interface --config config/config.yaml
  python workflow/scripts/selection_driver.py run --phase mutation  --config config/config.yaml
  python workflow/scripts/selection_driver.py interface-assignment --config config/config.yaml
  python workflow/scripts/selection_driver.py pool --config config/config.yaml

The driver runs for days: launch it in a screen. A new start resumes from what is on disk
(same draws, same seeds). Manual brakes: <phase root>/STOP stops everything (chunks in
flight finish), <root>/stop_list (units or families, one per line) stops those.

Modes (design D11: no file already on disk is deleted or rewritten):
  normal           simulates; the counts are only appended.
  --no-simulation  no simulation: recomputes the checks from the data already on disk and writes
                   the selection files; if even one simulation is needed, error. Writes
                   nothing in chunks/, counts/, state/, failed_logs/, models/.
  check only       automatic when every unit is already stopped and nothing is in flight: writes only
                   done.json (and, for the interface phase, parents.json if missing).

Outputs per unit (<root>/<unit>/): models/, sim/ (chunks/, counts/, state/, failed_logs/,
energy_cache.npz), checks.jsonl, report.json(l), D.npy, kept.json, stopped.json; for the
mutation phase also draw.json and possibly exhausted.json. At the root: STATUS.md, campaign.json,
done.json, and for the interface phase parents.json and cross_branch_report.json.

Names kept from the data already produced (not changed: they identify files on disk and on the HPC):
chunks are called L1_<family>__cNNN (interface) and L2_<interface>__cNNN (mutation),
the archive of a chunk is clustering.tar (selection_hpc.CHUNK_TAR), and the parent_by field of
interface_assignment.jsonl is "phase1_batch_maxmin" or "take_all".
"""

import argparse
import contextlib
import dataclasses
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boolean_model_mutation as bmm
import selection_candidates as cc
import selection_hpc as sh
import selection_maxmin as sm
from simulation_model_protocol import SimulationParameters

PHASES = ("interface", "mutation")
FINISHED = ("done", "discarded", "removed")
# Prefix of the chunk names and separator of the draw index in the identifiers.
CHUNK_PREFIX = {"interface": "L1_", "mutation": "L2_"}
ID_SEP = {"interface": "__I", "mutation": "__M"}
PARENTS_FILE = "parents.json"
DONE_FILE = "done.json"
RUN_FILE = "run.json"
MAX_TIME_LIMIT_SECONDS = 24 * 3600     # MaxTime of the partition cpu_sapphire


# --------------------------------------------------------------------------- configuration

class Cfg:
    """config.yaml; paths are relative to src/tasks (where Snakemake runs)."""

    def __init__(self, path):
        with open(path) as f:
            self.c = yaml.safe_load(f)
        self.file = os.path.abspath(path)
        self.root = os.path.dirname(os.path.dirname(self.file))

    def path(self, key):
        return os.path.normpath(os.path.join(self.root, self.c[key]))

    def __getitem__(self, key):
        if key not in self.c:
            raise KeyError(f"{self.file}: missing configuration key {key!r}")
        return self.c[key]

    @property
    def ref(self):
        return self.path("source_boolean_models_dir")

    @property
    def k1(self):
        return int(self["NUM_GENERICS_BY_FAMILY"])

    def root_of(self, phase):
        return self.path(f"{phase}_output_dir")

    def block(self, phase):
        return self[phase.upper()]

    def lock_dir(self):
        """Directory of the slots lock, shared by the two phases."""
        return os.path.commonpath([self.root_of("interface"), self.root_of("mutation")])


def sim_params_dict():
    if os.environ.get("PHYSIBENCH_LEGACY") == "1":
        raise RuntimeError("PHYSIBENCH_LEGACY=1 is set: the selection must run with the default simulator settings")
    sp = SimulationParameters.get_test_defaults()
    if sp.max_time != 2160 or sp.save_interval != 60:
        raise RuntimeError(f"expected max_time 2160 / save_interval 60 (37 frames), got {sp.max_time}/{sp.save_interval}")
    # Only the selection turns on the simulator switches (change
    # clustering-live-counts-early-stop): it counts the live cells itself, stops
    # at extinction (the worker completes the frames with 0), cap on live cells only.
    sp = dataclasses.replace(sp, write_live_counts=True, stop_on_extinction=True, cell_cap_live_only=True)
    return dataclasses.asdict(sp)


def rule_params(cfg):
    """Parameters of the capped block Hoad rule (change level1-campaign-hoad-capped)."""
    p = {"e": float(cfg["SELECTION_HOAD_E"]), "z": float(cfg["SELECTION_HOAD_Z"]),
         "first_check": int(cfg["SELECTION_FIRST_CHECK"]), "block": int(cfg["SELECTION_BLOCK"]),
         "lookahead": int(cfg["SELECTION_LOOKAHEAD"]), "cap": int(cfg["SELECTION_MAX_REPLICATES"])}
    import replicate_rule as rr
    rr.HoadRule(**p)                      # fails immediately if the parameters are not valid
    return p


def set_cfg(cfg, phase):
    """Parameters of a chunk of the phase (chunk.json)."""
    return {"rule": rule_params(cfg), "pilot": False,
            "zero_fraction": float(cfg["SELECTION_ZERO_FRACTION"]),
            "replicate_seed": int(cfg["REPLICATE_SEED"]), "protocol_seed": int(cfg["PROTOCOL_SEED"]),
            "protocols_file": cfg.path("online_protocols_file"), "sim_params": sim_params_dict(),
            "sim_retries": 1, "env_retries": 2, "expected_frames": 37,
            "sectors": bool(cfg.block(phase)["sectors"])}


def phase_params(cfg, phase):
    b = cfg.block(phase)
    return {"N": int(b["N"]), "B": int(b["B"]), "M": int(b["M"])}


def _positive_int(value, key):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be an integer >= 1, got {value!r}")
    return value


def _time_limit(value, key):
    """A SLURM limit "H:MM:SS" or "HH:MM:SS", at most 24 h (change level2-time-limit-by-family)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", value) if isinstance(value, str) else None
    if m is None or int(m.group(2)) > 59 or int(m.group(3)) > 59:
        raise ValueError(f"{key} must be a string H:MM:SS or HH:MM:SS, got {value!r}")
    h, mi, se = (int(g) for g in m.groups())
    if h * 3600 + mi * 60 + se > MAX_TIME_LIMIT_SECONDS:
        raise ValueError(f"{key} must be at most 24:00:00 (partition MaxTime), got {value!r}")
    return value


def phase_settings(cfg, phase):
    """Run settings of the phase, validated (they do not change the results)."""
    b = cfg.block(phase)
    name = phase.upper()
    size = _positive_int(b["chunk_size"], f"{name}.chunk_size")
    by_family = b.get("chunk_size_by_family") or {}
    if not isinstance(by_family, dict):
        raise ValueError(f"{name}.chunk_size_by_family must be a mapping family -> size, got {by_family!r}")
    by_family = {str(f): _positive_int(n, f"{name}.chunk_size_by_family[{f}]") for f, n in by_family.items()}
    limit = _time_limit(b["time_limit"], f"{name}.time_limit")
    lim_by = b.get("time_limit_by_family") or {}
    if not isinstance(lim_by, dict):
        raise ValueError(f"{name}.time_limit_by_family must be a mapping family -> time limit, got {lim_by!r}")
    lim_by = {str(f): _time_limit(t, f"{name}.time_limit_by_family[{f}]") for f, t in lim_by.items()}
    prio = b.get("family_priority") or []
    if not isinstance(prio, list) or not all(isinstance(f, str) for f in prio):
        raise ValueError(f"{name}.family_priority must be a list of base models, got {prio!r}")
    dup = sorted({f for f in prio if prio.count(f) > 1})
    if dup:
        raise ValueError(f"{name}.family_priority names {dup} more than once")
    total = int(cfg["SELECTION_TOTAL_MAX_CHUNKS"])
    max_chunks = b.get("max_chunks")
    max_chunks = total if max_chunks is None else min(total, _positive_int(max_chunks, f"{name}.max_chunks"))
    out = {"chunk_size": size, "chunk_size_by_family": by_family, "time_limit": limit,
           "time_limit_by_family": lim_by, "family_priority": prio,
           "max_open_per_unit": _positive_int(b["max_open_per_unit"], f"{name}.max_open_per_unit"),
           "max_chunks": max_chunks}
    if phase == "mutation":
        out["draw_block"] = _positive_int(b["draw_block"], f"{name}.draw_block")
        out["draw_attempts_factor"] = _positive_int(b["draw_attempts_factor"], f"{name}.draw_attempts_factor")
    return out


def default_account_name(cfg):
    """Name of the default account: the user part of remote_url (e.g. rsmeriglio)."""
    return str(cfg["remote_url"]).split("@")[0]


def extra_accounts(cfg, phase):
    """Additional accounts of the phase (change two-hpc-accounts-level2), validated: list of
    {name, remote_url, remote_base, max_chunks}. max_chunks integer >= 0 (0 = no new chunks)."""
    entries = cfg.block(phase).get("extra_accounts") or []
    where0 = f"{phase.upper()}.extra_accounts"
    if not isinstance(entries, list):
        raise ValueError(f"{where0} must be a list of accounts")
    default = default_account_name(cfg)
    seen, out = {default}, []
    for i, e in enumerate(entries):
        where = f"{where0}[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"{where}: expected a mapping, got {e!r}")
        for k in ("name", "remote_url", "remote_base", "max_chunks"):
            if e.get(k) in (None, ""):
                raise ValueError(f"{where}: missing {k}")
        name, cap = str(e["name"]), e["max_chunks"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ValueError(f"{where} ({name}): max_chunks must be an integer >= 0, got {cap!r}")
        if name in seen:
            raise ValueError(f"{where} ({name}): name already used (the default account is {default!r})")
        seen.add(name)
        out.append({"name": name, "remote_url": str(e["remote_url"]),
                    "remote_base": str(e["remote_base"]).rstrip("/"), "max_chunks": cap})
    return out


def make_remotes(cfg, phase):
    """Accounts of the phase in order (default first): name -> {"remote", "cap"}. Default:
    remote_url and selection_remote_*, cap = max_chunks of the phase within SELECTION_TOTAL_MAX_CHUNKS."""
    st = phase_settings(cfg, phase)
    default = sh.SshRemote(cfg["remote_url"], cfg["selection_remote_jobs_path"],
                           cfg["selection_remote_results_path"], cfg["selection_pool_script_name"],
                           cfg["selection_remote_base"], time_limit=st["time_limit"])
    accounts = {default_account_name(cfg): {"remote": default, "cap": st["max_chunks"]}}
    for e in extra_accounts(cfg, phase):
        base = e["remote_base"]
        accounts[e["name"]] = {"remote": sh.SshRemote(e["remote_url"], f"{base}/jobs", f"{base}/results",
                                                      cfg["selection_pool_script_name"], base,
                                                      time_limit=st["time_limit"]),
                               "cap": e["max_chunks"]}
    return accounts


# --------------------------------------------------------------------------- files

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


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def read_name_list(path):
    """Names (families or units) from a text file, one per line, '#' comment; order kept."""
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            name = line.split("#", 1)[0].strip()
            if name and name not in out:
                out.append(name)
    return out


@contextlib.contextmanager
def slots_lock(lock_dir):
    """Exclusive lock (flock) on chunk opening, shared by the two phases: counting the open
    chunks and registering a new one is a critical section."""
    os.makedirs(lock_dir, exist_ok=True)
    with open(os.path.join(lock_dir, ".selection_slots.lock"), "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def open_chunks_on_disk(roots, account=None, default_account=None):
    """Incomplete chunks on disk in the given roots (<root>/<unit>/sim/chunks/chunks.json).
    A stopped phase (STOP file in its root) does not resubmit incomplete chunks: those without a
    job in flight do not count. With account, only the chunks of that account count (no field: default)."""
    n = 0
    for root in roots:
        stopped = os.path.exists(os.path.join(root, "STOP"))
        for path in glob.glob(os.path.join(root, "*", "sim", "chunks", "chunks.json")):
            n += sum(1 for c in (_read_json(path, {}) or {}).values()
                     if not c.get("complete") and not (stopped and c.get("job") is None)
                     and (account is None or c.get("account", default_account) == account))
    return n


# --------------------------------------------------------------------------- draws

def interface_provider(cfg, family, base_dir):
    """provider(n): the first n interface candidates (prefix-stable, the same seeded draw
    as the campaign of 2026-11-10), with the generic .bnd/.cfg written in base_dir/models if missing."""
    models = os.path.join(base_dir, "models")
    cache = {}

    def provider(n):
        if n not in cache:
            rec = cc.draw_interfaces(cc.load_reference(cfg.ref, family), family, n, cfg.k1,
                                     int(cfg["INTERFACE_SEED"]))
            os.makedirs(models, exist_ok=True)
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


def find_interface_base(cfg, interface):
    """(family, path without extension of the interface model) in the interface phase."""
    family = interface.split("__I")[0]
    return family, os.path.join(cfg.root_of("interface"), family, "models", interface)


def mutant_draw(cfg, interface, set_dir, n, max_attempts=None):
    """Incremental draw of the mutants (change level2-campaign).

    The state is in <set_dir>/draw.json (record of draw_mutants) and the models in <set_dir>/models.
    If the accepted mutants are already at least n, nothing is drawn. Otherwise it resumes from the
    saved state: the result is the same as a draw from scratch (draw_mutants, state=).
    max_attempts: cap on the attempts of this call; if reached, the record has exhausted = True."""
    import io
    path = os.path.join(set_dir, "draw.json")
    state = _read_json(path)
    if state is not None and len(state["candidates"]) >= n:
        return state
    family, base = find_interface_base(cfg, interface)
    with contextlib.redirect_stdout(io.StringIO()):          # mutate() prints one line per attempt
        rec = cc.draw_mutants(base, interface, os.path.join(set_dir, "models"), n, int(cfg["MUTATION_SEED"]),
                              cfg["MUTATION_P"], int(cfg["MIN_MUTATIONS"]), int(cfg["MAX_MUTATIONS"]),
                              int(cfg["MAX_CREATED_NODES"]), log=lambda *a: None, state=state,
                              max_attempts=max_attempts, canon_max_vars=int(cfg["CANON_MAX_VARS"]))
    cc.write_json(path, rec)
    return rec


def mutant_items(rec, set_dir, family):
    """Candidates in the chunk format ({id, family, model, draw_index, base})."""
    return [{"id": c["id"], "family": family, "model": c["id"], "draw_index": c["draw_index"],
             "base": os.path.join(set_dir, "models", c["id"])} for c in rec["candidates"]]


# --------------------------------------------------------------------------- one unit

class UnitSet:
    """State of a unit in the phase: chunks, draw, checks, report."""

    def __init__(self, cfg, phase, unit, family, root):
        self.cfg, self.phase, self.unit, self.family = cfg, phase, unit, family
        self.dir = os.path.join(root, unit)
        self.sim = os.path.join(self.dir, "sim")
        self.set_name = CHUNK_PREFIX[phase] + unit
        self.chunks_path = os.path.join(self.sim, "chunks", "chunks.json")
        self.chunks = _read_json(self.chunks_path, {})
        self.records_path = os.path.join(self.dir, "report.jsonl")
        self.exhausted_path = os.path.join(self.dir, "exhausted.json")
        self.exhausted = os.path.isfile(self.exhausted_path)
        self.stopped_path = os.path.join(self.dir, "stopped.json")
        self.stopped = _read_json(self.stopped_path)          # None until the rule stops it
        self.checks_path = os.path.join(self.dir, "checks.jsonl")
        self.kept_path = os.path.join(self.dir, "kept.json")
        self.last_report = (self.history(1) or [None])[-1]
        self._n_valid = None
        self._provider = None

    # -- draw
    def n_valid(self):
        if self._n_valid is None:
            self._n_valid = cc.InterfaceSpace(cc.load_reference(self.cfg.ref, self.family)).count_valid()
        return self._n_valid

    def take_all(self):
        """Interface phase: family with at most NUM_GENERICS_BY_FAMILY valid interfaces, taken whole."""
        return self.phase == "interface" and self.n_valid() <= self.cfg.k1

    def check_registry(self):
        """Every chunk folder on disk must be in the registry, and vice versa (design D11)."""
        cdir = os.path.join(self.sim, "chunks")
        on_disk = set()
        if os.path.isdir(cdir):
            on_disk = {d for d in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, d))}
        missing = sorted(set(self.chunks) - on_disk)
        extra = sorted(on_disk - set(self.chunks))
        if missing or extra:
            raise RuntimeError(f"{self.unit}: chunk registry {self.chunks_path} does not match the chunk folders: "
                               f"in the registry but not on disk {missing[:5]}, on disk but not in the registry {extra[:5]}")

    def save(self):
        _write_json(self.chunks_path, self.chunks)

    def assigned(self):
        return sum(len(c["ids"]) for c in self.chunks.values())

    def open_count(self):
        return sum(1 for c in self.chunks.values() if not c["complete"])

    def draw(self):
        return _read_json(os.path.join(self.dir, "draw.json"), {}) or {}

    def _interface_items(self, size):
        start = self.assigned()
        want = start + size
        if self.take_all():
            want = min(want, self.n_valid())
        if want <= start:
            self.exhausted = True
            return None
        if self._provider is None:
            self._provider = interface_provider(self.cfg, self.family, self.dir)
        cands = self._provider(want)
        if len(cands) < want:
            self.exhausted = True
        return cands[start:want] or None

    def _mutant_items(self, size, attempts_factor, block, log):
        """The next `size` unassigned mutants; None (and unit exhausted) if the guard triggers.
        The draw advances in blocks that end at multiples of `block`, each with at most
        attempts_factor x block attempts; the first short block makes the unit exhausted (change
        level2-bigger-chunks, design D3): where and whether it is exhausted depends only on the sequence
        of attempts, not on the chunk size."""
        start = self.assigned()
        need = start + size
        have = len(self.draw().get("candidates") or [])
        rec = None
        while have < need:
            target = (have // block + 1) * block
            rec = mutant_draw(self.cfg, self.unit, self.dir, target, max_attempts=attempts_factor * block)
            if len(rec["candidates"]) < target:
                self.exhausted = True
                _write_json(self.exhausted_path, {"time": _now(), "interface": self.unit,
                                                  "accepted": len(rec["candidates"]), "requested": target,
                                                  "attempts": rec["attempts"], "rejected": rec["rejected"],
                                                  "max_attempts_per_block": attempts_factor * block,
                                                  "block": block, "chunk_size": size})
                log(f"[mutation] {self.unit}: draw exhausted ({len(rec['candidates'])}/{target} "
                    f"after {rec['attempts']} attempts, rejected {rec['rejected']})")
                return None
            have = len(rec["candidates"])
        if rec is None:
            rec = mutant_draw(self.cfg, self.unit, self.dir, need)     # already drawn: draws nothing
        return mutant_items(rec, self.dir, self.family)[start:start + size]

    def open_chunk(self, size, set_cfg_, settings, log=print, account=None):
        """New chunk with the next `size` unassigned candidates; None if there are none."""
        if self.phase == "interface":
            part = self._interface_items(size)
        else:
            part = self._mutant_items(size, settings["draw_attempts_factor"], settings["draw_block"], log)
        if not part:
            return None
        name = sh._chunk_name(self.set_name, len(self.chunks))
        os.makedirs(os.path.join(self.sim, "chunks"), exist_ok=True)
        local = os.path.join(self.sim, "chunks", name, "payload")
        sh._prepare_chunk(local, name, part, set_cfg_)        # error if the folder already exists
        self.chunks[name] = {"ids": [c["id"] for c in part], "shipped": False, "job": None, "complete": False,
                             "submissions": 0, "no_progress": 0, "sims_seen": 0, "opened_at": _now()}
        if account is not None:
            self.chunks[name]["account"] = account
        self.save()
        return name

    # -- state and checks
    def statuses(self):
        out = {}
        for c in self.chunks.values():
            for cid in c["ids"]:
                out[cid] = _read_json(os.path.join(self.sim, "state", cid + ".json"))
        return out

    def draw_index(self, cid):
        return int(cid.rsplit(ID_SEP[self.phase], 1)[1])

    def expectation(self, params):
        """(effective expected with the candidates already assigned, next check), from the last line of the
        report (change level2-fill-slots-fast-first, design D3): done + y x pending, with y = done /
        finished (1 if none has finished); the check is the next multiple of B from 2B, at most M."""
        r = self.last_report or {}
        done = r.get("complete", 0)
        finished = done + r.get("removed", 0) + r.get("discarded", 0)
        pending = max(0, self.assigned() - finished)
        y = done / finished if finished else 1.0
        eff = r.get("effective_in_prefix", 0)
        target = min(params["M"], max(2, eff // params["B"] + 1) * params["B"])
        return done + y * pending, target

    def kept_record(self, kept, extra):
        """kept.json; for the mutation phase the same format as the level 2 files already on disk."""
        rec = {"interface": self.unit} if self.phase == "mutation" else {}
        rec.update({"family": self.family, "kept": kept})
        rec.update(extra)
        rec.update({"sim_dir": self.sim, "models_dir": os.path.join(self.dir, "models")})
        return rec

    def record(self, chunk_name, params, stop_f, base_seed, base_draws):
        """One report line (append-only) and, if there are new checks, the batch selection.

        Finished prefix: the candidates with draw index lower than the first not yet finished.
        The effective (complete) ones of that prefix, in draw order, go to
        selection_maxmin.batch_maxmin: so the check with j*B effective always uses the
        same candidates, whatever the order in which the chunks finished."""
        states = self.statuses()
        by = {"done": [], "removed": [], "discarded": [], "active": [], None: []}
        for cid, st in states.items():
            by[st["status"] if st else None].append(cid)
        order = sorted(states, key=self.draw_index)
        prefix = []
        for cid in order:
            st = states[cid]
            if not st or st["status"] not in FINISHED:
                break
            prefix.append(cid)
        effective = [c for c in prefix if states[c]["status"] == "done"]
        reps = [states[c]["replicates"] for c in by["done"]]
        draw = self.draw()
        # same keys as the level 2 lines (mutation phase) already on disk
        rec = {"time": _now(), "chunk": chunk_name}
        if self.phase == "mutation":
            rec.update({"interface": self.unit, "family": self.family, "pilot": False})
        else:
            rec["family"] = self.family
        rec.update({"drawn": len(states), "complete": len(by["done"]), "removed": len(by["removed"]),
               "discarded": len(by["discarded"]), "active": len(by["active"]) + len(by[None]),
               "cap_reached": sum(1 for c in by["done"] if states[c].get("cap_reached")),
               "replicate_distribution": {str(r): reps.count(r) for r in sorted(set(reps))},
               "rule": rule_params(self.cfg), "params": params, "stop_f": stop_f,
               "effective_in_prefix": len(effective)})
        if self.phase == "mutation":
            rec.update({"draw_attempts": draw.get("attempts"), "draw_rejected": draw.get("rejected")})
        else:
            rec["drawn_in_prefix"] = len(prefix)
        if self.stopped is None and self.take_all():
            rec["take_all"] = True
            n_valid = self.n_valid()
            if len(prefix) >= n_valid:
                _write_json(self.kept_path, self.kept_record(effective, {
                    "take_all": True, "n_valid": n_valid, "n_effective": len(effective),
                    "params": params, "stop_f": stop_f, "inspect_first": effective}))
                self.stopped = {"time": _now(), "reason": "take_all", "n_effective": len(effective),
                                "n_valid": n_valid, "checks": 0, "r": None}
                _write_json(self.stopped_path, self.stopped)
                rec["stopped"] = self.stopped
        elif self.stopped is None and len(effective) >= 2 * params["B"]:
            sigs = sm.load_signatures(self.sim, effective)
            _, D, _ = sm.energy_matrix_cached(self.sim, effective, [sigs[i] for i in effective])
            res = sm.batch_maxmin(D, params["N"], params["B"], params["M"], stop_f)
            done_checks = _count_lines(self.checks_path)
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
                used = effective[:n_pool]
                last_used = self.draw_index(used[-1])
                drawn_used = [c for c in states if self.draw_index(c) <= last_used]
                kept_ids = [effective[i] for i in fin["picks"]]
                extra = {"r": fin["r"], "cover": fin["cover"], "n_effective": n_pool}
                if self.phase == "interface":
                    extra["n_drawn_used"] = len(drawn_used)
                extra.update({"params": params, "stop_f": stop_f,
                              "random_baseline": sm.random_min_distance(D[:n_pool, :n_pool], params["N"],
                                                                        base_draws, base_seed),
                              "inspect_first": kept_ids})
                _write_json(self.kept_path, self.kept_record(kept_ids, extra))
                self.stopped = {"time": _now(), "reason": "f" if res["state"] == "stopped_f" else "cap",
                                "n_effective": n_pool, "checks": len(res["checks"]), "r": fin["r"]}
                if self.phase == "interface":
                    self.stopped["n_drawn_used"] = len(drawn_used)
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


# --------------------------------------------------------------------------- units of the phases

def read_parents(cfg):
    """[(family, [interfaces in the order chosen by the interface phase])] from parents.json."""
    path = os.path.join(cfg.root_of("interface"), PARENTS_FILE)
    data = _read_json(path)
    if data is None:
        raise RuntimeError(f"{path} not found: run the interface phase first")
    fams = {}
    for p in sorted(data["parents"], key=lambda p: p["position"]):
        fams.setdefault(p["family"], []).append(p["interface"])
    order = list(dict.fromkeys(p["family"] for p in data["parents"]))
    return [(f, fams[f]) for f in order]


def phase_units(cfg, phase):
    """[(family, [units])] of the phase, in order."""
    if phase == "interface":
        return [(f, [f]) for f in cfg.block("interface")["families"]]
    wanted = cfg.block("mutation")["units"]
    out = []
    for fam, itfs in read_parents(cfg):
        keep = [i for i in itfs if wanted == "all" or i in wanted]
        if keep:
            out.append((fam, keep))
    return out


def write_parents(cfg, sets, params, stop_f):
    """parents.json of the interface phase (all families stopped): per family the kept interfaces,
    in the order of the choices."""
    fams, parents = {}, []
    for fam in cfg.block("interface")["families"]:
        s = sets[fam]
        kept = _read_json(s.kept_path)
        reason = s.stopped["reason"]
        state = {"take_all": "take_all", "f": "stopped_f", "cap": "stopped_cap"}[reason]
        # D_sha256: sha256 of <family>/D.npy (the distances between the effective ones used). In the
        # 2026-11 files it was the sha256 of the D of all the effective ones of level 1: here D is only the one used.
        d_path = os.path.join(s.dir, "D.npy")
        fams[fam] = {"state": state, "kept": len(kept["kept"]),
                     "n_effective_used": None if reason == "take_all" else kept["n_effective"],
                     "r": kept.get("r"),
                     "D_sha256": None if reason == "take_all" else _sha256(d_path)}
        parents += [{"interface": c, "family": fam, "position": i} for i, c in enumerate(kept["kept"])]
    _write_json(os.path.join(cfg.root_of("interface"), PARENTS_FILE),
                {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                 "params": params, "stop_f": stop_f, "families": fams, "parents": parents})
    return parents


def cross_branch_report(cfg, phase, sets):
    """Cross-branch report on the kept models of the phase (no threshold, none removed)."""
    members = []
    for s in sets.values():
        kept = _read_json(s.kept_path)
        members += [(s.sim, c) for c in kept["kept"]]
    rep, _ = sm.cross_branch_report(members)
    _write_json(os.path.join(cfg.root_of(phase), "cross_branch_report.json"), rep)


# --------------------------------------------------------------------------- readable status

def write_status(root, phase, fams, sets, meta, cores_per_chunk, caps, params, default, lock_roots):
    """STATUS.md in Italian: head, then per family a summary and one line per unit."""
    now = time.time()
    mine = sum(s.open_count() for s in sets.values())
    total = open_chunks_on_disk(lock_roots)
    total_max = sum(caps.values())
    per_account = ", ".join(f"{a} {open_chunks_on_disk(lock_roots, a, default)} su {cap}" for a, cap in caps.items())
    sims = sum(s.sims_done() for s in sets.values())
    hours = max(1e-9, (now - meta["started_epoch"]) / 3600)
    stops = read_name_list(os.path.join(root, "stop_list"))
    manual = lambda s: s.unit in stops or s.family in stops
    count = lambda reason: sum(1 for s in sets.values() if s.stopped and s.stopped["reason"] == reason)
    n_man = sum(1 for s in sets.values() if not s.stopped and manual(s))
    n_ex = sum(1 for s in sets.values() if s.exhausted and not s.stopped)
    n_f, n_cap, n_all = count("f"), count("cap"), count("take_all")
    label = "interfaccia" if phase == "mutation" else "famiglia"
    L = [f"# Selezione, fase {phase}", "",
         f"Aggiornato: {_now()}  ",
         f"Partita: {meta['started']}  ",
         f"Regola: N = {params['N']} scelti, controllo ogni B = {params['B']} effettivi (dal secondo), tetto M = "
         f"{params['M']}, stop se f < {meta['starts'][-1]['stop_f']}  ",
         f"Chunk della fase in volo: {mine} ({mine * cores_per_chunk} core)  ",
         f"Chunk in volo in totale (due fasi): {total} su {total_max}  ",
         f"Chunk in volo per account: {per_account}  ",
         f"Simulazioni fatte: {sims}; in media circa {sims / hours:.0f} all'ora dall'inizio  ",
         f"Unita': {len(sets)}; ferme per f {n_f}, al tetto {n_cap}, prese tutte {n_all}, a mano {n_man}, "
         f"estrazione esaurita {n_ex}, in corso {len(sets) - n_f - n_cap - n_all - n_man - n_ex}  ",
         f"Stop globale: {'si' if os.path.exists(os.path.join(root, 'STOP')) else 'no'}  ",
         f"Stop selettivo: {', '.join(stops) if stops else 'nessuno'}  ", ""]
    for fam in fams:
        fs = [s for s in sets.values() if s.family == fam]
        last = {s.unit: (s.history() or [None])[-1] for s in fs}
        tot = {k: sum((r or {}).get(k, 0) for r in last.values())
               for k in ("drawn", "complete", "removed", "discarded", "cap_reached")}
        L += [f"## {fam}",
              f"- {len(fs)} unita': candidati estratti {tot['drawn']}, effettivi {tot['complete']}, tolti dal filtro "
              f"zeri {tot['removed']}, scartati per fallimento {tot['discarded']}, arrivati a 15 repliche "
              f"{tot['cap_reached']}", "",
              f"| {label} | estratti | effettivi | tolti | scartati | 15 rip. | verso il controllo | controlli (f) "
              "| r | cover | stato |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in fs:
            r = last[s.unit]
            if s.stopped:
                state = {"f": "ferma per f", "cap": "ferma al tetto", "take_all": "presa tutta"}[s.stopped["reason"]]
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
                L.append(f"| {s.unit} | 0 | 0 | 0 | 0 | 0 | 0 / {2 * params['B']} | – | – | – | {state} |")
                continue
            eff = r.get("effective_in_prefix", 0)
            nxt = "–" if s.stopped else f"{eff} / {min(params['M'], (max(2, eff // params['B'] + 1)) * params['B'])}"
            L.append(f"| {s.unit} | {r['drawn']} | {r['complete']} | {r['removed']} | {r['discarded']} | "
                     f"{r['cap_reached']} | {nxt} | {fs_txt} | {rr_} | {cv} | {state} |")
        L.append("")
    tmp = os.path.join(root, "STATUS.md.tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, os.path.join(root, "STATUS.md"))


def run_info(tar_path):
    """run.json of the archive of a chunk (written by selection_pool_job.sh at every exit), or None."""
    import tarfile
    try:
        with tarfile.open(tar_path) as t:
            f = t.extractfile(RUN_FILE)
            return json.load(f) if f is not None else None
    except (KeyError, OSError, ValueError, tarfile.TarError):
        return None


def timing_entry(job, account, fetched, run, summary, sims_delta):
    """Voce "timing" di un run scaricato (change level2-bigger-chunks, design D4).
    reason: done / walltime / exit from run.json; nothing_fetched if nothing came back or if
    the archive is from a previous run (different job); unknown if run.json is missing."""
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


# --------------------------------------------------------------------------- the phase

class SimulationRequested(RuntimeError):
    """Mode --no-simulation: a simulation would be needed."""


def _finish(cfg, phase, sets, params, stop_f, log, write_reports=True):
    """All units stopped: parents.json (interface) and cross-branch report, then done.json."""
    root = cfg.root_of(phase)
    if phase == "interface":
        if not os.path.isfile(os.path.join(root, PARENTS_FILE)):
            parents = write_parents(cfg, sets, params, stop_f)
            log(f"[interface] {len(parents)} parents -> {os.path.join(root, PARENTS_FILE)}")
        if write_reports and not os.path.isfile(os.path.join(root, "cross_branch_report.json")):
            cross_branch_report(cfg, phase, sets)
    stops = {s.unit: s.stopped["reason"] for s in sets.values()}
    _write_json(os.path.join(root, DONE_FILE), {
        "time": _now(), "phase": phase, "units": len(sets),
        "stopped": {r: sum(1 for v in stops.values() if v == r) for r in sorted(set(stops.values()))},
        "kept": sum(len(_read_json(s.kept_path)["kept"]) for s in sets.values())})
    log(f"[{phase}] every unit has stopped: {DONE_FILE} written")


def run_phase(cfg, phase, remote=None, no_simulation=False, poll_interval=30, max_no_progress=2, log=print,
              sleep=time.sleep, max_polls=None, preflight=None):
    """Runs the phase. Exits when every unit is stopped (rule, cap, taken whole, by hand or exhausted)
    and nothing is in flight, or after STOP. max_polls (for tests): exits after that many rounds.
    remote: a single remote (default account) or name -> {"remote", "cap"} with the default
    first (make_remotes). With no_simulation no remote: see mode --no-simulation."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    root = cfg.root_of(phase)
    lock_roots = [cfg.root_of(p) for p in PHASES]
    params = phase_params(cfg, phase)
    stop_f = float(cfg["SELECTION_STOP_F"])
    base_seed, base_draws = int(cfg["SELECTION_RANDOM_BASELINE_SEED"]), int(cfg["SELECTION_RANDOM_BASELINE_DRAWS"])
    settings = phase_settings(cfg, phase)
    set_cfg_ = set_cfg(cfg, phase)
    # the released protocols file must be the one of PROTOCOL_SEED: fail immediately, before any
    # chunk (the worker would refuse it anyway, but only on the HPC)
    import replicate_rule as rr
    from simulation_model_protocol import load_protocol_set
    load_protocol_set(set_cfg_["protocols_file"], set_cfg_["protocol_seed"], rr.N_PROTOCOLS)
    units = phase_units(cfg, phase)
    fams = [f for f, _ in units]
    sets = {}
    for fam, us in units:
        for u in us:
            sets[u] = UnitSet(cfg, phase, u, fam, root)
    for s in sets.values():
        s.check_registry()
    log(f"[{phase}] {len(sets)} units")

    def all_stopped():
        return all(s.stopped is not None and os.path.isfile(s.kept_path) for s in sets.values())

    def nothing_open():
        return all(c["complete"] and c["job"] is None for s in sets.values() for c in s.chunks.values())

    # check only: every unit already stopped and nothing in flight -> no file touched except done.json
    if all_stopped() and nothing_open():
        log(f"[{phase}] check only: every unit already stopped")
        _finish(cfg, phase, sets, params, stop_f, log, write_reports=False)
        return sets

    if no_simulation:
        busy = [n for s in sets.values() for n, c in s.chunks.items() if c["job"] is not None or not c["complete"]]
        if busy:
            raise SimulationRequested(f"[{phase}] --no-simulation: chunks not complete or in flight: {busy[:5]}")
        for s in sets.values():
            if s.stopped is None and s.chunks:
                s.record(None, params, stop_f, base_seed, base_draws)
        not_stopped = [s.unit for s in sets.values() if s.stopped is None]
        if not_stopped:
            raise SimulationRequested(f"[{phase}] --no-simulation: units that would need more simulations: "
                                      f"{not_stopped}")
        _finish(cfg, phase, sets, params, stop_f, log)
        return sets

    os.makedirs(root, exist_ok=True)
    default = default_account_name(cfg)
    accounts = dict(remote) if isinstance(remote, dict) else {default: {"remote": remote, "cap": settings["max_chunks"]}}
    if next(iter(accounts)) != default:
        raise ValueError(f"[{phase}] the first account must be the default one ({default}), got {list(accounts)}")
    caps = {a: int(v["cap"]) for a, v in accounts.items()}

    def account_of(c):
        return c.get("account", default)

    def remote_of(c):
        return accounts[account_of(c)]["remote"]

    unknown = [(name, account_of(c)) for s in sets.values() for name, c in s.chunks.items()
               if account_of(c) not in accounts]
    if unknown:
        raise RuntimeError(f"[{phase}] chunks on accounts that are not configured: {unknown[:5]} -- add the "
                           f"account back ({phase.upper()}.extra_accounts, max_chunks 0 to drain it) before resuming")
    for key in ("chunk_size_by_family", "time_limit_by_family"):
        bad = sorted(set(settings[key]) - set(fams))
        if bad:
            raise ValueError(f"{phase.upper()}.{key}: {bad} are not base models of the phase ({fams})")
    bad = sorted(set(settings["family_priority"]) - set(fams))
    if bad:
        raise ValueError(f"{phase.upper()}.family_priority: {bad} are not base models of the phase ({fams})")
    if preflight is not None:
        preflight(accounts, default)
    log(f"[{phase}] accounts: " + ", ".join(f"{a} (cap {cap})" for a, cap in caps.items()))
    cores = 32
    meta_path = os.path.join(root, "campaign.json")
    meta = _read_json(meta_path) or {"started": _now(), "started_epoch": time.time()}
    meta.setdefault("starts", []).append({"time": _now(), "phase": phase, "params": params, "stop_f": stop_f,
                                          "settings": settings, "accounts": caps, "rule": set_cfg_["rule"],
                                          "zero_fraction": set_cfg_["zero_fraction"], "sectors": set_cfg_["sectors"]})
    _write_json(meta_path, meta)

    # resume: the checks are redone from the data on disk (a unit can stop without new chunks)
    for s in sets.values():
        if s.stopped is None and s.chunks and not any(c["job"] is not None for c in s.chunks.values()):
            s.record(None, params, stop_f, base_seed, base_draws)

    priority, max_open = settings["family_priority"], settings["max_open_per_unit"]
    rank = {f: i for i, f in enumerate(priority)}
    fam_units = {f: us for f, us in units}

    def eligible(s, stops):
        """Without open chunks: yes. With open chunks (change level2-fill-slots-fast-first, design D3):
        only below the per-unit maximum and if the candidates already assigned are not enough, according
        to the yield, to reach the next check."""
        if s.stopped or s.exhausted or s.unit in stops or s.family in stops:
            return False
        n_open = s.open_count()
        if n_open == 0:
            return True
        if n_open >= max_open:
            return False
        expected, target = s.expectation(params)
        return expected < target

    def next_eligible(stops):
        """Turns taken from disk: first the units without open chunks; without priority then the unit
        with fewer chunks, the position in the family, the order of the family; with priority the rank."""
        best = None
        for fi, fam in enumerate(fams):
            r = rank.get(fam, len(priority) + fi)
            for pos, u in enumerate(fam_units[fam]):
                s = sets[u]
                if eligible(s, stops):
                    n_open = s.open_count()
                    key = (n_open, r, len(s.chunks), pos) if priority else (n_open, len(s.chunks), pos, fi)
                    if best is None or key < best[0]:
                        best = (key, s)
        return best[1] if best else None

    status = lambda: write_status(root, phase, fams, sets, meta, cores, caps, params, default, lock_roots)
    status()
    polls = 0
    while True:
        stop = os.path.exists(os.path.join(root, "STOP"))
        stops = set(read_name_list(os.path.join(root, "stop_list")))
        if not stop:
            with slots_lock(cfg.lock_dir()):
                free = {a: cap - open_chunks_on_disk(lock_roots, a, default) for a, cap in caps.items()}
                while True:
                    acc = max(free, key=free.get)       # most free slots; on a tie the config order
                    if free[acc] <= 0:
                        break
                    s = next_eligible(stops)
                    if s is None:
                        break
                    n_open = s.open_count()
                    expected, target = s.expectation(params)
                    size = settings["chunk_size_by_family"].get(s.family, settings["chunk_size"])
                    name = s.open_chunk(size, set_cfg_, settings, log=log, account=acc)
                    if name is None:
                        status()
                        continue
                    s.chunks[name].update({"open_at_open": n_open, "expected_at_open": round(expected, 3),
                                           "target_at_open": target})
                    s.save()
                    free[acc] -= 1
                    log(f"[{phase}] opened {name} ({len(s.chunks[name]['ids'])} candidates, account {acc}"
                        + (f", {n_open + 1} open, expected {expected:.0f}/{target}" if n_open else "") + ")")
        for s in sets.values():
            for name, c in s.chunks.items():
                if c["job"] is None and not c["complete"]:
                    rem = remote_of(c)
                    if not c["shipped"]:
                        rem.ship(os.path.join(s.sim, "chunks", name, "payload"), name)
                        c["shipped"] = True
                    limit = settings["time_limit_by_family"].get(s.family) or getattr(rem, "time_limit", None)
                    c["job"] = rem.submit(name, time_limit=limit)
                    c["submissions"] += 1
                    c["submitted_at"] = time.time()
                    c["time_limit"] = limit
                    s.save()
                    log(f"[{phase}] submitted {name} (submission {c['submissions']}, job {c['job']}, "
                        f"limit {limit}, account {account_of(c)})")
        in_flight = any(c["job"] is not None for s in sets.values() for c in s.chunks.values())
        if not in_flight:
            if stop:
                status()
                log(f"[{phase}] stopped (STOP)")
                return sets
            stops_now = set(read_name_list(os.path.join(root, "stop_list")))
            if all(s.stopped or s.exhausted or s.unit in stops_now or s.family in stops_now for s in sets.values()):
                status()
                meta["finished"] = {"time": _now(), "stopped": {r: sum(1 for s in sets.values()
                                                                       if s.stopped and s.stopped["reason"] == r)
                                                                for r in ("f", "cap", "take_all")}}
                _write_json(meta_path, meta)
                if all_stopped():
                    _finish(cfg, phase, sets, params, stop_f, log)
                else:
                    log(f"[{phase}] finished without stopping every unit (exhausted or stopped by hand): "
                        f"{DONE_FILE} not written")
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
                tar = os.path.join(s.sim, "chunks", name, sh.CHUNK_TAR)
                job = c["job"]
                fetched = remote_of(c).fetch(name, tar)
                run = run_info(tar) if fetched else None
                summary = sh._merge_tar(tar, s.sim, c["ids"]) if fetched else None
                c["job"] = None
                sims_before = c.get("sims_seen", 0)
                sims, statuses = sh._chunk_progress(s.sim, c["ids"])
                progressed = sims > sims_before
                c["sims_seen"] = sims
                c["no_progress"] = 0 if progressed else c["no_progress"] + 1
                c["complete"] = all(st in FINISHED for st in statuses.values())
                c.setdefault("timing", []).append(timing_entry(job, account_of(c), fetched, run, summary,
                                                               sims - sims_before))
                s.save()
                log(f"[{phase}] {name}: {'fetched' if fetched else 'NOTHING FETCHED'}, simulations {sims}, "
                    f"complete={c['complete']}")
                if not c["complete"] and c["no_progress"] >= max_no_progress:
                    raise RuntimeError(f"[{phase}] chunk {name}: {c['no_progress']} submissions without progress "
                                       f"-- check the HPC (container, tools, paths) before resuming")
                was_stopped = s.stopped is not None
                rec = s.record(name, params, stop_f, base_seed, base_draws)
                fetched_any = True
                if "last_check" in rec:
                    lc = rec["last_check"]
                    log(f"[{phase}] {s.unit}: {rec['checks_done']} checks, last f {lc['n_far']}/{lc['n_batch']}, "
                        f"r {lc['r']:.3f}")
                if s.stopped and not was_stopped:
                    log(f"[{phase}] {s.unit}: STOPPED ({s.stopped['reason']}) at {s.stopped['n_effective']} effective")
        if fetched_any:
            status()
            _write_json(meta_path, meta)


# --------------------------------------------------------------------------- account HPC

def _account_manifest(remote, timeout=600):
    """Problems and sha256 of the files that decide the results, in the base folder of an HPC account:
    pool script, tools/ (without __pycache__), config_template/, container.sif."""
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
    """Before starting: the default account must have jobs/, results/, logs/, the selection script
    and the container; every additional account also the same sha256 as the default for
    script, tools/, config_template/ and container.sif."""
    ref_missing, ref = manifest(accounts[default]["remote"])
    if ref_missing or not ref:
        raise RuntimeError(f"preflight: default account {default}: missing {ref_missing or 'every file'} "
                           f"(deploy {accounts[default]['remote'].script} and tools/ first)")
    for name, a in accounts.items():
        if name == default:
            continue
        missing, got = manifest(a["remote"])
        if missing:
            raise RuntimeError(f"preflight: account {name}: missing {', '.join(missing)}")
        for path in sorted(set(ref) | set(got)):
            if ref.get(path) != got.get(path):
                what = ("missing" if path not in got else "extra" if path not in ref else "different sha256")
                raise RuntimeError(f"preflight: account {name}: {path} {what} (compared with {default})")
        log(f"preflight: account {name} ok ({len(got)} files identical to {default})")


# --------------------------------------------------------------------------- after the phases

def interface_assignment(cfg, out_path=None):
    """interface_assignment.jsonl (change release-interface-assignment): one line for each
    interface of parents.json, with the node of the source model of each role.

    The assignment is rebuilt from the seeded draw (draw_interfaces, prefix-stable,
    m = 1 + the highest index among the saved models). Before writing, every rebuilt generic model
    must be byte-for-byte identical to the .bnd/.cfg saved by the interface phase, for the
    kept interfaces and for all the candidates with saved models: at the first different file nothing is
    written and it exits with an error. The saved models are only read."""
    import tempfile
    iroot = cfg.root_of("interface")
    out_path = out_path or os.path.join(iroot, "interface_assignment.jsonl")
    parents = _read_json(os.path.join(iroot, PARENTS_FILE))["parents"]
    seed = int(cfg["INTERFACE_SEED"])
    by_family = {}
    for p in parents:
        by_family.setdefault(p["family"], []).append(int(p["interface"].rsplit("__I", 1)[1]))
    rows, mismatches, n_checked = [], [], 0
    # temporary folder on the shared disk, never in /tmp: TMPDIR if set, otherwise output/tests/
    tmp_parent = os.environ.get("TMPDIR") or os.path.join(os.path.dirname(iroot), "tests", "tmp")
    os.makedirs(tmp_parent, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix="interface_assignment_", dir=tmp_parent)
    try:
        for family in sorted(by_family):
            d = os.path.join(iroot, family)
            models = os.path.join(d, "models")
            saved = sorted({int(f[:-4].rsplit("__I", 1)[1]) for f in os.listdir(models) if f.endswith(".bnd")})
            missing = [i for i in by_family[family] if i not in saved]
            if missing:
                raise SystemExit(f"{family}: parents without saved interface models: {missing}")
            rec = cc.draw_interfaces(cc.load_reference(cfg.ref, family), family, saved[-1] + 1, cfg.k1, seed)
            cands = {c["draw_index"]: c for c in rec["candidates"]}
            take_all = (_read_json(os.path.join(d, "stopped.json")) or {}).get("reason") == "take_all"
            for i in saved:                                   # byte-for-byte check (read only)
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
                    # value of the released file (R3.3.a): stays as before
                    "parent_by": "take_all" if take_all else "phase1_batch_maxmin",
                })
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)       # temporary folder created above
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
          f"{n_checked} interface models rebuilt and identical byte for byte")


def _pool_is_ours(pool):
    """True if the pool folder can be rebuilt: empty, or written by this rule
    (mutation_counts.jsonl at the top and pool_index.json in every subfolder, nothing else)."""
    entries = os.listdir(pool)
    if not entries:
        return True
    if not os.path.isfile(os.path.join(pool, "mutation_counts.jsonl")):
        return False
    for e in entries:
        p = os.path.join(pool, e)
        if os.path.isdir(p):
            if not os.path.isfile(os.path.join(p, "pool_index.json")):
                return False
        elif e not in ("mutation_counts.jsonl", "interface_assignment.jsonl"):
            return False
    return True


def selected_pool(cfg):
    """Final pool: per family V0..V(K-1) in order (interface, mutant), pool_index.json,
    mutation_counts.jsonl and V<i>_mutations.json in the format of create_boolean_variants.py; cross-branch
    report of the mutation phase. The folder is rebuilt only if it is empty or written by this rule."""
    pool = cfg.path("selected_pool_dir")
    # before reading anything else (design D11): the folder is rebuilt only if it is ours
    if os.path.basename(os.path.normpath(pool)) != "selected_pool":
        raise SystemExit(f"[pool] selected_pool_dir must end in 'selected_pool', got {pool}: refusing to touch it")
    if os.path.exists(pool) and not _pool_is_ours(pool):
        raise SystemExit(f"[pool] {pool} exists and was not written by this rule: refusing to delete it")
    iroot, mroot = cfg.root_of("interface"), cfg.root_of("mutation")
    assignment = os.path.join(iroot, "interface_assignment.jsonl")
    with open(assignment) as f:
        assigned = {json.loads(line)["interface"] for line in f if line.strip()}
    interfaces = [u for _, us in phase_units(cfg, "mutation") for u in us]
    if set(interfaces) - assigned:
        raise SystemExit(f"[pool] interfaces missing from {assignment}: {sorted(set(interfaces) - assigned)}")
    if os.path.exists(pool):
        if not _pool_is_ours(pool):
            raise SystemExit(f"[pool] {pool} exists and was not written by this rule: refusing to delete it")
        shutil.rmtree(pool)
    os.makedirs(pool)
    by_family, members = {}, []
    for itf in sorted(interfaces):
        family = itf.split("__I")[0]
        d = os.path.join(mroot, itf)
        kept = sorted(_read_json(os.path.join(d, "kept.json"))["kept"])
        cands = {c["id"]: c for c in _read_json(os.path.join(d, "draw.json"))["candidates"]}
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
                state = _read_json(os.path.join(d, "sim", "state", mid + ".json"))
                counts = cand["mutation_counts"] if cand else {}
                with open(os.path.join(fdir, f"{v}_mutations.json"), "w") as f:
                    json.dump(counts, f, indent=2, sort_keys=True)
                    f.write("\n")
                mc.write(json.dumps({"family": family, "variant_id": v,
                                     "n_mutations": cand["n_mutations"] if cand else 0}) + "\n")
                index[v] = {"interface": itf, "mutant": mid, "mutant_draw_index": cand["draw_index"] if cand else None,
                            "replicates": state["replicates"]}
            cc.write_json(os.path.join(fdir, "pool_index.json"), index)
    shutil.copy(assignment, os.path.join(pool, "interface_assignment.jsonl"))
    rep, _ = sm.cross_branch_report(members)
    _write_json(os.path.join(mroot, "cross_branch_report.json"), rep)
    print(f"[pool] {sum(len(v) for v in by_family.values())} models in {pool}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "interface-assignment", "pool"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", choices=PHASES, help="phase to run (required for run)")
    ap.add_argument("--no-simulation", action="store_true",
                    help="no simulation: selection from the data on disk, error if one were needed")
    ap.add_argument("--output", default=None, help="interface-assignment: output file")
    a = ap.parse_args()
    cfg = Cfg(a.config)
    if a.command == "interface-assignment":
        interface_assignment(cfg, a.output)
        return 0
    if a.command == "pool":
        selected_pool(cfg)
        return 0
    if a.phase is None:
        ap.error("run needs --phase interface|mutation")
    if a.no_simulation:
        run_phase(cfg, a.phase, no_simulation=True)
        return 0
    # units already all stopped do not touch the HPC (check only): no ssh, no account
    probe = [UnitSet(cfg, a.phase, u, f, cfg.root_of(a.phase)) for f, us in phase_units(cfg, a.phase) for u in us]
    if all(s.stopped is not None and os.path.isfile(s.kept_path) for s in probe) and \
            all(c["complete"] and c["job"] is None for s in probe for c in s.chunks.values()):
        run_phase(cfg, a.phase)
        return 0
    accounts = make_remotes(cfg, a.phase)
    run_phase(cfg, a.phase, accounts, poll_interval=float(cfg["local_pool_poll_interval"]),
              preflight=preflight_accounts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
