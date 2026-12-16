"""
pool_accounts.py
----------------
HPC accounts for offline and extraction (change two-hpc-accounts-offline). Runs ONLY on
the client: the node does not import it, so tools/ on the HPC does not change.

Generic with respect to the phase: it receives a block of accounts (OFFLINE_HPC or
EXTRACTION_HPC of the config, design D1) and serves it. It contains:
- the validation of the block (same rule as SELECTION.extra_accounts);
- PoolAccount: the remote operations on one account (copy of the payload, sbatch from
  the base folder, marker, squeue, copy back, cleanup, list of the cell_data);
- the records of the submissions on disk, chunk_logs/<attempt>/submitted.json (D3):
  written after sbatch, closed after the merge, picked up again by a restarted client and
  counted for the caps of each account;
- the check at start (D5): same folders and same sha256 on every account.

ssh and scp always with BatchMode=yes (user rule) plus the usual multiplexing: the
ControlPath contains the remote user, so every account has its own connection.
"""
import json
import os
import re
import subprocess
import time
from typing import Callable, Dict, List, Optional

import local_pool_backend as lpb

SSH_ENV_PREFIX = ["env", "-u", "LD_LIBRARY_PATH"]
SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=60",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=/tmp/ssh-%r@%h:%p",
    "-o", "ControlPersist=10m",
]
SUBMITTED = "submitted.json"
CONTAINER = "container.sif"
RETRY_SECONDS = 60          # wait between two attempts of a failed scp/sbatch


# --------------------------------------------------------------------------- config block

def _cap(value, where):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: max_chunks must be an integer >= 0, got {value!r}")
    return value


def parse_accounts(block, where="accounts"):
    """OFFLINE_HPC / EXTRACTION_HPC block plus remote_url of the default account
    (added by the Snakemake rule) -> list of PoolAccount, default first.

    block = {"remote_url": ..., "remote_base": ..., "max_chunks": ...,
             "extra_accounts": [{"name", "remote_url", "remote_base", "max_chunks"}, ...]}
    """
    if isinstance(block, str):
        block = json.loads(block)
    if not isinstance(block, dict):
        raise ValueError(f"{where}: expected a mapping, got {block!r}")
    for k in ("remote_url", "remote_base", "max_chunks"):
        if block.get(k) in (None, ""):
            raise ValueError(f"{where}: missing {k}")
    url = str(block["remote_url"])
    default = url.split("@")[0]
    accounts = [PoolAccount(default, url, str(block["remote_base"]),
                            _cap(block["max_chunks"], f"{where} ({default})"))]
    entries = block.get("extra_accounts") or []
    if not isinstance(entries, list):
        raise ValueError(f"{where}.extra_accounts must be a list of accounts")
    seen = {default}
    for i, e in enumerate(entries):
        w = f"{where}.extra_accounts[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"{w}: expected a mapping, got {e!r}")
        for k in ("name", "remote_url", "remote_base", "max_chunks"):
            if e.get(k) in (None, ""):
                raise ValueError(f"{w}: missing {k}")
        name = str(e["name"])
        cap = _cap(e["max_chunks"], f"{w} ({name})")
        if name in seen:
            raise ValueError(f"{w} ({name}): name already used (the default account is {default!r})")
        seen.add(name)
        accounts.append(PoolAccount(name, str(e["remote_url"]), str(e["remote_base"]), cap))
    return accounts


# --------------------------------------------------------------------------- one account

class PoolAccount:
    """An HPC account with its base folder: <base>/jobs, <base>/results, <base>/logs."""

    def __init__(self, name, url, base, cap):
        self.name, self.url, self.cap = name, url, cap
        self.base = base.rstrip("/")
        self.jobs = f"{self.base}/jobs"
        self.results = f"{self.base}/results"
        self.logs = f"{self.base}/logs"
        self.retry_seconds = RETRY_SECONDS

    def __repr__(self):
        return f"PoolAccount({self.name}, {self.url}:{self.base}, cap {self.cap})"

    # -- transport
    def ssh(self, cmd, timeout=60):
        """CompletedProcess (stdout+stderr in stdout as text). Network exceptions are propagated."""
        return subprocess.run(SSH_ENV_PREFIX + ["ssh"] + SSH_OPTS + [self.url, cmd],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)

    def scp_from(self, remote_path, local_path, recursive=False):
        """Copy from the account; exit code of scp (silent errors: it is best-effort)."""
        cmd = SSH_ENV_PREFIX + ["scp"] + SSH_OPTS + (["-r"] if recursive else []) + \
            [f"{self.url}:{remote_path}", local_path]
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode

    # -- operations on an attempt
    def ship(self, local_dir, attempt):
        """Payload of the attempt in <base>/jobs/<attempt>; retry until it succeeds."""
        while True:
            rc = subprocess.run(SSH_ENV_PREFIX + ["scp"] + SSH_OPTS +
                                ["-r", local_dir, f"{self.url}:{self.jobs}/{attempt}"]).returncode
            if rc == 0:
                return
            print(f"⚠️ [{self.name}] scp failed for {attempt} (exit={rc}). Retry in {self.retry_seconds}s...")
            time.sleep(self.retry_seconds)

    def submit(self, script, attempt, time_limit=None, signal_margin=None):
        """sbatch from the base folder (D4): the script, its relative paths and the Slurm logs
        are there, whatever folder the remote shell starts from. Slurm job id or None.
        time_limit ("HH:MM:SS"): passed as --time, overrides the #SBATCH --time of the script
        (per-chunk limit of the offline, user decision of 2026-12-03).
        signal_margin (seconds): passed as --signal=B:TERM@<s>, overrides the #SBATCH --signal
        of the script (walltime warning, change offline-gastric-time-limit)."""
        opt = f"--time={time_limit} " if time_limit else ""
        if signal_margin:
            opt += f"--signal=B:TERM@{int(signal_margin)} "
        while True:
            try:
                p = self.ssh(f"cd {self.base} && sbatch {opt}{script} {attempt}", timeout=120)
                if p.returncode == 0:
                    print(p.stdout.strip())
                    m = re.search(r"Submitted batch job (\d+)", p.stdout)
                    return m.group(1) if m else None
                err = f"exit {p.returncode}: {p.stdout.strip()[-300:]}"
            except (subprocess.SubprocessError, OSError) as e:
                err = str(e)
            print(f"⚠️ [{self.name}] sbatch failed for {attempt} ({err}). Retry in {self.retry_seconds}s...")
            time.sleep(self.retry_seconds)

    def status(self, attempt):
        """OK / ERR from the marker in <base>/results/<attempt>; NONE if missing or if ssh does not answer."""
        r = f"{self.results}/{attempt}"
        cmd = (f"if [ -f {r}/finished.ok ]; then echo OK; elif [ -f {r}/finished.err ]; then echo ERR; "
               f"else echo NONE; fi")
        try:
            p = self.ssh(cmd, timeout=20)
            lines = p.stdout.strip().splitlines()
            return lines[-1].strip() if p.returncode == 0 and lines else "NONE"
        except (subprocess.SubprocessError, OSError):
            return "NONE"

    def alive(self, job_id):
        """True if queued, False if gone, None if squeue does not answer (None is not False:
        resubmitting a live chunk would double the work). The list of the user's own jobs is
        requested, not the single id: squeue -j exits with 1 both for a finished job and for
        a momentary error (measured on Legion on 2026-11-10)."""
        if job_id is None:
            return None
        try:
            p = subprocess.run(SSH_ENV_PREFIX + ["ssh"] + SSH_OPTS + [self.url, 'squeue -h -u "$USER" -o %i'],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=20)
        except (subprocess.SubprocessError, OSError):
            return None
        if p.returncode != 0:
            return None
        return str(job_id).strip() in {line.strip() for line in p.stdout.splitlines()}

    def attempt_dirs(self, attempt):
        """The two remote folders of an attempt: payload and results."""
        return [f"{self.jobs}/{attempt}", f"{self.results}/{attempt}"]

    def list_cell_jobs(self, attempt):
        """Jobs with a cell_data still on the HPC (a single call), None if it fails."""
        cmd = lpb.remote_cell_jobs_command([f"{self.results}/{attempt}/jobs", f"{self.jobs}/{attempt}/jobs"])
        try:
            p = subprocess.run(SSH_ENV_PREFIX + ["ssh"] + SSH_OPTS + [self.url, cmd],
                               capture_output=True, text=True, timeout=600)
        except (subprocess.SubprocessError, OSError):
            return None
        return lpb.parse_remote_cell_jobs(p.returncode, p.stdout)

    def remove(self, attempt):
        """rm -rf of the two remote folders of the attempt."""
        try:
            self.ssh("rm -rf " + " ".join(self.attempt_dirs(attempt)) + " 2>/dev/null", timeout=600)
        except (subprocess.SubprocessError, OSError) as e:
            print(f"⚠️ [{self.name}] cleanup of {attempt} failed ({e}): directories left on the HPC")

    # -- check at start
    def manifest(self, script, timeout=900):
        """(missing, base of the script, sha256 per file) of the base folder (D5). The base=
        line is left out of the hash of the script: it differs per account by construction."""
        cmd = (f"cd {self.base} || {{ echo MISSING base directory; echo __physibench_manifest_end__; exit 0; }}; "
               f"for d in jobs results logs tools config_template; do test -d $d || echo MISSING $d; done; "
               f"for f in {script} {CONTAINER}; do test -f $f || echo MISSING $f; done; "
               f"test -f {script} && echo BASELINE $(grep -m1 '^base=' {script}); "
               f"test -f {script} && echo SCRIPTHASH $(grep -v '^base=' {script} | sha256sum | cut -c1-64); "
               f"find tools config_template -path '*/__pycache__' -prune -o -type f -print0 2>/dev/null "
               f"| LC_ALL=C sort -z | xargs -0 -r sha256sum; "
               f"test -f {CONTAINER} && sha256sum {CONTAINER}; echo __physibench_manifest_end__")
        p = self.ssh(cmd, timeout=timeout)
        if "__physibench_manifest_end__" not in p.stdout:
            raise RuntimeError(f"preflight: account {self.name}: no answer from {self.url} "
                               f"(exit {p.returncode}: {p.stdout.strip()[-300:]})")
        missing, base_line, hashes = [], None, {}
        for line in p.stdout.splitlines():
            if line.startswith("MISSING "):
                missing.append(line.split(" ", 1)[1])
            elif line.startswith("BASELINE "):
                base_line = line.split(" ", 1)[1].strip()
            elif line.startswith("SCRIPTHASH "):
                hashes[f"{script} (without base=)"] = line.split(" ", 1)[1].strip()
            elif len(line) > 66 and line[64:66] == "  ":
                hashes[line[66:]] = line[:64]
        return missing, base_line, hashes


# --------------------------------------------------------------------------- account choice

def choose_account(accounts, open_counts):
    """Account with the most free slots (cap minus open attempts), on a tie the order of the
    config; None if none has room (D2)."""
    best = None
    for a in accounts:
        free = a.cap - open_counts.get(a.name, 0)
        if free > 0 and (best is None or free > best[0]):
            best = (free, a)
    return best[1] if best else None


# --------------------------------------------------------------------------- records on disk

def _write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def write_submission(records_root, attempt, record):
    """chunk_logs/<attempt>/submitted.json, written after sbatch (D3)."""
    d = os.path.join(records_root, attempt)
    os.makedirs(d, exist_ok=True)
    rec = dict(record)
    rec["attempt"] = attempt
    _write_json_atomic(os.path.join(d, SUBMITTED), rec)
    return rec


def close_submission(records_root, attempt, reason):
    """Close the record after the merge: fetched_at and reason. The file is never deleted."""
    path = os.path.join(records_root, attempt, SUBMITTED)
    with open(path) as f:
        rec = json.load(f)
    rec["fetched_at"] = time.time()
    rec["fetch_reason"] = reason
    _write_json_atomic(path, rec)


def read_submissions(records_root):
    """All records (open and closed), in submission order."""
    out = []
    if not os.path.isdir(records_root):
        return out
    for name in sorted(os.listdir(records_root)):
        path = os.path.join(records_root, name, SUBMITTED)
        if os.path.isfile(path):
            with open(path) as f:
                out.append(json.load(f))
    return sorted(out, key=lambda r: (r.get("submitted_at", 0), r["attempt"]))


def open_submissions(records_root, belongs: Optional[Callable[[dict], bool]] = None):
    """Records without fetched_at, filtered with belongs(record) (the plan of this client)."""
    return [r for r in read_submissions(records_root)
            if "fetched_at" not in r and (belongs is None or belongs(r))]


def open_counts(records_root):
    """Open attempts per account, from all records of the phase (caps, D3)."""
    counts: Dict[str, int] = {}
    for r in open_submissions(records_root):
        counts[r["account"]] = counts.get(r["account"], 0) + 1
    return counts


def check_open_accounts(records_root, accounts):
    """An open record on an account that is not configured stops the client (D3): removing an
    account with attempts in flight would lose them silently."""
    names = {a.name for a in accounts}
    bad = [(r["attempt"], r["account"]) for r in open_submissions(records_root) if r["account"] not in names]
    if bad:
        raise RuntimeError(
            f"attempts in flight on accounts that are not configured: {bad[:5]} -- add the account back "
            f"(max_chunks 0 to drain it) before resuming")


# --------------------------------------------------------------------------- check at start

def preflight_pool_accounts(accounts, script, log=print, manifest=None):
    """Before any submission (D5): on every account folders and files present and the base=
    line of the script equal to its base; on the additional accounts sha256 equal to the
    default for script (without base=), tools/, config_template/ and container.sif."""
    manifest = manifest or (lambda a: a.manifest(script))
    ref = None
    for a in accounts:
        t0 = time.time()
        missing, base_line, hashes = manifest(a)
        if missing:
            raise RuntimeError(f"preflight: account {a.name} ({a.base}): missing {', '.join(missing)}")
        got_base = (base_line or "").split("=", 1)[-1].split("#")[0].strip().strip('"').strip("'").rstrip("/")
        if got_base != a.base:
            raise RuntimeError(f"preflight: account {a.name}: {script} has base={got_base!r}, "
                               f"expected {a.base!r}")
        if ref is None:
            ref = (a.name, hashes)
        else:
            for path in sorted(set(ref[1]) | set(hashes)):
                if ref[1].get(path) != hashes.get(path):
                    what = ("missing" if path not in hashes else "extra" if path not in ref[1]
                            else "different sha256")
                    raise RuntimeError(f"preflight: account {a.name}: {path} {what} (compared with {ref[0]})")
        log(f"preflight: account {a.name} ok ({len(hashes)} files"
            + ("" if a is accounts[0] else f" identical to {ref[0]}") + f", {time.time() - t0:.0f} s)")
