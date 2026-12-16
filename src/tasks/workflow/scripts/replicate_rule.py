"""
replicate_rule.py
-----------------
Replicates of the level 1 clustering candidates (change
level1-campaign-hoad-capped, spec replicate-count). Standard library ONLY: it runs
on the HPC node with the system python3, where numpy is not guaranteed.

Notation (spec):
  N_{r,p,t}  live cells, replicate r, protocol p = 1..48, frame t = 0..36
  z_{r,p,t}  = ln((N_{r,p,t} + 1) / (N_{p,0} + 1)),  t = 1..36  -> 1728 valori
  S2_n       = (1/1728) sum_{p,t} (1/(n-1)) sum_r (z_{r,p,t} - zbar_{p,t})^2
  SE_n^2     = ((n-1)/n) sum_i (S2_(-i) - mean_i S2_(-i))^2      (jackknife)
  d_n        = z * SE_n / S2_n,  d_n = 0 if S2_n = 0
Rule of Hoad, Robinson and Davies (2007) with the jackknife error, in BLOCKS of 2
replicates (user decision of 2026-11-10): first check at 4 (with 2
the jackknife does not exist: each leave-one-out estimate would rest on a single
replicate); at the first n with d_n <= e, N = n is marked; confirmation with one block
(look-ahead 2): if d_{N+2} <= e it stops, otherwise it goes back to searching;
cap at 15 replicates (last block of 1): a candidate that reaches it stops with the flag
cap_reached and stays in the clustering. Before 54698d3 the rule was n0 = 10,
L = 5, no cap (change 2026-11-09-two-level-signature-clustering).
Zero filter: after the first block, if the mean of the 2 replicates has 0 live cells
in at least 70% of the 1728 cells, the candidate leaves (zero_signature).
"""

import hashlib
import math

N_PROTOCOLS = 48
N_FRAMES = 37                 # t = 0..36 (max_time 2160, save_interval 60)

# PhysiCell reads <random_seed type="int"> with pugixml as_int(), which above INT_MAX
# saturates at 2147483647 (BioFVM/pugixml.cpp:4411): with seeds up to 2^32 - 1 about
# half of the replicates of the 2026-11-07 run had the same seed. The seed
# must be in [0, SEED_MAX].
SEED_MAX = 2 ** 31 - 1


def replicate_seed(replicate_seed_base, candidate_id, r):
    """Seed of replicate r (1-based) of the candidate: fixed function, independent of the order.

    sha256 truncated to 32 bits and then to 31 (mask of the high bit): seeds that were already
    <= SEED_MAX do not change.
    """
    text = f"{replicate_seed_base}:{candidate_id}:{r}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) & SEED_MAX


def candidate_seeds(replicate_seed_base, candidate_id, n_replicates):
    """Seeds of replicates 1..n_replicates (the cap) of the candidate; error if two coincide (probability ~1e-9 per candidate)."""
    seeds = [replicate_seed(replicate_seed_base, candidate_id, r) for r in range(1, n_replicates + 1)]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{candidate_id}: replicate seeds not distinct: {seeds}")
    return seeds


def check_seed(seed):
    """Error if the seed is not in [0, SEED_MAX] (the simulator would saturate it without warning)."""
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) <= SEED_MAX:
        raise ValueError(f"random_seed {seed!r} outside [0, {SEED_MAX}]")
    return int(seed)


def signature(counts):
    """counts[p][t] live cells (48 x 37) -> z (1728 values), N_{p,0} = counts[p][0]."""
    if len(counts) != N_PROTOCOLS:
        raise ValueError(f"expected {N_PROTOCOLS} protocols, got {len(counts)}")
    z = []
    for p, row in enumerate(counts):
        if len(row) != N_FRAMES:
            raise ValueError(f"protocol {p}: expected {N_FRAMES} frames, got {len(row)}")
        den = row[0] + 1
        z.extend(math.log((row[t] + 1) / den) for t in range(1, N_FRAMES))
    return z


def noise_and_se(rows):
    """(S2_n, SE_n) for the z rows (n >= 3: the leave-one-out needs n - 1 >= 2)."""
    n = len(rows)
    if n < 3:
        raise ValueError("jackknife needs at least 3 replicates")
    c = len(rows[0])
    s1 = [0.0] * c
    s2 = [0.0] * c
    for row in rows:
        for j, v in enumerate(row):
            s1[j] += v
            s2[j] += v * v
    full = sum((s2[j] - s1[j] * s1[j] / n) / (n - 1) for j in range(c)) / c
    loo = []
    for row in rows:
        acc = 0.0
        for j, v in enumerate(row):
            b1 = s1[j] - v
            b2 = s2[j] - v * v
            acc += (b2 - b1 * b1 / (n - 1)) / (n - 2)
        loo.append(acc / c)
    mean_loo = sum(loo) / n
    se = math.sqrt((n - 1) / n * sum((x - mean_loo) ** 2 for x in loo))
    return full, se


class HoadRule:
    """Block rule with a cap. Can be persisted with to_dict/from_dict.

    It must be called with update(rows) only when replicates 1..next_n() are all
    complete. phase: "search" (looking for the first n with d_n <= e), "lookahead" (N
    marked, waiting for the confirmation block), "done".
    """

    def __init__(self, e=0.10, z=1.96, first_check=4, block=2, lookahead=2, cap=15):
        if first_check < 3:
            raise ValueError("first_check must be >= 3 (jackknife of S2)")
        if block < 1 or lookahead < 1 or cap < first_check:
            raise ValueError(f"invalid rule parameters block={block} lookahead={lookahead} cap={cap}")
        self.e, self.z = e, z
        self.first_check, self.block, self.lookahead, self.cap = first_check, block, lookahead, cap
        self.n = 0
        self.phase = "search"
        self.N = None
        self.cap_reached = False
        self.d = {}            # n -> d_n (only at the end of a block, n >= first_check)
        self.s2 = {}           # n -> S2_n

    def params(self):
        return {"e": self.e, "z": self.z, "first_check": self.first_check, "block": self.block,
                "lookahead": self.lookahead, "cap": self.cap}

    def next_n(self):
        """Number of replicates the next block reaches (0 if the rule has stopped)."""
        return 0 if self.phase == "done" else min(self.n + self.block, self.cap)

    def update(self, rows):
        """Called at the end of a block (len(rows) == next_n()). Returns True if another block is needed."""
        if self.phase == "done":
            raise RuntimeError("rule already stopped")
        n = len(rows)
        if n != self.next_n():
            raise ValueError(f"expected {self.next_n()} replicates at the end of the block, got {n}")
        self.n = n
        if n >= self.first_check:
            s2, se = noise_and_se(rows)
            self.s2[n] = s2
            self.d[n] = dn = 0.0 if s2 == 0 else self.z * se / s2
            if self.phase == "search":
                if dn <= self.e:
                    self.N, self.phase = n, "lookahead"
            elif dn > self.e:                                  # confirmation failed
                self.N, self.phase = None, "search"
            elif n - self.N >= self.lookahead:                 # confirmation succeeded
                self.phase = "done"
                return False
        if n >= self.cap:                                      # cap reached without confirmation
            self.phase, self.N, self.cap_reached = "done", None, True
            return False
        return True

    def to_dict(self):
        return dict(self.params(), n=self.n, phase=self.phase, N=self.N, cap_reached=self.cap_reached,
                    d={str(k): v for k, v in self.d.items()}, s2={str(k): v for k, v in self.s2.items()})

    @classmethod
    def from_dict(cls, data):
        rule = cls(data["e"], data["z"], data["first_check"], data["block"], data["lookahead"], data["cap"])
        rule.n, rule.phase, rule.N, rule.cap_reached = data["n"], data["phase"], data["N"], data["cap_reached"]
        rule.d = {int(k): v for k, v in data["d"].items()}
        rule.s2 = {int(k): v for k, v in data["s2"].items()}
        return rule


def run_rule(rows, **params):
    """Replays the rule on already known replicates (pilot). Returns the stopped rule, or None if the
    rows are not enough to reach a decision."""
    rule = HoadRule(**params)
    while rule.phase != "done":
        n = rule.next_n()
        if n > len(rows):
            return None
        rule.update(rows[:n])
    return rule


ZERO_FRACTION = 0.70


def zero_fraction(replicate_counts):
    """Fraction of the 1728 cells (p, t = 1..36) with 0 live cells in ALL the given replicates
    (that is, mean 0). replicate_counts: list of counts[p][t] matrices (48 x 37)."""
    zeros = 0
    for p in range(N_PROTOCOLS):
        for t in range(1, N_FRAMES):
            if all(c[p][t] == 0 for c in replicate_counts):
                zeros += 1
    return zeros / (N_PROTOCOLS * (N_FRAMES - 1))


# ---------------------------------------------------------------------------
# Outcome of a simulation (spec replicate-count, "A candidate with any failed
# simulation is discarded"). We look at the RAW output and at the counts file
# written by PhysiCell (output/live_counts.txt, switch write_live_counts),
# without postprocess.py: postprocess fills the missing frames by repeating the last one,
# so from the post_json a simulation stopped early would look complete.
#
#   environment  the binary did not start (no "Using config file", the
#                first line PhysiCell prints: PhysiCell_settings.cpp:86),
#                or the post-processing did not produce the file: it is rerun,
#                it does not count as a failure of the model
#   failed       cell_cap (main.cpp: above MAX_ALIVE_CELLS it leaves the loop and
#                prints the warning), error (exit code != 0),
#                early_termination (fewer frames than expected, without the extinction
#                marker or with an inconsistent counts file)
#   ok           37 frames, or stopped by the extinction marker
#                (switch stop_on_extinction, change
#                clustering-live-counts-early-stop) with the last frame at 0 live:
#                the missing frames are 0, exactly (from 0 live there is no return)
# ---------------------------------------------------------------------------

import os as _os
import re as _re

STARTED_MARKER = "Using config file"
CELL_CAP_MARKER = "The number of live cells exceeds the maximum allowed"
EXTINCTION_MARKER = "PhysiBench: no live cells at t="     # main.cpp, stop_on_extinction
LIVE_COUNTS_FILE = "live_counts.txt"                        # main.cpp, write_live_counts
_FRAME_FILE = _re.compile(r"^output\d{8}\.xml$")


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def count_raw_frames(output_dir):
    try:
        return sum(1 for f in _os.listdir(output_dir) if _FRAME_FILE.match(f))
    except OSError:
        return 0


def _stdout(job_dir):
    return _read(_os.path.join(job_dir, "container_stdout.log")) + \
        _read(_os.path.join(job_dir, "native_stdout.log"))


def read_live_counts(output_dir):
    """Live counts per frame from output/live_counts.txt ("index time live" per line).

    Raises ValueError if the file is missing, if a line is not readable or if the
    indices do not run from 0 without gaps."""
    path = _os.path.join(output_dir, LIVE_COUNTS_FILE)
    try:
        with open(path) as f:
            lines = [ln.split() for ln in f if ln.strip()]
    except OSError as e:
        raise ValueError(f"{path}: {e}")
    counts = []
    for k, parts in enumerate(lines):
        if len(parts) != 3:
            raise ValueError(f"{path}: line {k + 1} has {len(parts)} fields, expected 3")
        index, live = int(parts[0]), int(parts[2])
        if index != k:
            raise ValueError(f"{path}: line {k + 1} has frame index {index}, expected {k}")
        if live < 0:
            raise ValueError(f"{path}: frame {k} has a negative count")
        counts.append(live)
    return counts


def live_counts(job_dir, expected_frames=N_FRAMES):
    """Live cells per frame (expected_frames values) of a simulation classified ok.

    Fills the frames after extinction with 0: only if the marker is present and the last
    saved frame has 0 live. The file must have one line for every frame on disk."""
    output_dir = _os.path.join(job_dir, "output")
    counts = read_live_counts(output_dir)
    frames = count_raw_frames(output_dir)
    if len(counts) != frames:
        raise ValueError(f"{output_dir}: {len(counts)} live counts for {frames} frames")
    if len(counts) == expected_frames:
        return counts
    if 0 < len(counts) < expected_frames and counts[-1] == 0 and EXTINCTION_MARKER in _stdout(job_dir):
        return counts + [0] * (expected_frames - len(counts))
    raise ValueError(f"{output_dir}: {len(counts)} frames, expected {expected_frames}, and no valid extinction stop")


def classify_simulation(job_dir, exit_code, expected_frames=N_FRAMES):
    """(outcome, reason) of a simulation just run in job_dir."""
    stdout = _stdout(job_dir)
    if STARTED_MARKER not in stdout:
        return "environment", "simulator_not_started"
    if CELL_CAP_MARKER in stdout:
        return "failed", "cell_cap"
    if exit_code != 0:
        return "failed", "error"
    frames = count_raw_frames(_os.path.join(job_dir, "output"))
    if frames < expected_frames:
        if EXTINCTION_MARKER in stdout:
            try:
                live_counts(job_dir, expected_frames)
                return "ok", None
            except ValueError:
                pass
        return "failed", "early_termination"
    return "ok", None


def alive_counts_from_post_json(post_json_dir, expected_frames=N_FRAMES):
    """'alive' cells per frame from the cell_data_*.json.gz of postprocess.py (stdlib: gzip + json)."""
    import gzip
    import json
    files = [f for f in _os.listdir(post_json_dir) if f.startswith("cell_data_") and f.endswith(".json.gz")]
    if len(files) != 1:
        raise ValueError(f"{post_json_dir}: expected one cell_data_*.json.gz, found {files}")
    with gzip.open(_os.path.join(post_json_dir, files[0]), "rt", encoding="utf-8") as f:
        frames = json.load(f)
    keys = sorted(frames, key=float)
    counts = [sum(1 for ph in frames[k]["current_phase"] if ph == "alive") for k in keys]
    if len(counts) != expected_frames:
        raise ValueError(f"{post_json_dir}: {len(counts)} frames, expected {expected_frames}")
    return counts
