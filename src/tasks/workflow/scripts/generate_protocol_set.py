"""Regenerate the released online protocol set from PROTOCOL_SEED, and check it.

The 48 online evaluation protocols (data/boolean_models/online_protocols.json)
were drawn once, on 2026-11-06, by the base-pool and mutation stages of the
submitted pipeline: random.seed(PROTOCOL_SEED), then Protocols.get_random()
once per protocol, in order, then written with save_protocol_set(). Those
stages were later removed; this script is that drawing step on its own.

The old stages also ran each protocol once in the simulator and redrew the
ones that failed (test_and_fix_test_protocols). That step is not repeated
here: it replaced no protocol of the released set (this script reproduces the
released file byte for byte without it), and running it again would tie the
set to the simulator build, which the released file exists to avoid.

The global `random` module is seeded on purpose: Protocols.get_random() and
the per-protocol seed of the initial positions draw from it, so any other
generator would give a different set.

Usage (from src/tasks):
  python workflow/scripts/generate_protocol_set.py --seed 41 --out <file>
  python workflow/scripts/generate_protocol_set.py --seed 41 --out <file> \\
      --check ../../data/boolean_models/online_protocols.json --report <json>

The released file is overwritten only if it is given as --out.
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import replicate_rule as rr  # noqa: E402
from simulation_model_protocol import Protocols, save_protocol_set  # noqa: E402


def generate(seed, n):
    """The protocol set drawn from seed: n protocols, in drawing order."""
    random.seed(seed)
    return [Protocols.get_random() for _ in range(n)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def first_difference(regenerated, released):
    """Where two protocol files differ: a top-level key, or a protocol index and field."""
    if set(regenerated) != set(released):
        return f"top-level keys differ: {sorted(set(regenerated) ^ set(released))}"
    for key in sorted(regenerated):
        if key == "protocols":
            continue
        if regenerated[key] != released[key]:
            return f"{key}: regenerated {regenerated[key]!r}, released {released[key]!r}"
    a, b = regenerated["protocols"], released["protocols"]
    if len(a) != len(b):
        return f"number of protocols: regenerated {len(a)}, released {len(b)}"
    for i, (pa, pb) in enumerate(zip(a, b)):
        for field in sorted(set(pa) | set(pb)):
            if pa.get(field) != pb.get(field):
                if isinstance(pa.get(field), dict) and isinstance(pb.get(field), dict):
                    for sub in sorted(set(pa[field]) | set(pb[field])):
                        if pa[field].get(sub) != pb[field].get(sub):
                            return (f"protocol {i}, field {field}.{sub}: regenerated "
                                    f"{pa[field].get(sub)!r}, released {pb[field].get(sub)!r}")
                return (f"protocol {i}, field {field}: regenerated {pa.get(field)!r}, "
                        f"released {pb.get(field)!r}")
    return "same content, different bytes (layout or formatting)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True, help="PROTOCOL_SEED of config.yaml")
    ap.add_argument("--n", type=int, default=rr.N_PROTOCOLS, help="number of protocols (default %(default)s)")
    ap.add_argument("--out", required=True, help="file to write")
    ap.add_argument("--check", default=None, help="released protocol file to compare with")
    ap.add_argument("--report", default=None, help="JSON report of the check")
    a = ap.parse_args()

    if a.check and os.path.abspath(a.check) == os.path.abspath(a.out):
        sys.exit("--check and --out are the same file: nothing would be compared")
    save_protocol_set(a.out, generate(a.seed, a.n), a.seed)
    print(f"[protocols] {a.n} protocols drawn with seed {a.seed}: {a.out}")
    if not a.check:
        return

    equal = open(a.out, "rb").read() == open(a.check, "rb").read()
    difference = None
    if not equal:
        with open(a.out) as f1, open(a.check) as f2:
            difference = first_difference(json.load(f1), json.load(f2))
    report = {"seed": a.seed, "n_protocols": a.n,
              "regenerated": a.out, "regenerated_sha256": sha256(a.out),
              "released": a.check, "released_sha256": sha256(a.check),
              "identical": equal, "first_difference": difference}
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report + ".tmp", "w") as f:
            json.dump(report, f, indent=2)
        os.replace(a.report + ".tmp", a.report)
    if not equal:
        sys.exit(f"[protocols] the released file {a.check} differs from the set drawn with "
                 f"seed {a.seed}: {difference}")
    print(f"[protocols] identical to {a.check} (sha256 {report['released_sha256']})")


if __name__ == "__main__":
    main()
