#!/usr/bin/env python3
"""Rule `initial_conditions`: draws the five shared initial conditions from
INITIAL_CONDITIONS_SEED and writes them to initial_conditions.json (change
offline-dataset-simulations, design D1). The seed comes from the rule, which reads it
from the config without a default."""
import argparse

from initial_positions import draw_initial_conditions, save_initial_conditions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="INITIAL_CONDITIONS_SEED")
    parser.add_argument("--output", required=True, help="Path of initial_conditions.json")
    args = parser.parse_args()
    conditions = draw_initial_conditions(args.seed)
    save_initial_conditions(args.output, conditions, args.seed)
    for k, ip in enumerate(conditions, start=1):
        print(f"condition {k}: {ip.type} centre=({ip.center[0]:.2f}, {ip.center[1]:.2f}) "
              f"length={ip.length:.2f} density={ip.density:.3f} seed={ip.seed} "
              f"cells={len(ip.get_cells())}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
