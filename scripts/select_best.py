"""Pick the best finished GRPO run by validation reward.

Score = mean of the last 3 ``eval/val_reward`` values in results/<run>/metrics.csv.
Ties go to the earlier run, so list the control first. Prints the winning run
name, or with --field a value from its config.json.

  python select_best.py grpo_lr1e-5 grpo_lr3e-5 grpo_lr3e-6
  python select_best.py --field learning_rate grpo_lr1e-5 grpo_lr3e-5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def score(run_dir: Path, last_k: int = 3) -> float | None:
    if not (run_dir / "DONE").exists():
        return None
    vals = []
    with open(run_dir / "metrics.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["key"] == "eval/val_reward":
                vals.append((int(row["step"]), float(row["value"])))
    if not vals:
        return None
    vals.sort()
    tail = [v for _, v in vals[-last_k:]]
    return sum(tail) / len(tail)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--field", default=None)
    args = p.parse_args()

    scored = [(r, score(args.results / r)) for r in args.runs]
    for r, s in scored:
        print(f"{r}: {s}", file=sys.stderr)
    finished = [(r, s) for r, s in scored if s is not None]
    if not finished:
        sys.exit("no finished runs to choose from")
    best = max(finished, key=lambda rs: rs[1])[0]  # max keeps the first on ties

    if args.field:
        cfg = json.loads((args.results / best / "config.json").read_text())
        print(cfg[args.field])
    else:
        print(best)


if __name__ == "__main__":
    main()
