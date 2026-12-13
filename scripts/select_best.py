"""Pick the best finished GRPO run by validation reward.

Score = mean of the last 3 ``eval/val_reward`` values in results/<run>/metrics.csv.
Ties go to the earlier run, so list the control first. Prints the winning run
name, or with --field a value from its config.json.

  python scripts/select_best.py grpo_lr1e-5 grpo_lr3e-5 grpo_lr3e-6
  python scripts/select_best.py --field learning_rate grpo_lr1e-5 grpo_lr3e-5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from results_io import read_json, read_metrics


def score(run_dir: Path, last_k: int = 3) -> float | None:
    if not (run_dir / "DONE").exists():
        return None
    tail = [v for _, v in read_metrics(run_dir).get("eval/val_reward", [])[-last_k:]]
    return sum(tail) / len(tail) if tail else None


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

    print(read_json(args.results / best / "config.json")[args.field] if args.field else best)


if __name__ == "__main__":
    main()
