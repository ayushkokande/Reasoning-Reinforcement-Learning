"""Experiment tracking: optional wandb, plus plain files under ``results/<run>/``.

  config.json    run arguments
  metrics.csv    long format: step,key,value (train/* and eval/* metrics)
  *.json/.jsonl  extra outputs (test metrics, sample rollouts)

``scripts/run_all.sh`` writes ``DONE`` after a run exits cleanly; a restarted
run starts these files fresh.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def init_wandb(args: argparse.Namespace) -> Any:
    """Start a wandb run with separate train_step / eval_step axes, or return None."""
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed; logging to stdout only")
        return None
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")
    return wandb


class RunRecorder:
    def __init__(self, results_dir: str | Path, config: dict[str, Any]) -> None:
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for stale in ("metrics.csv", "rollouts.jsonl", "test.json"):
            (self.dir / stale).unlink(missing_ok=True)
        self.write_json("config.json", config)
        with open(self.dir / "metrics.csv", "w", newline="") as f:
            csv.writer(f).writerow(["step", "key", "value"])

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        rows = [
            [step, k, v]
            for k, v in metrics.items()
            if k not in ("train_step", "eval_step") and isinstance(v, (int, float))
        ]
        with open(self.dir / "metrics.csv", "a", newline="") as f:
            csv.writer(f).writerows(rows)

    def write_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")

    def append_jsonl(self, name: str, obj: Any) -> None:
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
