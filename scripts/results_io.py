"""Readers for the files run_all.sh leaves under results/ (see reasoning_rl/tracking.py)."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def read_metrics(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """metrics.csv as {key: [(step, value), ...]} sorted by step; empty if missing."""
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    path = run_dir / "metrics.csv"
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                series[row["key"]].append((int(row["step"]), float(row["value"])))
    return {k: sorted(v) for k, v in series.items()}


def stage_winners(results: Path) -> dict[str, str]:
    """Run picked at each GRPO stage, from status.tsv, e.g. {"grpo_lr": "grpo_lr1e-5"}."""
    picked = {}
    status = results / "status.tsv"
    if status.exists():
        for line in status.read_text().splitlines():
            if m := re.search(r"phase:(grpo_\w+)\tfinished; best=(\S+)", line):
                picked[m.group(1)] = m.group(2)
    return picked
