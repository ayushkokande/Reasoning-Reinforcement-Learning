"""Export results/ into the small JSON files the dashboard reads.

  python scripts/export_dashboard.py [--results results] [--out dashboard/data]

Only whitelisted config fields are kept, so no paths or account details leave
the results directory. Long responses are truncated.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

SFT_RUNS = ["sft_n128", "sft_n256", "sft_n512", "sft_n1024", "sft_full"]
SFT_KEYS = ["train/loss", "train/lr", "eval/math_accuracy"]
SFT_CONFIG = [
    "model_id",
    "max_train_samples",
    "num_epochs",
    "learning_rate",
    "per_device_batch_size",
    "gradient_accumulation_steps",
    "warmup_ratio",
    "weight_decay",
    "max_grad_norm",
    "math_eval_n",
]
GRPO_KEYS = [
    "eval/val_reward",
    "eval/val_format_reward",
    "eval/val_answer_reward",
    "eval/val_response_length",
    "train/reward_mean",
    "train/reward_format_mean",
    "train/loss",
    "train/grad_norm",
    "train/token_entropy",
    "train/response_length",
    "train/clip_fraction",
]
GRPO_CONFIG = [
    "model_id",
    "n_grpo_steps",
    "learning_rate",
    "loss_type",
    "length_normalization",
    "use_std_normalization",
    "epochs_per_rollout_batch",
    "train_batch_size",
    "rollout_batch_size",
    "group_size",
    "gradient_accumulation_steps",
    "sampling_temperature",
    "sampling_max_tokens",
    "cliprange",
]
ROLLOUT_STEPS = {0, 1, 50, 100, 150, 200}
MAX_CHARS = 2500


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def read_metrics(path: Path, keys: list[str]) -> dict[str, list[list[float]]]:
    series: dict[str, list[list[float]]] = defaultdict(list)
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["key"] in keys:
                    series[row["key"]].append([int(row["step"]), round(float(row["value"]), 5)])
    return {k: sorted(v) for k, v in series.items()}


def run_state(results: Path, run: str) -> str:
    d = results / run
    if (d / "DONE").exists():
        return "done"
    return "running" if (d / "log.txt").exists() else "queued"


def clip(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + " [...]"


def baseline(results: Path) -> dict:
    out = {
        "math": read_json(results / "baseline_math" / "test.json"),
        "test": read_json(results / "baseline_test" / "test.json"),
    }
    out["math"].pop("model", None)
    out["test"].pop("model", None)
    examples: dict[str, list] = {"correct": [], "wrong": [], "unformatted": []}
    gen = results / "baseline_math" / "generations.jsonl"
    if gen.exists():
        for line in gen.read_text().splitlines():
            r = json.loads(line)
            bucket = "unformatted" if not r["format_reward"] else "correct" if r["answer_reward"] else "wrong"
            if len(examples[bucket]) < 4:
                examples[bucket].append({k: clip(str(r[k])) for k in ("problem", "ground_truth", "model_output")})
    out["examples"] = examples
    return out


def winners(results: Path) -> dict[str, str]:
    picked = {}
    status = results / "status.tsv"
    if status.exists():
        for line in status.read_text().splitlines():
            if m := re.search(r"phase:(grpo_\w+)\tfinished; best=(\S+)", line):
                picked[m.group(1)] = m.group(2)
    return picked


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("dashboard/data"))
    args = p.parse_args()
    res = args.results

    sft = []
    for run in SFT_RUNS:
        cfg = read_json(res / run / "config.json")
        test = read_json(res / f"{run}_test" / "test.json")
        test.pop("model", None)
        sft.append(
            {
                "run": run,
                "state": run_state(res, run),
                "config": {k: cfg.get(k) for k in SFT_CONFIG},
                "test": test,
                "series": read_metrics(res / run / "metrics.csv", SFT_KEYS),
            }
        )

    grpo, rollouts = [], {}
    for d in sorted(res.glob("grpo_*")):
        cfg = read_json(d / "config.json")
        if not cfg:
            continue
        config = {k: cfg.get(k) for k in GRPO_CONFIG}
        config["epochs_per_rollout_batch"] = config["epochs_per_rollout_batch"] or 1
        grpo.append(
            {
                "run": d.name,
                "state": run_state(res, d.name),
                "config": config,
                "test": read_json(d / "test.json"),
                "series": read_metrics(d / "metrics.csv", GRPO_KEYS),
            }
        )
        if (d / "rollouts.jsonl").exists():
            keep = []
            for line in (d / "rollouts.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["step"] in ROLLOUT_STEPS:
                    r["response"] = clip(r["response"])
                    keep.append(
                        {k: r[k] for k in ("step", "split", "question", "ground_truth", "response", "reward") if k in r}
                    )
            rollouts[d.name] = keep

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "updated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "baseline": baseline(res),
        "sft": sft,
        "grpo": grpo,
        "selections": winners(res),
    }
    (args.out / "results.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n")
    (args.out / "rollouts.json").write_text(json.dumps(rollouts, ensure_ascii=False, separators=(",", ":")) + "\n")
    sizes = {f.name: f"{f.stat().st_size / 1e6:.2f} MB" for f in args.out.glob("*.json")}
    print(f"wrote {sizes}; {len(sft)} SFT runs, {len(grpo)} GRPO runs")


if __name__ == "__main__":
    main()
