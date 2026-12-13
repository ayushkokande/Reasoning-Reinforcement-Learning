"""Figures and summary tables from results/ (written by scripts/run_all.sh).

  python scripts/plot_results.py [--results results] [--out figures]

Saves PNGs to --out and prints Markdown tables for the README.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same categorical order as the dashboard, assigned in order and never cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update(
    {
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "lines.linewidth": 2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
    }
)

SFT_RUNS = [("sft_n128", "128"), ("sft_n256", "256"), ("sft_n512", "512"), ("sft_n1024", "1024"), ("sft_full", "10k")]
LR_RUNS = ["grpo_lr3e-6", "grpo_lr1e-5", "grpo_lr3e-5"]
FULL_SFT_SPLIT = 10_000  # size of the Intellect train split, used when max_train_samples is unset


def steps_per_epoch(cfg: dict) -> int:
    n = cfg["max_train_samples"] or FULL_SFT_SPLIT
    return math.ceil(math.ceil(n / cfg["per_device_batch_size"]) / cfg["gradient_accumulation_steps"])


def load_metrics(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    path = run_dir / "metrics.csv"
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                series[row["key"]].append((int(row["step"]), float(row["value"])))
    return {k: sorted(v) for k, v in series.items()}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def smooth(values: list[float], k: int = 10) -> list[float]:
    return [sum(values[max(0, i - k + 1) : i + 1]) / len(values[max(0, i - k + 1) : i + 1]) for i in range(len(values))]


def plot_series(ax, series, label, **kw) -> None:
    if series:
        xs, ys = zip(*series)
        ax.plot(xs, ys, label=label, **kw)


def winners(results: Path) -> dict[str, str]:
    """Runs picked by run_all.sh at each GRPO stage, read from status.tsv."""
    picked = {}
    status = results / "status.tsv"
    if status.exists():
        for line in status.read_text().splitlines():
            m = re.search(r"phase:(grpo_\w+)\tfinished; best=(\S+)", line)
            if m:
                picked[m.group(1)] = m.group(2)
    return picked


def sft_figures(results: Path, out: Path) -> None:
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for run, label in SFT_RUNS:
        m = load_metrics(results / run)
        cfg = load_json(results / run / "config.json")
        if "train/loss" not in m or not cfg:
            continue
        # x in epochs, so runs of different lengths line up
        steps, losses = zip(*m["train/loss"])
        per_step = 1 / steps_per_epoch(cfg)
        ax_loss.plot([s * per_step for s in steps], smooth(list(losses), 20), label=f"n={label}")
        acc = m.get("eval/math_accuracy", [])
        ax_acc.plot([s * per_step for s, _ in acc], [a for _, a in acc], label=f"n={label}", marker=".")
    ax_loss.set(xlabel="epoch", ylabel="response NLL per token (20-step mean)", title="SFT training loss")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title="SFT validation accuracy (128 MATH problems)")
    for ax in (ax_loss, ax_acc):
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sft_curves.png", dpi=150)
    plt.close(fig)


def grpo_lr_figure(results: Path, out: Path) -> None:
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(11, 4))
    for run in LR_RUNS:
        cfg = load_json(results / run / "config.json")
        if not cfg:
            continue
        m = load_metrics(results / run)
        lr = cfg["learning_rate"]
        if "train/reward_mean" in m:
            xs, ys = zip(*m["train/reward_mean"])
            ax_train.plot(xs, smooth(list(ys)), label=f"lr={lr:g}")
        plot_series(ax_val, m.get("eval/val_reward"), f"lr={lr:g}", marker=".")
    ax_train.set(xlabel="GRPO step", ylabel="reward", title="Rollout reward (10-step mean)")
    ax_val.set(xlabel="GRPO step", ylabel="reward", title="Validation reward (512 prompts, greedy)")
    for ax in (ax_train, ax_val):
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "grpo_lr_sweep.png", dpi=150)
    plt.close(fig)


def grpo_ablation_figure(results: Path, out: Path) -> None:
    w = winners(results)
    lr_run = w.get("grpo_lr", "grpo_lr1e-5")
    loss_run = w.get("grpo_baseline", lr_run)
    norm_run = w.get("grpo_length_norm", loss_run)
    pairs = [
        ("Baseline", lr_run, "grpo_no_baseline"),
        ("Length normalization", loss_run, "grpo_masked_normalize"),
        ("Std normalization", norm_run, "grpo_no_std"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for col, (title, control, variant) in enumerate(pairs):
        for run in (control, variant):
            m = load_metrics(results / run)
            label = describe(load_json(results / run / "config.json")) or run
            plot_series(axes[0, col], m.get("eval/val_reward"), label, marker=".")
            plot_series(axes[1, col], m.get("eval/val_response_length"), label, marker=".")
        axes[0, col].set(title=title, ylabel="validation reward")
        axes[1, col].set(xlabel="GRPO step", ylabel="validation response length (tokens)")
        axes[0, col].legend(fontsize=8)  # same runs below
    fig.tight_layout()
    fig.savefig(out / "grpo_ablations.png", dpi=150)
    plt.close(fig)


def updates_per_batch(cfg: dict) -> int:
    return (cfg.get("epochs_per_rollout_batch") or 1) * cfg["rollout_batch_size"] // cfg["train_batch_size"]


def grpo_off_policy_figure(results: Path, out: Path) -> None:
    w = winners(results)
    reference = w.get("grpo_std_norm", w.get("grpo_lr", "grpo_lr1e-5"))
    runs = [reference, "grpo_offpolicy_e2", "grpo_offpolicy_e4", "grpo_offpolicy_e2_tb8"]
    fig, (ax_val, ax_fmt, ax_clip) = plt.subplots(1, 3, figsize=(15, 4))
    for run in runs:
        cfg = load_json(results / run / "config.json")
        if not cfg:
            continue
        m = load_metrics(results / run)
        n = updates_per_batch(cfg)
        epochs = cfg.get("epochs_per_rollout_batch") or 1
        label = (
            "on-policy (1 step per batch)"
            if n == 1
            else f"{epochs} epochs, batch {cfg['train_batch_size']} ({n} steps)"
        )
        plot_series(ax_val, m.get("eval/val_reward"), label, marker=".")
        plot_series(ax_fmt, m.get("eval/val_format_reward"), label, marker=".")
        if n > 1 and "train/clip_fraction" in m:
            xs, ys = zip(*m["train/clip_fraction"])
            ax_clip.plot(xs, smooth(list(ys)), label=label, color=PALETTE[runs.index(run)])
    ax_val.set(xlabel="GRPO step", ylabel="reward", title="Validation reward")
    ax_fmt.set(xlabel="GRPO step", ylabel="format reward", title="Validation format reward")
    ax_clip.set(xlabel="GRPO step", ylabel="fraction of tokens", title="GRPO-Clip clip fraction (10-step mean)")
    # one legend above the panels; the curves cross too much for a legend inside
    fig.legend(*ax_val.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "grpo_off_policy.png", dpi=150)
    plt.close(fig)


def describe(cfg: dict) -> str:
    if not cfg:
        return ""
    std = "std" if cfg.get("use_std_normalization") else "no std"
    return f"{cfg['loss_type']}, {cfg['length_normalization']}, {std}"


def tables(results: Path) -> None:
    base = load_json(results / "baseline_test" / "test.json")
    print("| Model | MATH test | Intellect test |\n|---|---|---|")
    print(
        f"| Qwen2.5-Math-1.5B (zero-shot) | {base.get('math_accuracy', float('nan')):.3f} | {base.get('intellect_accuracy', float('nan')):.3f} |"
    )
    for run, label in SFT_RUNS:
        t = load_json(results / f"{run}_test" / "test.json")
        if t:
            print(f"| SFT, {label} examples | {t['math_accuracy']:.3f} | {t['intellect_accuracy']:.3f} |")

    print(
        "\n| Run | LR | Loss | Length norm | Std norm | Steps / batch | Best val reward | Val reward, last 3 "
        "| Test reward (1024) | Test format |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run_dir in sorted(results.glob("grpo_*")):
        cfg, test = load_json(run_dir / "config.json"), load_json(run_dir / "test.json")
        val = [v for _, v in load_metrics(run_dir).get("eval/val_reward", [])]
        if not cfg or not val:
            continue
        print(
            f"| {run_dir.name} | {cfg['learning_rate']:g} | {cfg['loss_type']} | {cfg['length_normalization']} "
            f"| {'yes' if cfg['use_std_normalization'] else 'no'} | {updates_per_batch(cfg)} | {max(val):.3f} | {sum(val[-3:]) / len(val[-3:]):.3f} "
            f"| {test.get('reward', float('nan')):.3f} | {test.get('format_reward', float('nan')):.3f} |"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sft_figures(args.results, args.out)
    grpo_lr_figure(args.results, args.out)
    grpo_ablation_figure(args.results, args.out)
    grpo_off_policy_figure(args.results, args.out)
    tables(args.results)


if __name__ == "__main__":
    main()
