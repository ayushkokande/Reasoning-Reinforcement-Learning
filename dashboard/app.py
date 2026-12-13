"""Results browser for the SFT and GRPO experiments.

  streamlit run dashboard/app.py

Reads dashboard/data/*.json, written by scripts/export_dashboard.py.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo checkout; in the Space build reasoning_rl sits next to this file
DATA = Path(os.environ.get("DASHBOARD_DATA", HERE / "data"))

# Categorical slots, assigned in order and never cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK_2 = "#666666"

st.set_page_config(page_title="Math reasoning with SFT and GRPO", layout="wide")


@st.cache_data
def load() -> tuple[dict, dict]:
    results = json.loads((DATA / "results.json").read_text())
    rollouts = json.loads((DATA / "rollouts.json").read_text()) if (DATA / "rollouts.json").exists() else {}
    return results, rollouts


def smooth(df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    df = df.sort_values(["label", "step"]).copy()
    df["value"] = df.groupby("label")["value"].transform(lambda s: s.rolling(k, min_periods=1).mean())
    return df


def line_chart(df: pd.DataFrame, y_title: str, x_title: str, order: list[str], points: bool = True, rule=None):
    color = alt.Color(
        "label:N",
        title=None,
        scale=alt.Scale(domain=order, range=PALETTE[: len(order)]),
        legend=alt.Legend(orient="top"),
    )
    base = alt.Chart(df).encode(
        x=alt.X("step:Q", title=x_title),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=color,
        tooltip=[
            alt.Tooltip("label:N", title="run"),
            alt.Tooltip("step:Q", format=".3~f"),
            alt.Tooltip("value:Q", format=".3f"),
        ],
    )
    chart = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round")
    if points:
        chart = chart + base.mark_circle(size=64, opacity=1, stroke="white", strokeWidth=2)
    if rule is not None:
        name, value = rule
        r = alt.Chart(pd.DataFrame({"value": [value], "name": [f"{name} {value:.3f}"]}))
        chart = chart + r.mark_rule(color=INK_2, strokeDash=[6, 4], strokeWidth=1.5).encode(
            y="value:Q", tooltip=["name:N"]
        )
    st.altair_chart(chart.properties(height=320).interactive(bind_y=False), width="stretch")
    with st.expander("Table"):
        st.dataframe(df.pivot_table(index="step", columns="label", values="value"), width="stretch")


def series_frame(runs: list[dict], key: str, labels: dict[str, str], x_scale=None) -> pd.DataFrame:
    rows = []
    for r in runs:
        scale = x_scale(r) if x_scale else 1.0
        for step, value in r["series"].get(key, []):
            rows.append({"label": labels[r["run"]], "step": step * scale, "value": value})
    return pd.DataFrame(rows, columns=["label", "step", "value"])


results, rollouts = load()
base = results["baseline"]
sft = [r for r in results["sft"] if r["series"] or r["test"]]
grpo = {r["run"]: r for r in results["grpo"]}
picks = results.get("selections", {})

st.title("Math reasoning with SFT and GRPO")
st.caption(
    "Qwen2.5-Math-1.5B: zero-shot baseline, supervised fine-tuning on math reasoning traces, and "
    f"reinforcement learning (GRPO) on Countdown. Data updated {results['updated']}."
)

# ---- headline numbers
best_sft = max((r for r in sft if r["test"]), key=lambda r: r["test"]["math_accuracy"], default=None)
done_grpo = [r for r in grpo.values() if r["test"]]
best_grpo = max(done_grpo, key=lambda r: r["test"]["reward"], default=None)
c = st.columns(4)
base_math = base["test"].get("math_accuracy")
if base_math is not None:
    c[0].metric(
        "Zero-shot MATH accuracy", f"{base_math:.1%}", help="Base model, greedy decoding, 500 MATH test problems"
    )
if best_sft:
    c[1].metric(
        "Best SFT, MATH accuracy",
        f"{best_sft['test']['math_accuracy']:.1%}",
        delta=f"{(best_sft['test']['math_accuracy'] - base_math) * 100:+.1f} pts",
        help=best_sft["run"],
    )
if best_grpo:
    start = best_grpo["series"]["eval/val_reward"][0][1]
    c[2].metric(
        "Best GRPO, Countdown test reward",
        f"{best_grpo['test']['reward']:.1%}",
        delta=f"{(best_grpo['test']['reward'] - start) * 100:+.1f} pts vs step 0",
        help=best_grpo["run"],
    )
n_total = len(results["sft"]) + max(len(grpo), 9)
n_done = sum(r["state"] == "done" for r in results["sft"]) + sum(r["state"] == "done" for r in grpo.values())
c[3].metric("Training runs finished", f"{n_done} / {n_total}")

tabs = st.tabs(["Baseline", "SFT", "GRPO", "Off-policy GRPO", "Samples", "Reward checker", "Setup"])

# ---- baseline
with tabs[0]:
    m = base["math"]
    if not m:
        st.info("Baseline not exported yet.")
    else:
        st.markdown(
            f"Zero-shot, the base model solves **{m['math_accuracy']:.1%}** of 500 MATH test problems. "
            "Every response falls into one of three buckets: a correct boxed answer, a boxed answer "
            "that is wrong, or no extractable answer at all."
        )
        buckets = pd.DataFrame(
            {
                "outcome": ["correct", "boxed but wrong", "no boxed answer"],
                "count": [m["cat_both_1"], m["cat_fmt1_ans0"], m["cat_fmt0"]],
            }
        )
        bars = alt.Chart(buckets).encode(
            y=alt.Y("outcome:N", sort=None, title=None),
            x=alt.X("count:Q", title="responses (of 500)"),
            tooltip=["outcome", "count"],
        )
        chart = bars.mark_bar(size=24, cornerRadiusEnd=4, color=PALETTE[0]) + bars.mark_text(
            align="left", dx=6, color="#191919"
        ).encode(text="count:Q")
        st.altair_chart(chart.properties(height=150), width="stretch")
        if "intellect_accuracy" in base["test"]:
            st.markdown(f"On the Intellect test split it scores **{base['test']['intellect_accuracy']:.1%}**.")
        for key, title in [("wrong", "Boxed but wrong"), ("unformatted", "No boxed answer"), ("correct", "Correct")]:
            with st.expander(f"Examples: {title.lower()}"):
                for ex in base["examples"].get(key, []):
                    st.markdown(f"**Problem.** {ex['problem']}")
                    st.markdown(f"**Reference answer:** `{ex['ground_truth']}`")
                    st.code(ex["model_output"], language=None, wrap_lines=True)

# ---- SFT
with tabs[1]:
    if not sft:
        st.info("No SFT runs exported yet.")
    else:
        names = {
            r["run"]: (
                "10k (all)" if r["config"]["max_train_samples"] is None else str(r["config"]["max_train_samples"])
            )
            for r in sft
        }
        labels = {k: f"n={v}" for k, v in names.items()}
        order = [labels[r["run"]] for r in sft]
        tested = [r for r in sft if r["test"]]
        if tested:
            st.subheader("Test accuracy by training-set size")
            rows = []
            for r in tested:
                rows.append({"examples": names[r["run"]], "test set": "MATH", "accuracy": r["test"]["math_accuracy"]})
                rows.append(
                    {
                        "examples": names[r["run"]],
                        "test set": "Intellect",
                        "accuracy": r["test"].get("intellect_accuracy"),
                    }
                )
            df = pd.DataFrame(rows)
            sets = ["MATH", "Intellect"]
            bars = (
                alt.Chart(df)
                .mark_bar(size=20, cornerRadiusEnd=4)
                .encode(
                    x=alt.X("examples:N", sort=[names[r["run"]] for r in tested], title="training examples"),
                    xOffset=alt.XOffset("test set:N", sort=sets),
                    y=alt.Y("accuracy:Q", title="accuracy", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "test set:N",
                        sort=sets,
                        scale=alt.Scale(domain=sets, range=PALETTE[:2]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["examples", "test set", alt.Tooltip("accuracy:Q", format=".3f")],
                )
            )
            rules = (
                alt.Chart(
                    pd.DataFrame(
                        {
                            "accuracy": [base["test"].get("math_accuracy"), base["test"].get("intellect_accuracy")],
                            "name": ["zero-shot MATH", "zero-shot Intellect"],
                        }
                    ).dropna()
                )
                .mark_rule(color=INK_2, strokeDash=[6, 4], strokeWidth=1.5)
                .encode(y="accuracy:Q", tooltip=["name:N", alt.Tooltip("accuracy:Q", format=".3f")])
            )
            st.altair_chart((bars + rules).properties(height=320), width="stretch")
            st.caption("Dashed lines: the base model zero-shot. 500 problems per test set.")
            with st.expander("Table"):
                st.dataframe(df.pivot_table(index="examples", columns="test set", values="accuracy"))

        def per_epoch(r):
            # the full run leaves max_train_samples unset: 10k examples
            cfg = r["config"]
            micro = math.ceil((cfg["max_train_samples"] or 10_000) / cfg["per_device_batch_size"])
            return 1 / math.ceil(micro / cfg["gradient_accumulation_steps"])

        left, right = st.columns(2)
        with left:
            st.subheader("Validation accuracy")
            df = series_frame(sft, "eval/math_accuracy", labels, per_epoch)
            line_chart(df, "accuracy (128 MATH problems)", "epoch", order)
        with right:
            st.subheader("Training loss")
            df = smooth(series_frame(sft, "train/loss", labels, per_epoch), 20)
            line_chart(df, "response NLL per token (20-step mean)", "epoch", order, points=False)
        cfg = sft[0]["config"]
        st.caption(
            f"lr {cfg['learning_rate']:g}, batch {cfg['per_device_batch_size']} x {cfg['gradient_accumulation_steps']} "
            f"accumulation, {cfg['warmup_ratio']:.0%} warmup. Up to 1024 examples train for "
            f"{cfg['num_epochs']} epochs; the full 10k set for one."
        )


# ---- GRPO comparisons
def grpo_label(run: dict, factor: str) -> str:
    cfg = run["config"]
    if factor == "lr":
        return f"lr {cfg['learning_rate']:g}"
    if factor == "baseline":
        return "no baseline (raw reward)" if cfg["loss_type"] == "no_baseline" else "group-mean baseline"
    if factor == "length":
        return "sum / max length" if cfg["length_normalization"] == "masked_normalize" else "mean over response"
    if factor == "std":
        return "divide by group std" if cfg["use_std_normalization"] else "no std division"
    updates = cfg["epochs_per_rollout_batch"] * cfg["rollout_batch_size"] // cfg["train_batch_size"]
    if updates == 1:
        return "on-policy (1 step per batch)"
    return f"{cfg['epochs_per_rollout_batch']} epochs x batch {cfg['train_batch_size']} ({updates} steps per batch)"


lr_run = picks.get("grpo_lr", "grpo_lr1e-5")
loss_run = picks.get("grpo_baseline", lr_run)
norm_run = picks.get("grpo_length_norm", loss_run)
std_run = picks.get("grpo_std_norm", norm_run)
COMPARISONS = {
    "Learning rate": ("lr", ["grpo_lr3e-6", "grpo_lr1e-5", "grpo_lr3e-5"]),
    "Reward baseline": ("baseline", [lr_run, "grpo_no_baseline"]),
    "Length normalization": ("length", [loss_run, "grpo_masked_normalize"]),
    "Std normalization": ("std", [norm_run, "grpo_no_std"]),
    "Off-policy": ("offpolicy", [std_run, "grpo_offpolicy_e2", "grpo_offpolicy_e4", "grpo_offpolicy_e2_tb8"]),
}
METRICS = {
    "Validation reward": ("eval/val_reward", 0),
    "Validation format reward": ("eval/val_format_reward", 0),
    "Validation response length (tokens)": ("eval/val_response_length", 0),
    "Rollout reward (10-step mean)": ("train/reward_mean", 10),
    "Gradient norm (10-step mean)": ("train/grad_norm", 10),
    "Token entropy (10-step mean)": ("train/token_entropy", 10),
    "Clip fraction (10-step mean)": ("train/clip_fraction", 10),
}


def comparison(name: str, key: str) -> None:
    factor, run_names = COMPARISONS[name]
    runs = [grpo[r] for r in dict.fromkeys(run_names) if r in grpo]
    if not runs:
        st.info("These runs have not started yet.")
        return
    labels = {r["run"]: grpo_label(r, factor) for r in runs}
    order = list(labels.values())
    metric = st.selectbox("Metric", list(METRICS), key=f"metric_{key}")
    series_key, k = METRICS[metric]
    df = series_frame(runs, series_key, labels)
    if df.empty:
        st.info(f"{metric} is not logged for these runs.")
    else:
        line_chart(smooth(df, k) if k else df, metric, "GRPO step", order, points=not k)
    table = pd.DataFrame(
        [
            {
                "run": labels[r["run"]],
                "status": r["state"],
                "best val reward": max((v for _, v in r["series"].get("eval/val_reward", [])), default=None),
                "final val reward": (r["series"].get("eval/val_reward") or [[None, None]])[-1][1],
                "test reward (1024)": r["test"].get("reward"),
                "test format reward": r["test"].get("format_reward"),
            }
            for r in runs
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")


with tabs[2]:
    if not grpo:
        st.info("No GRPO runs exported yet. They start after the SFT sweep.")
    else:
        st.markdown(
            "Each step samples 8 responses for each of 2 Countdown prompts, scores them with the rule-based "
            "reward, and takes a policy-gradient step. Validation reward is greedy decoding on 512 held-out "
            "prompts. Each comparison starts from the winner of the one before it."
        )
        choice = st.radio("Comparison", [c for c in COMPARISONS if c != "Off-policy"], horizontal=True)
        comparison(choice, "grpo")

with tabs[3]:
    st.markdown(
        "On-policy GRPO takes one optimizer step per batch of rollouts. These runs reuse each batch for "
        "several GRPO-Clip steps (more epochs, or smaller train batches), with the importance ratio to the "
        "sampling policy clipped at 1 ± 0.2. On-policy GRPO-Clip has the same gradient as the group-mean "
        "baseline loss, so the best on-policy run is the reference."
    )
    comparison("Off-policy", "off")

# ---- samples
with tabs[4]:
    if not rollouts:
        st.info("No sampled responses exported yet.")
    else:
        run = st.selectbox("Run", list(rollouts), index=list(rollouts).index(std_run) if std_run in rollouts else 0)
        split = st.radio("Responses", ["validation (greedy)", "training group (sampled)"], horizontal=True)
        recs = [r for r in rollouts[run] if r["split"] == ("val" if split.startswith("validation") else "train")]
        steps = sorted({r["step"] for r in recs})
        if not steps:
            st.info("Nothing saved for this split yet.")
        else:
            step = st.select_slider("Step", steps, value=steps[-1])
            for r in [r for r in recs if r["step"] == step]:
                gt = r["ground_truth"]
                st.markdown(
                    f"**{r['question']}**  \nnumbers {gt['numbers']}, target {gt['target']}, "
                    f"reward **{r['reward']:.0f}**"
                )
                st.code(r["response"], language=None, wrap_lines=True)

# ---- reward checker
with tabs[5]:
    try:
        from reasoning_rl.rewards import countdown_reward, math_reward
    except ImportError as e:  # the Space build bundles reasoning_rl; a bare checkout may lack the deps
        st.error(f"Reward code unavailable: {e}")
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("Countdown")
            st.caption("The answer is read from the last <answer> tag and must use every number exactly once.")
            nums = st.text_input("Numbers", "96, 97, 68")
            target = st.number_input("Target", value=125, step=1)
            response = st.text_area(
                "Response", "Step 1: 96 + 97 = 193\nStep 2: 193 - 68 = 125\n<answer>96 + 97 - 68</answer>", height=150
            )
            try:
                numbers = [int(x) for x in nums.replace(",", " ").split()]
                r = countdown_reward(response, {"numbers": numbers, "target": int(target)})
                st.markdown(f"format reward **{r['format_reward']:.0f}** · answer reward **{r['answer_reward']:.0f}**")
            except ValueError:
                st.warning("Numbers should be integers separated by commas.")
        with right:
            st.subheader("MATH")
            st.caption("The answer is the last \\boxed{...}; it is compared with the reference by equivalence.")
            response = st.text_area("Response ", "So the probability is $\\boxed{\\frac{1}{2}}$.", height=150)
            reference = st.text_input("Reference answer", "0.5")
            r = math_reward(response, reference)
            st.markdown(f"format reward **{r['format_reward']:.0f}** · answer reward **{r['answer_reward']:.0f}**")

# ---- setup
with tabs[6]:
    g = next(iter(grpo.values()), None)
    st.markdown(
        """
**Models.** `Qwen/Qwen2.5-Math-1.5B` for the baseline and SFT; `Qwen/Qwen2.5-Math-1.5B-Instruct` for GRPO.

**Data.** MATH test problems (hiyouga/math12k); Intellect math reasoning traces (10k train, 500 test);
Countdown from TinyZero (10k train, 1,024 validation, 1,024 test).

**Evaluation.** Greedy decoding. MATH and Intellect answers are graded by equivalence of the boxed answer;
Countdown by checking that the equation in the `<answer>` tag uses each number once and hits the target.

**Hardware.** One 80 GB A100. vLLM generates on the same GPU as training, using 30% of its memory.
"""
    )
    if g:
        cfg = g["config"]
        st.markdown(
            f"**GRPO settings.** {cfg['n_grpo_steps']} steps; {cfg['rollout_batch_size']} rollouts per step "
            f"({cfg['rollout_batch_size'] // cfg['group_size']} prompts x {cfg['group_size']} samples); "
            f"temperature {cfg['sampling_temperature']}, at most {cfg['sampling_max_tokens']} new tokens; "
            f"train batch {cfg['train_batch_size']} in {cfg['gradient_accumulation_steps']} microbatches; "
            "AdamW (betas 0.9, 0.95, no weight decay), gradient clipping at 1.0."
        )
    findings = HERE / "findings.md"
    if findings.exists():
        st.subheader("Findings")
        st.markdown(findings.read_text())
