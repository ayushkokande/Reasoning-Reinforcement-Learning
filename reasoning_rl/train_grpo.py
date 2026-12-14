"""GRPO on Countdown with Qwen2.5-Math-1.5B-Instruct.

Each step samples a group of responses per prompt with vLLM, scores them with
the Countdown reward, normalizes rewards within each group, and updates the
policy: one optimizer step by default (on-policy), or several GRPO-Clip steps
with --epochs-per-rollout-batch / a smaller --train-batch-size (off-policy).
vLLM and the policy can share a GPU (--vllm-device equal to --device with a
low --gpu-memory-utilization).

  python -m reasoning_rl.train_grpo --device cuda:0 --vllm-device cuda:0 \
      --gpu-memory-utilization 0.3 --output-dir checkpoints/grpo
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from reasoning_rl.data import load_countdown, load_prompt
from reasoning_rl.objectives import group_advantages, policy_gradient_backward
from reasoning_rl.policy import masked_mean, response_log_probs, tokenize_pairs
from reasoning_rl.rewards import countdown_reward
from reasoning_rl.tracking import RunRecorder, init_wandb
from reasoning_rl.vllm_engine import start_vllm, sync_weights

STOP = ["</answer>"]


def _sample(llm: Any, prompts: list[str], group_size: int, temperature: float, min_tokens: int, max_tokens: int):
    from vllm import SamplingParams

    params = SamplingParams(temperature=temperature, min_tokens=min_tokens, max_tokens=max_tokens, stop=STOP)
    outputs = llm.generate([p for p in prompts for _ in range(group_size)], params)
    return [o.outputs[0].text for o in outputs]


def evaluate_countdown(
    llm: Any, template: str, questions: list[str], truths: list[dict[str, Any]], n: int, max_tokens: int
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Greedy-decode the first ``n`` questions; returns (mean metrics, per-example records)."""
    from vllm import SamplingParams

    n = min(n, len(questions))
    prompts = [template.format(question=q) for q in questions[:n]]
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=STOP))
    records = []
    for q, gt, out in zip(questions, truths, outputs):
        text = out.outputs[0].text
        records.append(
            {
                "question": q,
                "ground_truth": gt,
                "response": text,
                "n_tokens": len(out.outputs[0].token_ids),
                **countdown_reward(text, gt),
            }
        )
    k = max(1, len(records))
    metrics = {key: sum(r[key] for r in records) / k for key in ("reward", "format_reward", "answer_reward")}
    metrics["response_length"] = sum(r["n_tokens"] for r in records) / k
    return metrics, records


def update_policy(
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    *,
    loss_type: str,
    cliprange: float,
    length_norm: str,
    normalize_constant: float,
    epochs: int,
    train_batch_size: int,
    grad_accum_steps: int,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Optimizer steps on one rollout batch; returns metrics averaged over them.

    Each of ``epochs`` passes is split into rollout_batch / train_batch_size
    optimizer steps of ``grad_accum_steps`` microbatches. A single step in
    total is on-policy. With more, every step after the first uses data from
    an older policy, so it needs the grpo_clip loss, and the order is shuffled
    each epoch.
    """
    n = batch["input_ids"].shape[0]
    device = batch["input_ids"].device
    micro = train_batch_size // grad_accum_steps
    steps_per_epoch = n // train_batch_size
    off_policy = epochs * steps_per_epoch > 1
    autocast = torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    old_log_probs = None
    if loss_type == "grpo_clip":
        # Log-probs of the policy that sampled the batch, in microbatches to bound memory.
        with torch.no_grad(), autocast:
            old_log_probs = torch.cat(
                [
                    response_log_probs(policy, batch["input_ids"][i : i + micro], batch["labels"][i : i + micro])[
                        "log_probs"
                    ]
                    for i in range(0, n, micro)
                ]
            )

    stats: dict[str, list[float]] = {"loss": [], "grad_norm": [], "token_entropy": [], "clip_fraction": []}
    for _ in range(epochs):
        order = torch.randperm(n, device=device) if off_policy else torch.arange(n, device=device)
        for t in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mb in range(grad_accum_steps):
                idx = order[(t * grad_accum_steps + mb) * micro :][:micro]
                mask = batch["response_mask"][idx]
                with autocast:
                    lp = response_log_probs(policy, batch["input_ids"][idx], batch["labels"][idx], with_entropy=True)
                loss, meta = policy_gradient_backward(
                    lp["log_probs"],
                    mask,
                    grad_accum_steps,
                    loss_type,
                    raw_rewards=batch["raw_rewards"][idx],
                    advantages=batch["advantages"][idx],
                    old_log_probs=old_log_probs[idx] if old_log_probs is not None else None,
                    cliprange=cliprange,
                    length_norm=length_norm,
                    normalize_constant=normalize_constant,
                )
                step_loss += loss.item()
                stats["token_entropy"].append(masked_mean(lp["token_entropy"], mask).item())
                if "is_clipped_low" in meta:
                    clipped = (meta["is_clipped_low"] | meta["is_clipped_high"]).float()
                    stats["clip_fraction"].append(masked_mean(clipped, mask).item())
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            stats["loss"].append(step_loss)
            stats["grad_norm"].append(grad_norm.item())
    return {k: sum(v) / len(v) for k, v in stats.items() if v}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("GRPO training needs a CUDA GPU")
    if args.rollout_batch_size % args.group_size:
        raise SystemExit("--rollout-batch-size must be a multiple of --group-size")
    if args.rollout_batch_size % args.train_batch_size or args.train_batch_size % args.gradient_accumulation_steps:
        raise SystemExit("need rollout batch % train batch == 0 and train batch % grad accumulation == 0")
    if args.train_batch_size < args.group_size:
        raise SystemExit("--train-batch-size must be at least --group-size")
    if args.epochs_per_rollout_batch * args.rollout_batch_size // args.train_batch_size > 1 and (
        args.loss_type != "grpo_clip"
    ):
        raise SystemExit("more than one optimizer step per rollout batch is off-policy; use --loss-type grpo_clip")
    prompts_per_batch = args.rollout_batch_size // args.group_size

    template = load_prompt("countdown")
    train_qs, train_truths = load_countdown(args.countdown_dataset, args.train_split, args.max_train_samples, args.seed)
    val_qs, val_truths = load_countdown(args.countdown_dataset, args.val_split)
    test_qs, test_truths = load_countdown(args.countdown_dataset, args.test_split) if args.test_n else ([], [])
    print(f"countdown: {len(train_qs)} train, {len(val_qs)} val, {len(test_qs)} test")
    rec = RunRecorder(args.results_dir, vars(args)) if args.results_dir else None

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(args.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).to(
        torch.device(args.device)
    )
    policy.train()
    optimizer = AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0.0, betas=(0.9, 0.95))
    wb = init_wandb(args)
    llm = start_vllm(args.model_id, args.vllm_device, args.seed, args.gpu_memory_utilization)

    def run_eval(step: int) -> None:
        sync_weights(policy, llm)
        m, records = evaluate_countdown(llm, template, val_qs, val_truths, args.eval_n, args.eval_max_tokens)
        eval_metrics = {"eval_step": step, **{f"eval/val_{k}": v for k, v in m.items()}}
        print(json.dumps(eval_metrics))
        if wb:
            wb.log(eval_metrics)
        if rec:
            rec.log(step, eval_metrics)
            for r in records[: args.rollout_log_k]:
                rec.append_jsonl("rollouts.jsonl", {"step": step, "split": "val", **r})

    run_eval(0)
    pbar = tqdm(total=args.n_grpo_steps, desc="grpo")
    for step in range(1, args.n_grpo_steps + 1):
        idxs = random.sample(range(len(train_qs)), k=prompts_per_batch)
        questions = [train_qs[i] for i in idxs]
        truths = [train_truths[i] for i in idxs]
        prompts = [template.format(question=q) for q in questions]

        sync_weights(policy, llm)
        responses = _sample(
            llm, prompts, args.group_size, args.sampling_temperature, args.sampling_min_tokens, args.sampling_max_tokens
        )
        toks = tokenize_pairs(
            [p for p in prompts for _ in range(args.group_size)], responses, tokenizer, max_len=args.max_seq_length
        )
        advantages, raw_rewards, reward_stats = group_advantages(
            countdown_reward,
            responses,
            [t for t in truths for _ in range(args.group_size)],
            args.group_size,
            eps=args.advantage_eps,
            normalize_by_std=args.use_std_normalization,
        )

        # Keep the first prompt's whole group now and then, to read later.
        if rec and (step == 1 or step % args.rollout_log_every == 0):
            for i in range(args.group_size):
                rec.append_jsonl(
                    "rollouts.jsonl",
                    {
                        "step": step,
                        "split": "train",
                        "question": questions[0],
                        "ground_truth": truths[0],
                        "response": responses[i],
                        "reward": float(raw_rewards[i]),
                        "advantage": float(advantages[i]),
                    },
                )

        update = update_policy(
            policy,
            optimizer,
            {
                **{k: v.to(args.device) for k, v in toks.items()},
                "advantages": advantages.to(args.device).unsqueeze(1),
                "raw_rewards": raw_rewards.to(args.device).unsqueeze(1),
            },
            loss_type=args.loss_type,
            cliprange=args.cliprange,
            length_norm=args.length_normalization,
            normalize_constant=args.sampling_max_tokens,
            epochs=args.epochs_per_rollout_batch,
            train_batch_size=args.train_batch_size,
            grad_accum_steps=args.gradient_accumulation_steps,
        )
        pbar.update(1)
        pbar.set_postfix(loss=f"{update['loss']:.4f}", reward=f"{reward_stats['reward_mean']:.3f}")

        train_metrics = {
            "train_step": step,
            **{f"train/{k}": v for k, v in update.items()},
            "train/reward_mean": reward_stats["reward_mean"],
            "train/reward_std": reward_stats["reward_std"],
            "train/reward_format_mean": reward_stats["reward_format_mean"],
            "train/reward_answer_mean": reward_stats["reward_answer_mean"],
            "train/response_length": toks["response_mask"].sum(dim=-1).float().mean().item(),
        }
        if wb:
            wb.log(train_metrics)
        if rec:
            rec.log(step, train_metrics)
        if step % args.eval_every == 0 or step == args.n_grpo_steps:
            run_eval(step)
    pbar.close()

    if args.test_n:
        sync_weights(policy, llm)
        test_metrics, _ = evaluate_countdown(llm, template, test_qs, test_truths, args.test_n, args.eval_max_tokens)
        test_metrics["n"] = min(args.test_n, len(test_qs))
        print(json.dumps({"test": test_metrics}))
        if wb:
            wb.summary.update({f"test/{k}": v for k, v in test_metrics.items()})
        if rec:
            rec.write_json("test.json", test_metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved checkpoint to {args.output_dir}")
    print(f"peak memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if wb:
        wb.finish()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    p.add_argument(
        "--countdown-dataset", default="data/countdown/dataset", help="load_from_disk path or HF dataset name"
    )
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="dev")
    p.add_argument("--test-split", default="test")
    p.add_argument("--max-train-samples", type=int, default=None)

    p.add_argument("--n-grpo-steps", type=int, default=200)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--advantage-eps", type=float, default=1e-6)
    p.add_argument("--rollout-batch-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--sampling-temperature", type=float, default=0.7)
    p.add_argument("--sampling-min-tokens", type=int, default=4)
    p.add_argument("--sampling-max-tokens", type=int, default=1024)
    # One epoch with train batch == rollout batch is on-policy: one optimizer step per rollout batch.
    p.add_argument("--epochs-per-rollout-batch", type=int, default=1)
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument(
        "--loss-type",
        choices=["no_baseline", "reinforce_with_baseline", "grpo_clip"],
        default="reinforce_with_baseline",
    )
    p.add_argument("--cliprange", type=float, default=0.2)
    p.add_argument("--use-std-normalization", action="store_true", default=True)
    p.add_argument("--no-std-normalization", action="store_false", dest="use_std_normalization")
    p.add_argument(
        "--length-normalization",
        choices=["masked_mean", "masked_normalize"],
        default="masked_mean",
        help="masked_normalize divides by --sampling-max-tokens",
    )
    p.add_argument("--max-seq-length", type=int, default=4096)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vllm-device", default="cuda:1", help="same as --device to share one GPU")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-n", type=int, default=512)
    p.add_argument("--eval-max-tokens", type=int, default=1024)
    p.add_argument("--test-n", type=int, default=1024, help="0 skips the final test eval")
    p.add_argument("--rollout-log-every", type=int, default=25)
    p.add_argument("--rollout-log-k", type=int, default=3, help="val examples saved per eval")

    p.add_argument("--output-dir", type=Path, default=Path("outputs/grpo_run"))
    p.add_argument(
        "--results-dir", type=Path, default=None, help="write config.json, metrics.csv, rollouts.jsonl, test.json here"
    )
    p.add_argument("--wandb-project", default="math-reasoning-rl-grpo")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    return p


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
