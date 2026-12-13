"""Supervised fine-tuning of Qwen2.5-Math-1.5B on Intellect math reasoning traces.

The loss is next-token NLL on the response tokens only. MATH accuracy is
checked every --eval-every optimizer steps, with vLLM if --vllm-device is set
(it can be the training GPU) and with transformers.generate otherwise.

  python -m reasoning_rl.train_sft --max-train-samples 512 --num-epochs 4 \
      --vllm-device cuda:0 --vllm-gpu-mem 0.3 --output-dir checkpoints/sft_n512
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from itertools import cycle
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from reasoning_rl.data import intellect_examples, load_prompt, math_examples, math_prompt, pad_batch, sft_dataset
from reasoning_rl.objectives import sft_backward
from reasoning_rl.policy import response_log_probs
from reasoning_rl.rewards import math_reward
from reasoning_rl.tracking import RunRecorder, init_wandb


@torch.no_grad()
def _accuracy_vllm(llm: Any, prompts: list[str], answers: list[str], max_tokens: int) -> float:
    from vllm import SamplingParams

    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    correct = sum(math_reward(o.outputs[0].text, a)["reward"] for o, a in zip(outputs, answers))
    return correct / len(prompts) if prompts else 0.0


@torch.no_grad()
def _accuracy_generate(
    model: Any, tokenizer: Any, prompts: list[str], answers: list[str], device: torch.device, max_tokens: int
) -> float:
    """Slow fallback without vLLM: one greedy transformers.generate call per prompt."""
    model.eval()
    correct = 0.0
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    for prompt, answer in tqdm(list(zip(prompts, answers)), desc="eval", leave=False, file=sys.stdout):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=pad)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        correct += math_reward(text, answer)["reward"]
    model.train()
    return correct / len(prompts) if prompts else 0.0


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    train_ds = sft_dataset(tokenizer, args.max_seq_length, args.max_train_samples, args.seed, args.train_data_path)
    print(f"{len(train_ds)} training examples")
    rec = RunRecorder(args.results_dir, vars(args)) if args.results_dir else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float32,
    ).to(device)
    model.train()

    llm = None
    if args.vllm_device:
        from reasoning_rl.vllm_engine import start_vllm

        llm = start_vllm(args.model_id, args.vllm_device, args.seed, args.vllm_gpu_mem)

    loader = DataLoader(
        train_ds,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        collate_fn=lambda b: pad_batch(b, pad_id),
        num_workers=args.num_workers,
    )
    opt = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    micro_per_epoch = max(1, math.ceil(len(train_ds) / args.per_device_batch_size))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / args.gradient_accumulation_steps))
    total_steps = args.num_epochs * steps_per_epoch
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio) if args.warmup_ratio else args.warmup_steps
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    print(f"{total_steps} optimizer steps ({warmup_steps} warmup), {micro_per_epoch} microbatches per epoch")

    wb = init_wandb(args)
    template = load_prompt("intellect")
    problems, math_answers = math_examples(args.math_eval_split, args.math_eval_n, seed=args.seed)
    math_prompts = [math_prompt(template, p) for p in problems]
    intellect_prompts, intellect_answers = [], []
    if args.intellect_eval_path:
        intellect_prompts, intellect_answers = intellect_examples(args.intellect_eval_path, args.intellect_eval_n)

    def accuracy(prompts: list[str], answers: list[str]) -> float:
        if llm is not None:
            return _accuracy_vllm(llm, prompts, answers, args.eval_max_new_tokens)
        return _accuracy_generate(model, tokenizer, prompts, answers, device, args.eval_max_new_tokens)

    def run_eval(step: int, eval_step: int) -> None:
        if llm is not None:
            from reasoning_rl.vllm_engine import sync_weights

            sync_weights(model, llm)
        metrics = {"eval/math_accuracy": accuracy(math_prompts, math_answers)}
        if intellect_prompts:
            metrics["eval/intellect_accuracy"] = accuracy(intellect_prompts, intellect_answers)
        print(json.dumps({"eval_step": eval_step, "train_step": step, **metrics}))
        if wb:
            wb.log({"eval_step": eval_step, **metrics})
        if rec:
            rec.log(step, metrics)

    step = eval_step = 0
    # Without vLLM a step-0 eval is too slow to be worth it.
    if llm is not None:
        run_eval(0, eval_step)

    use_amp = args.bf16 and device.type == "cuda"
    opt.zero_grad(set_to_none=True)
    accum = 0
    nll_sum = 0.0
    n_tokens = 0
    pbar = tqdm(total=total_steps, desc="train", file=sys.stdout)
    batches = cycle(loader)

    while step < total_steps:
        batch = {k: v.to(device) for k, v in next(batches).items()}
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            log_probs = response_log_probs(
                model, batch["input_ids"], batch["labels"], attention_mask=batch["attention_mask"]
            )["log_probs"]
        _, meta = sft_backward(log_probs, batch["response_mask"], args.gradient_accumulation_steps)
        nll_sum += float(meta["nll_sum"])
        n_tokens += int(batch["response_mask"].sum())
        accum += 1
        if accum < args.gradient_accumulation_steps:
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        accum = 0
        step += 1

        nll = nll_sum / max(n_tokens, 1)
        nll_sum, n_tokens = 0.0, 0
        pbar.update(1)
        pbar.set_postfix(nll=f"{nll:.4f}")
        train_metrics = {"train_step": step, "train/loss": nll, "train/lr": sched.get_last_lr()[0]}
        if wb:
            wb.log(train_metrics)
        if rec:
            rec.log(step, train_metrics)

        if step % args.eval_every == 0 or step >= total_steps:
            eval_step += 1
            run_eval(step, eval_step)

    pbar.close()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved checkpoint to {args.output_dir}")
    if wb:
        wb.finish()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument(
        "--train-data-path",
        default="data/intellect_math/train",
        help="load_from_disk split; falls back to the HF dataset if missing",
    )
    p.add_argument("--max-train-samples", type=int, default=None, help="omit to use the whole split")
    p.add_argument("--max-seq-length", type=int, default=4096)

    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--num-epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--warmup-steps", type=int, default=0, help="used when --warmup-ratio is 0")
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--eval-every", type=int, default=200, help="optimizer steps between evals")
    p.add_argument("--math-eval-split", default="train", help="hiyouga/math12k split used for validation")
    p.add_argument("--math-eval-n", type=int, default=128)
    p.add_argument("--intellect-eval-path", default=None, help="optional load_from_disk split")
    p.add_argument("--intellect-eval-n", type=int, default=128)
    p.add_argument("--eval-max-new-tokens", type=int, default=2048)
    p.add_argument("--vllm-device", default=None, help="e.g. cuda:0; omit to evaluate with transformers")
    p.add_argument("--vllm-gpu-mem", type=float, default=0.85)

    p.add_argument("--output-dir", type=Path, default=Path("outputs/sft_run"))
    p.add_argument("--results-dir", type=Path, default=None, help="write config.json and metrics.csv here")
    p.add_argument("--wandb-project", default="math-reasoning-rl-sft")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.eval_every < 1:
        raise SystemExit("--eval-every must be >= 1")
    train(args)


if __name__ == "__main__":
    main()
