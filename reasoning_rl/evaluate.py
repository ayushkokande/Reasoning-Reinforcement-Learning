"""Greedy evaluation on the MATH and Intellect test sets with vLLM.

Responses are graded by answer equivalence; accuracy is the mean reward.

  python -m reasoning_rl.evaluate --model checkpoints/sft_n512 --results-json out.json
  python -m reasoning_rl.evaluate --math-baseline --log-jsonl generations.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from tqdm import tqdm

from reasoning_rl.data import intellect_examples, load_prompt, math_examples, math_prompt
from reasoning_rl.rewards import math_reward

if TYPE_CHECKING:
    from vllm import LLM

MAX_TOKENS = 2048


def evaluate(llm: LLM, prompts: list[str], ground_truths: list[str]) -> float:
    from vllm import SamplingParams

    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))
    correct = 0.0
    for out, gt in zip(tqdm(outputs, desc="grading"), ground_truths):
        correct += math_reward(out.outputs[0].text, gt)["reward"]
    return correct / len(outputs) if outputs else 0.0


def evaluate_math_baseline(
    llm: LLM,
    prompt_template: str,
    max_examples: int | None,
    log_fp: TextIO,
) -> tuple[float, dict[str, int]]:
    """Zero-shot MATH accuracy, with outputs bucketed by (format, answer) reward.

    Every example is written to ``log_fp`` as one JSON line.
    """
    from vllm import SamplingParams

    problems, answers = math_examples("test", max_examples)
    n = len(problems)
    prompts = [math_prompt(prompt_template, p) for p in problems]
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))

    counts = {"cat_both_1": 0, "cat_fmt1_ans0": 0, "cat_fmt0": 0, "n": n}
    total = 0.0
    for i, (problem, answer, out) in enumerate(zip(problems, answers, tqdm(outputs, desc="MATH baseline"))):
        text = out.outputs[0].text
        r = math_reward(text, answer)
        total += r["reward"]
        if not r["format_reward"]:
            counts["cat_fmt0"] += 1
        elif r["answer_reward"]:
            counts["cat_both_1"] += 1
        else:
            counts["cat_fmt1_ans0"] += 1
        record = {
            "index": i,
            "problem": problem,
            "ground_truth": answer,
            "model_output": text,
            "format_reward": r["format_reward"],
            "answer_reward": r["answer_reward"],
            "reward": r["reward"],
        }
        log_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    return (total / n if n else 0.0), counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument("--max-examples", type=int, default=500, help="cap per dataset")
    p.add_argument("--intellect-path", default="data/intellect_math/test")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--math-only", action="store_true", help="skip Intellect")
    p.add_argument("--math-baseline", action="store_true", help="MATH only, with reward buckets")
    p.add_argument("--log-jsonl", type=Path, default=None, help="per-example log, required with --math-baseline")
    p.add_argument("--results-json", type=Path, default=None, help="also write accuracies here")
    args = p.parse_args()
    if args.math_baseline and args.log_jsonl is None:
        p.error("--math-baseline needs --log-jsonl")

    from vllm import LLM

    llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=args.gpu_memory_utilization)
    template = load_prompt("intellect")
    results: dict[str, object] = {"model": args.model}

    if args.math_baseline:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(args.log_jsonl, "w", encoding="utf-8") as log_fp:
            acc, counts = evaluate_math_baseline(llm, template, args.max_examples, log_fp)
        n = counts["n"]
        for label, key in [
            ("format=1 answer=1", "cat_both_1"),
            ("format=1 answer=0", "cat_fmt1_ans0"),
            ("format=0", "cat_fmt0"),
        ]:
            print(f"{label:18s} {counts[key]:5d}  ({100 * counts[key] / n:.2f}%)")
        print(f"MATH accuracy: {acc:.4f}")
        results.update({"math_accuracy": acc, **counts})
    else:
        if not args.math_only:
            try:
                prompts, gts = intellect_examples(args.intellect_path, args.max_examples)
            except FileNotFoundError as e:
                print(f"skipping Intellect: {e}", file=sys.stderr)
            else:
                acc = evaluate(llm, prompts, gts)
                print(f"Intellect accuracy: {acc:.4f} (n={len(prompts)})")
                results.update({"intellect_accuracy": acc, "intellect_n": len(prompts)})

        problems, answers = math_examples("test", args.max_examples)
        prompts = [math_prompt(template, p) for p in problems]
        acc = evaluate(llm, prompts, answers)
        print(f"MATH accuracy: {acc:.4f} (n={len(prompts)})")
        results.update({"math_accuracy": acc, "math_n": len(prompts)})

    if args.results_json is not None:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
