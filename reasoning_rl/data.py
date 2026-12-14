"""Prompts and datasets: MATH, Intellect math traces and Countdown."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, load_dataset, load_from_disk
from torch.nn.utils.rnn import pad_sequence

from reasoning_rl.policy import tokenize_pairs

PROMPTS = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPTS / f"{name}.prompt").read_text(encoding="utf-8")


def math_prompt(template: str, problem: str) -> str:
    return template + "\n\n" + problem


def math_examples(split: str, n: int | None = None, seed: int | None = None) -> tuple[list[str], list[str]]:
    """(problems, answers) from hiyouga/math12k: the first ``n``, or a seeded random ``n``."""
    ds = load_dataset("hiyouga/math12k", split=split)
    indices = list(range(len(ds)))
    if seed is not None:
        random.Random(seed).shuffle(indices)
    rows = [ds[i] for i in (indices[:n] if n else indices)]
    return [r["problem"] for r in rows], [r["answer"] for r in rows]


def intellect_examples(path: str, n: int | None = None) -> tuple[list[str], list[str]]:
    """(prompts, answers) from a saved Intellect split; the prompt is system + user message."""
    ds = load_from_disk(path)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    prompts, answers = [], []
    for ex in ds:
        msgs = ex.get("messages", [])
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        prompts.append(system + "\n\n" + user if system else user)
        answers.append(ex.get("ground_truth", ""))
    return prompts, answers


def countdown_question(nums: list[int], target: int) -> str:
    return (
        f"Using the numbers in the list {nums}, create an equation that equals {target}.\n"
        "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once."
    )


def load_countdown(
    dataset: str, split: str, max_samples: int | None = None, seed: int = 0
) -> tuple[list[str], list[dict[str, Any]]]:
    """(questions, ground truths) from a load_from_disk path or an HF dataset with nums/target columns."""
    ds = load_from_disk(dataset)[split] if Path(dataset).exists() else load_dataset(dataset, split=split)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    if not {"nums", "target"} <= set(ds.column_names):
        raise ValueError(f"expected nums and target columns, got {ds.column_names}")
    questions, truths = [], []
    for ex in ds:
        nums, target = [int(n) for n in ex["nums"]], int(ex["target"])
        questions.append(countdown_question(nums, target))
        truths.append({"numbers": nums, "target": target})
    return questions, truths


def _encode_chat(messages: list[dict[str, str]], tokenizer: Any, max_len: int) -> dict[str, Any]:
    """Prompt = chat template over all but the last message; response = the assistant reply."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("expected the last message to be from the assistant")
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    toks = tokenize_pairs([prompt], [messages[-1]["content"]], tokenizer, max_len=max_len)
    return {k: v[0] for k, v in toks.items()}


def sft_dataset(
    tokenizer: Any,
    max_len: int,
    max_samples: int | None = None,
    seed: int = 0,
    path: str | None = None,
) -> Dataset:
    """Tokenized Intellect SFT traces: a saved split at ``path`` if present, else the full HF set (733k rows)."""
    if path and Path(path).exists():
        ds = load_from_disk(path)
    else:
        ds = load_dataset("PrimeIntellect/INTELLECT-MATH-SFT-Data", split="train")
    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    ds = ds.map(lambda ex: _encode_chat(ex["messages"], tokenizer, max_len), remove_columns=ds.column_names)
    ds.set_format(type="torch", columns=["input_ids", "labels", "response_mask"])
    return ds


def pad_batch(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad encoded examples into a batch and add an attention mask."""

    def pad(key: str, value: int) -> torch.Tensor:
        return pad_sequence([torch.as_tensor(x[key]) for x in batch], batch_first=True, padding_value=value)

    input_ids = pad("input_ids", pad_id).long()
    lengths = torch.tensor([len(x["input_ids"]) for x in batch])
    return {
        "input_ids": input_ids,
        "labels": pad("labels", pad_id).long(),
        "response_mask": pad("response_mask", 0).bool(),
        "attention_mask": (torch.arange(input_ids.shape[1]) < lengths[:, None]).long(),
    }
