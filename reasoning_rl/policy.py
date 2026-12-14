"""Tokenizing (prompt, response) pairs and scoring responses under a causal LM."""

from __future__ import annotations

from typing import Any

import torch


def tokenize_pairs(
    prompts: list[str],
    responses: list[str],
    tokenizer: Any,
    max_len: int | None = None,
    return_attention_mask: bool = False,
) -> dict[str, torch.Tensor]:
    """Concatenate prompt and response ids, right-pad with EOS, and shift by one.

    input_ids = ids[:-1], labels = ids[1:], and response_mask marks label
    positions that are response tokens. ``max_len`` truncates the response
    first and the prompt only if it is longer than the cap on its own.
    All tensors have shape (batch, longest - 1).
    """
    pad_id = tokenizer.eos_token_id
    prompt_lens, sequences = [], []
    for prompt, response in zip(prompts, responses):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        if max_len is not None:
            prompt_ids = prompt_ids[:max_len]
            response_ids = response_ids[: max(0, max_len - len(prompt_ids))]
        ids = prompt_ids + response_ids
        if len(ids) < 2:
            # the input/label shift needs two tokens
            ids = (ids + [pad_id, pad_id])[:2]
        prompt_lens.append(len(prompt_ids))
        sequences.append(ids)

    lengths = [len(ids) for ids in sequences]
    padded = torch.full((len(sequences), max(lengths)), pad_id, dtype=torch.long)
    for i, ids in enumerate(sequences):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    positions = torch.arange(padded.shape[1] - 1)
    prompt_lens_t = torch.tensor(prompt_lens)[:, None]
    lengths_t = torch.tensor(lengths)[:, None]
    out = {
        "input_ids": padded[:, :-1].clone(),
        "labels": padded[:, 1:].clone(),
        # label t is token t + 1, so the response starts at label prompt_len - 1
        "response_mask": (positions >= (prompt_lens_t - 1).clamp_min(0)) & (positions < lengths_t - 1),
    }
    if return_attention_mask:
        out["attention_mask"] = (positions < lengths_t - 1).long()
    return out


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the next-token distribution at every position."""
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1)


def response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    with_entropy: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """log p(labels[t] | input_ids[:t + 1]) in fp32, plus token entropy if asked.

    Nothing is masked here; callers apply the response mask.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    log_probs = torch.log_softmax(logits, dim=-1).gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
    out = {"log_probs": log_probs}
    if with_entropy:
        # Only logged. Under autograd its (B, T, V) intermediates would stay alive until backward.
        with torch.no_grad():
            out["token_entropy"] = token_entropy(logits)
    return out


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Mean over masked elements. With dim=None an all-zero mask gives 0; along a dim it gives NaN."""
    if tensor.shape != mask.shape:
        raise ValueError("tensor and mask must have the same shape")
    mask_f = mask.to(tensor.dtype)
    if dim is None:
        return (tensor * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    return (tensor * mask_f).sum(dim=dim) / mask_f.sum(dim=dim)


def masked_sum(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None, divisor: float = 1.0) -> torch.Tensor:
    """Sum over masked elements (along ``dim``), divided by a constant."""
    masked = tensor * mask.to(tensor.dtype)
    return (masked.sum() if dim is None else masked.sum(dim=dim)) / divisor
