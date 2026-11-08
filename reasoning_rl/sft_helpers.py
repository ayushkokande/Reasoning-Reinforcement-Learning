"""SFT helper methods (a3.pdf §4.2).

These are the single source of truth for tokenization, log-probs, entropy and
the SFT loss. ``tests/adapters.py`` wraps them for the test suite, and
``sft_train.py`` / ``grpo_train.py`` import them directly, so the tested code
is the same code used in training.
"""

from __future__ import annotations

from typing import Any

import torch


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: Any,
    max_seq_len: int | None = None,
    return_attention_mask: bool = False,
) -> dict[str, torch.Tensor]:
    """Tokenize prompt/output pairs and build a response mask.

    Layout per example:
        full_ids      = prompt_ids ++ output_ids   (right-padded with EOS)
        input_ids     = full_ids[:-1]
        labels        = full_ids[1:]
        response_mask = 1 where labels[i] is an output token, else 0

    Args:
        prompt_strs: prompt strings.
        output_strs: output (response) strings.
        tokenizer: HF tokenizer.
        max_seq_len: optional cap on len(prompt_ids ++ output_ids). The output is
            truncated first; the prompt is only cut if it alone exceeds the cap.
            ``None`` (default) means no truncation.
        return_attention_mask: also return an ``attention_mask`` (1 for real
            tokens in ``input_ids``, 0 for padding).

    Returns:
        dict with "input_ids", "labels", "response_mask" (and optionally
        "attention_mask"), each of shape (batch_size, max_len - 1).
    """
    batch_size = len(prompt_strs)
    pad_id = tokenizer.eos_token_id

    prompt_ids_list: list[list[int]] = []
    full_ids_list: list[list[int]] = []
    for p, o in zip(prompt_strs, output_strs):
        prompt_ids = tokenizer.encode(p, add_special_tokens=False)
        output_ids = tokenizer.encode(o, add_special_tokens=False)
        if max_seq_len is not None:
            prompt_ids = prompt_ids[:max_seq_len]
            output_ids = output_ids[: max(0, max_seq_len - len(prompt_ids))]
        full_ids = prompt_ids + output_ids
        if len(full_ids) < 2:
            # Need at least two tokens for the input/label shift.
            full_ids = (full_ids + [pad_id, pad_id])[:2]
        prompt_ids_list.append(prompt_ids)
        full_ids_list.append(full_ids)

    prompt_lens = [len(p) for p in prompt_ids_list]
    full_lens = [len(f) for f in full_ids_list]
    max_len = max(full_lens)
    seq_len = max_len - 1

    padded_full = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(full_ids_list):
        padded_full[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    input_ids = padded_full[:, :-1].clone()
    labels = padded_full[:, 1:].clone()

    response_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    for i in range(batch_size):
        start = max(0, prompt_lens[i] - 1)
        end = full_lens[i] - 1
        if start < end:
            response_mask[i, start:end] = True

    out = {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }
    if return_attention_mask:
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
        for i in range(batch_size):
            attention_mask[i, : full_lens[i] - 1] = 1
        out["attention_mask"] = attention_mask
    return out


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-token entropy over the vocabulary (last) dimension."""
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Per-token log p(labels[t] | input_ids[:t+1]) and optional token entropy.

    Gradients flow through the result (use inside a train step). Callers that
    only need values should wrap the call in ``torch.no_grad()`` /
    ``torch.inference_mode()``. Log-softmax is computed in fp32.

    Returns:
        {"log_probs": (B, T)} plus "token_entropy": (B, T) if requested. Prompt
        and padding positions are not masked here; the train step does that.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    log_probs_all = torch.log_softmax(logits, dim=-1)
    log_probs = torch.gather(
        log_probs_all, dim=-1, index=labels.long().unsqueeze(-1)
    ).squeeze(-1)

    out = {"log_probs": log_probs}
    if return_token_entropy:
        out["token_entropy"] = compute_entropy(logits)
    return out


def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    """Sum ``tensor`` over masked elements (along ``dim``) and divide by a constant."""
    masked = tensor * mask.to(tensor.dtype)
    summed = masked.sum() if dim is None else masked.sum(dim=dim)
    return summed / normalize_constant


def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float | None = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """SFT cross-entropy on response tokens for one microbatch; calls backward().

    loss = -sum(log_probs * mask) / (2 * gradient_accumulation_steps * normalize_constant)
    (the factor of 2 matches the reference snapshot in tests/_snapshots).

    Returns:
        (loss, metadata) where metadata["nll_sum"] is the detached summed
        negative log-likelihood over response tokens (for logging).
    """
    norm = float(normalize_constant if normalize_constant is not None else 1.0)
    nll_sum = -masked_normalize(policy_log_probs, response_mask, dim=None)
    loss = nll_sum / (2.0 * float(gradient_accumulation_steps) * norm)
    loss.backward()
    return loss, {"nll_sum": nll_sum.detach()}
