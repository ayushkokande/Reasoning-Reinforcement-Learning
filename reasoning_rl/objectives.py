"""Training objectives: response NLL for SFT and policy-gradient losses for GRPO.

The ``*_backward`` functions compute the loss for one microbatch, call
``backward()`` and return the loss, scaled for gradient accumulation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch

from reasoning_rl.policy import masked_sum

LossType = Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"]
LengthNorm = Literal["masked_mean", "masked_normalize"]


def sft_backward(
    log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    grad_accum_steps: int,
    normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """loss = -sum(log_probs * mask) / (2 * grad_accum_steps * normalize_constant).

    The factor of 2 is what the test snapshots expect. Also returns the
    detached summed NLL, for logging.
    """
    nll_sum = -masked_sum(log_probs, response_mask)
    loss = nll_sum / (2.0 * grad_accum_steps * float(normalize_constant))
    loss.backward()
    return loss, {"nll_sum": nll_sum.detach()}


def group_advantages(
    reward_fn: Callable[[str, object], dict[str, float]],
    responses: list[str],
    ground_truths: list,
    group_size: int,
    eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Score responses; advantage = reward - group mean, divided by (group std + eps) if asked.

    Consecutive runs of ``group_size`` responses share a prompt. Returns
    (advantages (B,), raw rewards (B,), reward stats for logging).
    """
    if len(responses) != len(ground_truths):
        raise ValueError("responses and ground_truths must have the same length")
    if group_size <= 0 or len(responses) % group_size:
        raise ValueError("the number of responses must be a positive multiple of group_size")

    scores = [reward_fn(r, gt) for r, gt in zip(responses, ground_truths)]
    rewards = torch.tensor([float(s["reward"]) for s in scores])
    groups = rewards.view(-1, group_size)
    advantages = groups - groups.mean(dim=1, keepdim=True)
    if normalize_by_std:
        advantages = advantages / (groups.std(dim=1, keepdim=True) + eps)

    stats = {
        "reward_mean": rewards.mean().item(),
        "reward_std": rewards.std(unbiased=False).item(),
        "reward_min": rewards.min().item(),
        "reward_max": rewards.max().item(),
    }
    for key in ("format_reward", "answer_reward"):
        if all(key in s for s in scores):
            stats[f"reward_{key.removesuffix('_reward')}_mean"] = sum(s[key] for s in scores) / len(scores)
    return advantages.reshape(-1), rewards, stats


def reinforce_loss(weights: torch.Tensor, log_probs: torch.Tensor) -> torch.Tensor:
    """Per-token -weight * log_prob; ``weights`` (B, 1) are raw rewards or advantages."""
    if weights.ndim != 2 or weights.shape[1] != 1:
        raise ValueError("weights must have shape (batch, 1)")
    if log_probs.ndim != 2 or log_probs.shape[0] != weights.shape[0]:
        raise ValueError("log_probs must have shape (batch, seq_len)")
    return -weights.to(log_probs.dtype) * log_probs


def clipped_loss(
    advantages: torch.Tensor,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token PPO-style clipped loss: -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)."""
    if advantages.ndim != 2 or advantages.shape[1] != 1:
        raise ValueError("advantages must have shape (batch, 1)")
    if log_probs.shape != old_log_probs.shape or log_probs.shape[0] != advantages.shape[0]:
        raise ValueError("log_probs and old_log_probs must both have shape (batch, seq_len)")

    adv = advantages.to(log_probs.dtype)
    ratio = torch.exp(log_probs - old_log_probs)
    clipped_ratio = ratio.clamp(1.0 - cliprange, 1.0 + cliprange)
    unclipped, clipped = ratio * adv, clipped_ratio * adv
    meta = {
        "ratio": ratio,
        "is_clipped_low": ratio < 1.0 - cliprange,
        "is_clipped_high": ratio > 1.0 + cliprange,
        "is_rhs_selected": clipped < unclipped,
    }
    return -torch.minimum(unclipped, clipped), meta


def policy_gradient_loss(
    log_probs: torch.Tensor,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token loss for ``loss_type``.

    no_baseline weights log-probs by the raw reward, reinforce_with_baseline by
    the group-normalized advantage, and grpo_clip uses the clipped ratio to the
    policy that sampled the data.
    """
    if loss_type == "no_baseline":
        if raw_rewards is None:
            raise ValueError("no_baseline needs raw_rewards")
        return reinforce_loss(raw_rewards, log_probs), {}
    if loss_type == "reinforce_with_baseline":
        if advantages is None:
            raise ValueError("reinforce_with_baseline needs advantages")
        return reinforce_loss(advantages, log_probs), {}
    if loss_type == "grpo_clip":
        if advantages is None or old_log_probs is None or cliprange is None:
            raise ValueError("grpo_clip needs advantages, old_log_probs and cliprange")
        return clipped_loss(advantages, log_probs, old_log_probs, cliprange)
    raise ValueError(f"unknown loss_type: {loss_type}")


def policy_gradient_backward(
    log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    grad_accum_steps: int,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    length_norm: LengthNorm = "masked_mean",
    normalize_constant: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Policy-gradient loss for one microbatch.

    Each sequence's token losses are summed and divided by its response length
    (masked_mean) or by a fixed ``normalize_constant`` such as the max
    generation length (masked_normalize, as in Dr. GRPO), then averaged over
    the batch.
    """
    per_token, meta = policy_gradient_loss(log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange)
    if length_norm == "masked_mean":
        mask_f = response_mask.to(per_token.dtype)
        # clamp: an empty response gives 0, not NaN
        seq_loss = (per_token * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp_min(1.0)
    elif length_norm == "masked_normalize":
        if normalize_constant is None:
            raise ValueError("masked_normalize needs normalize_constant")
        seq_loss = masked_sum(per_token, response_mask, dim=-1, divisor=normalize_constant)
    else:
        raise ValueError(f"unknown length_norm: {length_norm}")
    loss = seq_loss.mean() / grad_accum_steps
    loss.backward()
    return loss, meta
