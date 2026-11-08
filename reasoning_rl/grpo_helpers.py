"""GRPO helper methods (a3.pdf §7).

Single source of truth for advantages, policy-gradient losses and the GRPO
microbatch step. ``tests/adapters.py`` wraps these for the test suite and
``grpo_train.py`` imports them directly.
"""

from __future__ import annotations

from typing import Callable, Literal

import torch

LossType = Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"]


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Score rollouts and compute group-normalized advantages.

    advantage_i = (r_i - mean(group)) [/ (std(group) + eps) if normalize_by_std]

    Returns:
        (advantages (B,), raw_rewards (B,), metadata) where metadata holds
        reward_mean/std/min/max and, if the reward_fn provides them,
        reward_format_mean / reward_answer_mean.
    """
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("rollout_responses and repeated_ground_truths must have same length")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if len(rollout_responses) % group_size != 0:
        raise ValueError("rollout batch size must be divisible by group_size")

    rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []
    for response, gt in zip(rollout_responses, repeated_ground_truths):
        r = reward_fn(response, gt)
        rewards.append(float(r["reward"]))
        if "format_reward" in r:
            format_rewards.append(float(r["format_reward"]))
        if "answer_reward" in r:
            answer_rewards.append(float(r["answer_reward"]))

    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    grouped = raw_rewards.view(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    if normalize_by_std:
        group_stds = grouped.std(dim=1, unbiased=True, keepdim=True)
        normalized = centered / (group_stds + float(advantage_eps))
    else:
        normalized = centered

    metadata = {
        "reward_mean": float(raw_rewards.mean().item()),
        "reward_std": float(raw_rewards.std(unbiased=False).item()),
        "reward_min": float(raw_rewards.min().item()),
        "reward_max": float(raw_rewards.max().item()),
    }
    if format_rewards:
        metadata["reward_format_mean"] = sum(format_rewards) / len(format_rewards)
    if answer_rewards:
        metadata["reward_answer_mean"] = sum(answer_rewards) / len(answer_rewards)

    return normalized.reshape(-1), raw_rewards, metadata


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-token loss -A * log_prob, with A of shape (B, 1) broadcast over tokens."""
    if raw_rewards_or_advantages.ndim != 2 or raw_rewards_or_advantages.shape[1] != 1:
        raise ValueError("raw_rewards_or_advantages must have shape (batch_size, 1)")
    if policy_log_probs.ndim != 2:
        raise ValueError("policy_log_probs must have shape (batch_size, sequence_length)")
    if raw_rewards_or_advantages.shape[0] != policy_log_probs.shape[0]:
        raise ValueError("batch dimension mismatch between rewards and log_probs")

    return -raw_rewards_or_advantages.to(policy_log_probs.dtype) * policy_log_probs


def compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token GRPO-Clip loss: -min(ratio * A, clip(ratio, 1±eps) * A)."""
    if advantages.ndim != 2 or advantages.shape[1] != 1:
        raise ValueError("advantages must have shape (batch_size, 1)")
    if policy_log_probs.ndim != 2 or old_log_probs.ndim != 2:
        raise ValueError("policy_log_probs and old_log_probs must have shape (batch_size, sequence_length)")
    if policy_log_probs.shape != old_log_probs.shape:
        raise ValueError("policy_log_probs and old_log_probs must have identical shape")
    if advantages.shape[0] != policy_log_probs.shape[0]:
        raise ValueError("batch dimension mismatch between advantages and log_probs")

    adv = advantages.to(policy_log_probs.dtype)
    ratio = torch.exp(policy_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    lhs = ratio * adv
    rhs = clipped_ratio * adv
    loss = -torch.minimum(lhs, rhs)

    metadata = {
        "ratio": ratio,
        "clipped_ratio": clipped_ratio,
        "is_clipped_low": ratio < (1.0 - cliprange),
        "is_clipped_high": ratio > (1.0 + cliprange),
        "is_rhs_selected": rhs < lhs,
    }
    return loss, metadata


def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dispatch to the policy-gradient loss selected by ``loss_type``."""
    if loss_type == "no_baseline":
        if raw_rewards is None:
            raise ValueError("raw_rewards is required for loss_type='no_baseline'")
        return compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs), {}

    if loss_type == "reinforce_with_baseline":
        if advantages is None:
            raise ValueError("advantages is required for loss_type='reinforce_with_baseline'")
        return compute_naive_policy_gradient_loss(advantages, policy_log_probs), {}

    if loss_type == "grpo_clip":
        if advantages is None:
            raise ValueError("advantages is required for loss_type='grpo_clip'")
        if old_log_probs is None:
            raise ValueError("old_log_probs is required for loss_type='grpo_clip'")
        if cliprange is None:
            raise ValueError("cliprange is required for loss_type='grpo_clip'")
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)

    raise ValueError(f"Unknown loss_type: {loss_type}")


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
) -> torch.Tensor:
    """Mean of ``tensor`` over elements where ``mask`` is 1 (along ``dim``, or all).

    With ``dim=None`` (the train-step case) the count is clamped to >= 1, so a
    microbatch with no response tokens gives loss 0 instead of NaN. With a
    ``dim``, slices with no masked elements give NaN (matches the reference
    snapshot).
    """
    if tensor.shape != mask.shape:
        raise ValueError("tensor and mask must have the same shape")

    mask_f = mask.to(tensor.dtype)
    masked = tensor * mask_f
    if dim is None:
        return masked.sum() / mask_f.sum().clamp_min(1.0)
    return masked.sum(dim=dim) / mask_f.sum(dim=dim)


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Policy-gradient loss for one microbatch, averaged over response tokens
    with ``masked_mean`` and scaled by 1/gradient_accumulation_steps; calls backward().

    Returns:
        (loss, metadata) — metadata is the loss function's metadata (for
        grpo_clip it includes is_clipped_low / is_clipped_high).
    """
    per_token_loss, metadata = compute_policy_gradient_loss(
        policy_log_probs=policy_log_probs,
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )
    loss = masked_mean(per_token_loss, response_mask, dim=None) / float(gradient_accumulation_steps)
    loss.backward()
    return loss, metadata
