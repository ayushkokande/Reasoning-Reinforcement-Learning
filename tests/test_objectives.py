import pytest
import torch

from reasoning_rl.objectives import (
    clipped_loss,
    group_advantages,
    policy_gradient_backward,
    policy_gradient_loss,
    reinforce_loss,
    sft_backward,
)


@pytest.mark.parametrize("normalize_by_std,name", [(True, "std"), (False, "no_std")])
def test_group_advantages(
    numpy_snapshot,
    reward_fn,
    rollout_responses,
    repeated_ground_truths,
    advantage_eps,
    group_size,
    normalize_by_std,
    name,
):
    advantages, raw_rewards, _ = group_advantages(
        reward_fn, rollout_responses, repeated_ground_truths, group_size, advantage_eps, normalize_by_std
    )
    numpy_snapshot.assert_match(
        {"normalized_rewards": advantages, "raw_rewards": raw_rewards}, test_name=f"test_group_advantages_{name}"
    )


def test_group_advantages_are_zero_mean_per_group():
    rewards = iter([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    advantages, _, stats = group_advantages(
        lambda r, gt: {"reward": next(rewards)}, ["x"] * 8, [None] * 8, group_size=4, eps=1e-6, normalize_by_std=True
    )
    assert torch.allclose(advantages.view(2, 4).mean(dim=1), torch.zeros(2), atol=1e-6)
    assert stats["reward_mean"] == 0.5


def test_reinforce_loss(numpy_snapshot, raw_rewards_or_advantages, policy_log_probs):
    numpy_snapshot.assert_match(reinforce_loss(raw_rewards_or_advantages, policy_log_probs))


@pytest.mark.parametrize("cliprange,name", [(10.0, "large"), (0.1, "small")])
def test_clipped_loss(numpy_snapshot, advantages, policy_log_probs, old_log_probs, cliprange, name):
    loss, _ = clipped_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    numpy_snapshot.assert_match(loss, test_name=f"test_clipped_loss_{name}_cliprange")


@pytest.mark.parametrize("loss_type", ["no_baseline", "reinforce_with_baseline", "grpo_clip"])
def test_policy_gradient_loss(numpy_snapshot, policy_log_probs, raw_rewards, advantages, old_log_probs, loss_type):
    loss, _ = policy_gradient_loss(policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, 0.5)
    numpy_snapshot.assert_match(loss, test_name=f"test_policy_gradient_loss_{loss_type}")


@pytest.mark.parametrize("n_calls,name", [(1, ""), (10, "_10_steps")])
def test_policy_gradient_backward(
    numpy_snapshot,
    policy_log_probs,
    response_mask,
    gradient_accumulation_steps,
    raw_rewards,
    advantages,
    old_log_probs,
    cliprange,
    n_calls,
    name,
):
    policy_log_probs.requires_grad = True
    losses, grads = [], []
    for _ in range(n_calls):
        loss, _ = policy_gradient_backward(
            policy_log_probs,
            response_mask,
            gradient_accumulation_steps,
            "grpo_clip",
            raw_rewards=raw_rewards,
            advantages=advantages,
            old_log_probs=old_log_probs,
            cliprange=cliprange,
        )
        losses.append(loss)
        grads.append(policy_log_probs.grad)
    out = {"loss": torch.stack(losses), "policy_log_probs_grad": torch.stack(grads)}
    if n_calls == 1:
        out = {k: v[0] for k, v in out.items()}
    numpy_snapshot.assert_match(out, test_name=f"test_policy_gradient_backward_grpo_clip{name}")


def test_length_normalizations_differ_only_in_the_divisor():
    log_probs = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    adv = torch.ones(2, 1)
    policy_gradient_backward(log_probs, mask, 1, "reinforce_with_baseline", advantages=adv, length_norm="masked_mean")
    per_length = log_probs.grad.clone()
    log_probs.grad = None
    policy_gradient_backward(
        log_probs,
        mask,
        1,
        "reinforce_with_baseline",
        advantages=adv,
        length_norm="masked_normalize",
        normalize_constant=4.0,
    )
    # masked_mean weights short responses' tokens more; masked_normalize weights all tokens equally
    assert torch.allclose(per_length[0, :2], torch.full((2,), -0.25))
    assert torch.allclose(per_length[1], torch.full((4,), -0.125))
    assert torch.allclose(log_probs.grad[mask], torch.full((6,), -0.125))


@pytest.mark.parametrize("n_calls,constant,name", [(1, 1.0, ""), (1, None, "_normalize"), (10, 1.0, "_10_steps")])
def test_sft_backward(
    numpy_snapshot,
    policy_log_probs,
    response_mask,
    gradient_accumulation_steps,
    normalize_constant,
    n_calls,
    constant,
    name,
):
    policy_log_probs.requires_grad = True
    losses, grads = [], []
    for _ in range(n_calls):
        loss, _ = sft_backward(
            policy_log_probs,
            response_mask,
            gradient_accumulation_steps,
            normalize_constant if constant is None else constant,
        )
        losses.append(loss)
        grads.append(policy_log_probs.grad)
    out = {"loss": torch.stack(losses), "policy_log_probs_grad": torch.stack(grads)}
    if n_calls == 1:
        out = {k: v[0] for k, v in out.items()}
    numpy_snapshot.assert_match(out, test_name=f"test_sft_backward{name}")
