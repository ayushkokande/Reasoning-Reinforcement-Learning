import copy

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from reasoning_rl.objectives import policy_gradient_backward
from reasoning_rl.policy import response_log_probs
from reasoning_rl.train_grpo import update_policy

N, T = 16, 12


@pytest.fixture
def policy():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=1000, n_positions=T, n_embd=64, n_layer=2, n_head=2)
    # dropout would make the two update paths draw different masks
    return GPT2LMHeadModel(config).eval()


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(1)
    response_mask = torch.zeros(N, T, dtype=torch.bool)
    for i in range(N):
        response_mask[i, 4 : 4 + int(torch.randint(1, T - 4, (1,), generator=g))] = True
    rewards = torch.randint(0, 2, (N, 1), generator=g).float()
    return {
        "input_ids": torch.randint(0, 1000, (N, T), generator=g),
        "labels": torch.randint(0, 1000, (N, T), generator=g),
        "response_mask": response_mask,
        "raw_rewards": rewards,
        "advantages": rewards - rewards.mean(),
    }


def _update(policy, batch, **kw):
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    args = {
        "loss_type": "reinforce_with_baseline",
        "cliprange": 0.2,
        "length_norm": "masked_mean",
        "normalize_constant": float(T),
        "epochs": 1,
        "train_batch_size": N,
        "grad_accum_steps": 4,
    }
    metrics = update_policy(policy, opt, batch, **{**args, **kw})
    return opt, metrics


def test_on_policy_matches_single_accumulated_step(policy, batch):
    reference = copy.deepcopy(policy)
    opt = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    for s in range(0, N, 4):
        lp = response_log_probs(reference, batch["input_ids"][s : s + 4], batch["labels"][s : s + 4])
        policy_gradient_backward(
            lp["log_probs"],
            batch["response_mask"][s : s + 4],
            4,
            "reinforce_with_baseline",
            advantages=batch["advantages"][s : s + 4],
        )
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    opt.step()

    _update(policy, batch)
    for p, q in zip(policy.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q)


@pytest.mark.parametrize("epochs,train_batch_size", [(2, 16), (1, 8), (2, 8)])
def test_off_policy_takes_one_step_per_train_batch(policy, batch, epochs, train_batch_size):
    opt, metrics = _update(
        policy,
        batch,
        loss_type="grpo_clip",
        epochs=epochs,
        train_batch_size=train_batch_size,
    )
    steps = {int(s["step"]) for s in opt.state.values()}
    assert steps == {epochs * N // train_batch_size}
    assert 0.0 <= metrics["clip_fraction"] <= 1.0
    assert set(metrics) == {"loss", "grad_norm", "token_entropy", "clip_fraction"}
