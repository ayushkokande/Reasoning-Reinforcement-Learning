import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAPSHOTS = Path(__file__).parent / "_snapshots"


def pytest_addoption(parser):
    parser.addoption("--snapshot-exact", action="store_true", help="compare snapshots with zero tolerance")


class NumpySnapshot:
    """Compares a tensor, or a dict of tensors, with tests/_snapshots/<test name>.npz."""

    def __init__(self, default_name: str, exact: bool):
        self.default_name = default_name
        self.tol = {"rtol": 0, "atol": 0} if exact else {"rtol": 1e-4, "atol": 1e-2}

    def assert_match(self, actual, test_name: str | None = None) -> None:
        name = test_name or self.default_name
        actual = actual if isinstance(actual, dict) else {"array": actual}
        actual = {k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in actual.items()}
        expected = dict(np.load(SNAPSHOTS / f"{name}.npz"))
        assert actual.keys() == expected.keys(), f"{name}: keys {sorted(actual)} != snapshot {sorted(expected)}"
        for key, value in actual.items():
            np.testing.assert_allclose(value, expected[key], err_msg=f"{name}: '{key}' differs", **self.tol)


@pytest.fixture
def numpy_snapshot(request):
    return NumpySnapshot(request.node.name, request.config.getoption("--snapshot-exact"))


@pytest.fixture
def prompt_strs():
    return [
        "Hello, world!",
        "This is a test.",
        "This is another test.",
    ]


@pytest.fixture
def output_strs():
    return [
        "Hello, world!",
        "This is a test.",
        "This is another test.",
    ]


@pytest.fixture
def model_id():
    return "Qwen/Qwen2.5-Math-1.5B"


@pytest.fixture
def tokenizer(model_id):
    return AutoTokenizer.from_pretrained(model_id)


@pytest.fixture
def model(model_id):
    return AutoModelForCausalLM.from_pretrained(model_id)


@pytest.fixture
def reward_fn():
    def dummy_reward_fn(response, ground_truth):
        # Use SHA-256 which is deterministic
        response_hash = int(hashlib.sha256(response.encode()).hexdigest(), 16)
        reward = (response_hash % 10) / 10.0
        return {
            "reward": reward,
            "format_reward": reward,
            "answer_reward": reward,
        }

    return dummy_reward_fn


@pytest.fixture
def num_rollout_responses():
    return 8


@pytest.fixture
def group_size(num_rollout_responses):
    return int(num_rollout_responses / 2)


@pytest.fixture
def rollout_responses(num_rollout_responses):
    return [f"hmm I think ths answer is {i}" for i in range(num_rollout_responses)]


@pytest.fixture
def repeated_ground_truths(num_rollout_responses):
    return ["42"] * num_rollout_responses


@pytest.fixture
def advantage_eps():
    return 1e-6


@pytest.fixture
def batch_size():
    return 2


@pytest.fixture
def seq_length():
    return 10


@pytest.fixture
def vocab_size():
    return 100


@pytest.fixture
def logits(batch_size, seq_length, vocab_size):
    torch.manual_seed(42)
    return torch.randn(size=(batch_size, seq_length, vocab_size))


@pytest.fixture
def input_ids(batch_size, seq_length, vocab_size):
    torch.manual_seed(42)
    return torch.randint(0, vocab_size, size=(batch_size, seq_length))


@pytest.fixture
def labels(input_ids):
    last_tokens = torch.zeros(size=(input_ids.shape[0], 1), dtype=input_ids.dtype)
    return torch.cat([input_ids[:, 1:], last_tokens], dim=1)


@pytest.fixture
def raw_rewards_or_advantages(batch_size):
    torch.manual_seed(42)
    return torch.rand(size=(batch_size, 1))


@pytest.fixture
def policy_log_probs(batch_size, seq_length):
    torch.manual_seed(42)
    return torch.randn(size=(batch_size, seq_length))


@pytest.fixture
def old_log_probs(policy_log_probs):
    torch.manual_seed(42)
    return policy_log_probs + torch.randn_like(policy_log_probs)


@pytest.fixture
def advantages(raw_rewards_or_advantages):
    return raw_rewards_or_advantages - torch.mean(raw_rewards_or_advantages, dim=0)


@pytest.fixture
def raw_rewards(raw_rewards_or_advantages):
    return raw_rewards_or_advantages


@pytest.fixture
def tensor(logits):
    return logits


@pytest.fixture
def mask(tensor):
    torch.manual_seed(42)
    return torch.rand_like(tensor) > 0.5


@pytest.fixture
def response_mask(policy_log_probs):
    torch.manual_seed(42)
    return torch.rand_like(policy_log_probs) > 0.5


@pytest.fixture
def gradient_accumulation_steps():
    return 2


@pytest.fixture
def cliprange():
    return 0.1


@pytest.fixture
def normalize_constant():
    return 42.0
