"""vLLM engine for generation during training, kept in sync with the policy.

Both functions follow TRL's GRPO trainer and need vLLM's V0 engine (0.7.x).
The engine can sit on the policy's GPU if ``gpu_memory_utilization`` leaves
room for training.

Prefix caching stays off: ``load_weights`` does not clear the cache, so a
repeated prompt (the fixed validation set) would reuse KV computed by older
weights.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import torch
from transformers import PreTrainedModel


def start_vllm(
    model_id: str,
    device: str,
    seed: int,
    gpu_memory_utilization: float = 0.85,
) -> Any:
    from vllm import LLM
    from vllm.model_executor import set_random_seed as vllm_set_random_seed

    vllm_set_random_seed(seed)

    # vLLM assumes it owns the process group and the whole GPU; patch both checks.
    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None,
    )
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,
            dtype=torch.bfloat16,
            enable_prefix_caching=False,
            gpu_memory_utilization=gpu_memory_utilization,
        )


def sync_weights(policy: PreTrainedModel, llm: Any) -> None:
    """Copy the policy's current weights into the engine.

    From https://github.com/huggingface/trl/blob/22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py#L670
    """
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())
