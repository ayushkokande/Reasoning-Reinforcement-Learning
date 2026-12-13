import pytest
import torch

from reasoning_rl.policy import masked_mean, masked_sum, response_log_probs, token_entropy, tokenize_pairs

DIMS = {"dim0": 0, "dim1": 1, "dimlast": -1, "dimNone": None}


def test_tokenize_pairs(numpy_snapshot, prompt_strs, output_strs, tokenizer):
    numpy_snapshot.assert_match(tokenize_pairs(prompt_strs, output_strs, tokenizer))


def test_tokenize_pairs_masks_only_the_response(tokenizer):
    out = tokenize_pairs(["What is 2 + 2?"], [" 4"], tokenizer, return_attention_mask=True)
    n_response = len(tokenizer.encode(" 4", add_special_tokens=False))
    assert int(out["response_mask"].sum()) == n_response
    assert out["labels"][0][out["response_mask"][0]].tolist() == tokenizer.encode(" 4", add_special_tokens=False)
    assert out["attention_mask"].all()


def test_token_entropy(numpy_snapshot, logits):
    numpy_snapshot.assert_match(token_entropy(logits))


def test_response_log_probs(numpy_snapshot, model, input_ids, labels):
    model.eval()
    with torch.inference_mode():
        out = response_log_probs(model, input_ids, labels, with_entropy=True)
    numpy_snapshot.assert_match(out)


@pytest.mark.parametrize("name", DIMS)
def test_masked_mean(numpy_snapshot, tensor, mask, name):
    numpy_snapshot.assert_match(masked_mean(tensor, mask, dim=DIMS[name]), test_name=f"test_masked_mean_{name}")


@pytest.mark.parametrize("name", DIMS)
def test_masked_sum(numpy_snapshot, tensor, mask, normalize_constant, name):
    out = masked_sum(tensor, mask, dim=DIMS[name], divisor=normalize_constant)
    numpy_snapshot.assert_match(out, test_name=f"test_masked_sum_{name}")


def test_masked_mean_of_empty_mask_is_zero():
    assert masked_mean(torch.ones(2, 3), torch.zeros(2, 3)).item() == 0.0
