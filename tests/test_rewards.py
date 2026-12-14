import pytest

from reasoning_rl.rewards import countdown_reward

GT = {"numbers": [96, 97, 68], "target": 125}


@pytest.mark.parametrize(
    "response, fmt, ans",
    [
        # single equation, with and without the closing tag / "= target"
        ("think...\n<answer>\n97 - 68 + 96\n</answer>", 1.0, 1.0),
        ("think...\n<answer>\n(97 - 68) + 96 = 125\n", 1.0, 1.0),
        # steps, including words before the arithmetic
        ("<answer>\nStep 1: 97 - 68 = 29\nStep 2: 29 + 96 = 125\n", 1.0, 1.0),
        ("<answer>\nStep 1: subtract: 97 - 68 = 29\nStep 2: add 96: 29 + 96 = 125.\n", 1.0, 1.0),
        # wrong value / reused or missing numbers / bad step arithmetic
        ("<answer>\n97 + 68 - 96\n", 1.0, 0.0),
        ("<answer>\n97 + 97 - 69\n", 1.0, 0.0),
        ("<answer>\nStep 1: 97 - 68 = 30\nStep 2: 30 + 95 = 125\n", 1.0, 0.0),
        ("<answer>\nStep 1: 96 + 29 = 125\n", 1.0, 0.0),
        # unparseable or missing answer
        ("<answer>\nthe answer is 125\n", 0.0, 0.0),
        ("97 - 68 + 96 = 125", 0.0, 0.0),
        ("<answer>\n2 ** 7 - 3\n", 0.0, 0.0),
    ],
)
def test_countdown_reward(response, fmt, ans):
    r = countdown_reward(response, GT)
    assert r["format_reward"] == fmt
    assert r["answer_reward"] == ans
    assert r["reward"] == ans


def test_countdown_reward_division_and_last_answer_tag():
    gt = {"numbers": [1, 2, 3], "target": 1}
    assert countdown_reward("<answer> (1 + 2) / 3 </answer>", gt)["reward"] == 1.0
    assert countdown_reward("<answer>wrong</answer> retry <answer>(1+2)/3", gt)["reward"] == 1.0
    assert countdown_reward("<answer> 3 / (2 - 2) </answer>", gt)["reward"] == 0.0


def test_countdown_reward_huge_literal():
    # float() of a 400-digit integer overflows; that is a wrong answer, not a crash
    gt = {"numbers": [1, 2, 3], "target": 6}
    assert countdown_reward("<answer>" + "9" * 400 + " - 1 - 2 - 3</answer>", gt)["reward"] == 0.0
    assert countdown_reward("<answer>" + "9" * 5000 + "</answer>", gt)["reward"] == 0.0
