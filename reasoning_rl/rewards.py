"""Rewards: answer equivalence for math problems, and a rule-based Countdown checker.

Countdown answers are read from the text after the last ``<answer>`` tag (vLLM
strips the ``</answer>`` stop string). An answer may be a single equation or a
list of ``Step X: a op b = c`` lines. As in TinyZero, which the dataset comes
from, every given number must be used exactly once.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Any

from reasoning_rl.math_grader import question_only_reward_fn as math_reward

__all__ = ["countdown_reward", "math_reward"]

_ARITH = re.compile(r"^[\d+\-*/().\s]+$")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STEP = re.compile(r"^\s*Step\s*\d+\s*:\s*(.*)$", re.IGNORECASE)
# Trailing "<expr> = <value>" of a step line, ignoring any words before it.
_STEP_EQ = re.compile(r"([\d+\-*/().\s]+)=\s*(-?\d+(?:\.\d+)?)\s*\.?\s*$")
_TOL = 1e-6


def _safe_eval(expr: str) -> float | None:
    """Evaluate +, -, *, / over numbers; None for anything else."""
    if not _ARITH.match(expr):
        return None
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError):  # ValueError: integer literal past Python's digit limit
        return None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise ZeroDivisionError
                return a / b
        raise ValueError("unsupported expression")

    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, OverflowError, RecursionError):  # e.g. float() of a 400-digit literal
        return None


def _key(x: float) -> float:
    return round(x, 6)


def _numbers_in(expr: str) -> Counter:
    return Counter(_key(float(n)) for n in _NUMBER.findall(expr))


def _extract_answer(response: str) -> str | None:
    if "<answer>" not in response:
        return None
    answer = response.rsplit("<answer>", 1)[1].split("</answer>", 1)[0].strip()
    return answer or None


def _check_steps(lines: list[str], numbers: list[int], target: float) -> tuple[bool, bool]:
    """(well_formed, correct) for "Step X: a op b = c" lines.

    Each step consumes its operands from a pool (given numbers plus earlier
    results) and adds its result; a correct answer leaves only the target.
    """
    pool = Counter(_key(float(n)) for n in numbers)
    for body in lines:
        m = _STEP_EQ.search(body)
        if m is None:
            return False, False
        lhs_val = _safe_eval(m.group(1))
        if lhs_val is None:
            return False, False
        if abs(lhs_val - float(m.group(2))) > _TOL:
            return True, False
        used = _numbers_in(m.group(1))
        if any(pool[k] < c for k, c in used.items()):
            return True, False
        pool -= used
        pool[_key(lhs_val)] += 1
    return True, pool == Counter({_key(target): 1})


def _check_equation(answer: str, numbers: list[int], target: float) -> tuple[bool, bool]:
    """(well_formed, correct) for a single equation, e.g. "(1 + 2) / 3" or "... = 1"."""
    expr = " ".join(answer.split())
    well_formed = False
    want = Counter(_key(float(n)) for n in numbers)
    for side in expr.split("="):
        value = _safe_eval(side)
        if value is None:
            continue
        well_formed = True
        if _numbers_in(side) == want and abs(value - target) <= _TOL:
            return True, True
    return well_formed, False


def countdown_reward(response: str, ground_truth: Any) -> dict[str, float]:
    """Score a response against {"numbers": [...], "target": int}.

    format_reward: the answer parses as steps or an equation.
    answer_reward (= reward): it reaches the target using each number once.
    """
    numbers = [int(n) for n in ground_truth["numbers"]]
    target = float(ground_truth["target"])

    answer = _extract_answer(response)
    if answer is None:
        well_formed, correct = False, False
    else:
        steps = [m.group(1) for line in answer.splitlines() if (m := _STEP.match(line))]
        if steps:
            well_formed, correct = _check_steps(steps, numbers, target)
        else:
            well_formed, correct = _check_equation(answer, numbers, target)

    answer_reward = 1.0 if correct else 0.0
    return {
        "format_reward": 1.0 if well_formed else 0.0,
        "answer_reward": answer_reward,
        "reward": answer_reward,
    }
