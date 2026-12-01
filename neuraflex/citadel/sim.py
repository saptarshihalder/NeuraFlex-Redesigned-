"""A simulated colony for testing the council's *decision logic* (no real models).

Tasks are arithmetic problems whose truth is computable from the prompt. Each simulated
member has a skill, a family, a family-specific wrong answer (members of a family make
the SAME mistake), and a correlation rho: with probability rho a member's success on a
task is decided by a coin shared with its whole family. That is the regime where plain
majority voting fails and where the council's family saturation, program checks and
cross-family review should help. Numbers from this module say nothing about real
models; use bench.py for that.
"""
from __future__ import annotations

import random
import re

from .members import ScriptedMember

_PARSE = re.compile(r"Compute (\d+) \* (\d+) \+ (\d+)\.")


def make_task(rng: random.Random) -> tuple[str, int]:
    a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(1, 99)
    return f"Compute {a} * {b} + {c}.", a * b + c


def make_policy(family: str, skill: float, bias: int, rho: float, review: float, consistency: float = 0.3):
    def policy(prompt: str, rng: random.Random) -> str:
        a, b, c = map(int, _PARSE.search(prompt).groups())
        truth = a * b + c
        if "Proposed answer:" in prompt:  # acting as a reviewer
            prop = int(re.search(r"Proposed answer: (-?\d+)", prompt).group(1))
            judged_right = rng.random() < review
            if prop == truth:
                return "Rechecked.\nVerdict: correct" if judged_right else \
                    f"Looks off.\nVerdict: incorrect, the answer is {prop + 1}"
            if judged_right:
                return f"```python\nprint({a}*{b}+{c})\n```\nVerdict: incorrect, the answer is {truth}"
            return "Seems fine.\nVerdict: correct"
        shared = random.Random(f"{family}:{a}:{b}:{c}").random()
        u = shared if rng.random() < rho else rng.random()
        if u < skill:
            ans = truth
            expr = f"{a}*{b}+{c}" if rng.random() < 0.9 else f"{a}*{b}+{c}+{rng.randint(1, 9)}"
        else:
            ans = truth + bias
            expr = f"{a}*{b}+{c}+{bias}" if rng.random() < consistency else f"{a}*{b}+{c}+{rng.randint(11, 60)}"
        return f"Multiply, then add.\n```python\nprint({expr})\n```\nFinal answer: {ans}"
    return policy


def make_colony(seed: int = 0) -> list[ScriptedMember]:
    """Six members, four families; the biggest family is also the most correlated."""
    spec = [  # name, family, params_b, skill, bias, rho, review
        ("alpha-1", "alpha", 1.5, 0.50, 10, 0.7, 0.60),
        ("alpha-2", "alpha", 1.5, 0.50, 10, 0.7, 0.60),
        ("alpha-3", "alpha", 1.5, 0.50, 10, 0.7, 0.60),
        ("beta", "beta", 3.8, 0.60, -7, 0.5, 0.70),
        ("gamma", "gamma", 3.0, 0.55, 3, 0.5, 0.65),
        ("delta", "delta", 1.2, 0.45, -20, 0.5, 0.60),
    ]
    return [ScriptedMember(n, f, p, make_policy(f, s, b, r, rv), seed=seed) for n, f, p, s, b, r, rv in spec]
