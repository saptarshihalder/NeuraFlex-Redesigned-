"""Certificates: evidence attached to every candidate answer.

Math : the solver reasons in words AND writes a program. If the program runs and prints
       the same answer as the words, two different "modalities" agree (cross-modal
       certificate). Hard-coded programs like `print(42)` earn nothing.
Code : CodeT-style dual execution agreement. Solutions and tests are written by
       *different* members; a solution is trusted when many independent solutions behave
       identically on many independent tests.
Text : no executable check, so reliability comes from agreement across model families
       and from adversarial review (see council.py).
"""
from __future__ import annotations

import ast
import json
import math
from collections import defaultdict
from dataclasses import dataclass

from .answers import extract_choice, extract_code, extract_final, normalize, strip_think
from .sandbox import last_line, run_python


@dataclass
class Weights:
    """Log-odds contributions to a candidate's reliability (fit them with `fit_weights`)."""
    bias: float = 0.0
    cross_modal: float = 1.6
    mismatch: float = -1.2
    crash: float = -0.6
    no_answer: float = -4.0
    trivial_code: float = -0.2
    redteam_alt: float = 0.3

    def as_list(self):
        return [self.bias, self.cross_modal, self.mismatch, self.crash, self.no_answer, self.trivial_code,
                self.redteam_alt]


def _is_trivial(code: str) -> bool:
    """True for programs that only print literals (they check nothing)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    def literal(node):
        return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant)) \
            or isinstance(node, ast.Name)

    for st in tree.body:
        if isinstance(st, ast.Assign) and literal(st.value):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "id", "") == "print" \
                and all(literal(a) for a in st.value.args):
            continue
        return False
    return True


def certify(text: str, kind: str = "math", timeout: float = 5.0, n_choices: int = 4,
            run: bool = True) -> tuple[str | None, dict]:
    body = strip_think(text)
    certs: dict = {}
    if kind == "mcq":
        ans = extract_choice(body, n_choices)
        certs["nl_answer"] = ans
    else:
        nl = extract_final(body)
        certs.update(nl_answer=nl, has_code=False)
        prog = None
        if kind == "math":
            code = extract_code(body)
            if code:
                certs["has_code"] = True
                certs["trivial_code"] = _is_trivial(code)
                if run:
                    r = run_python(code, timeout=timeout)
                    certs["exec_ok"] = r.ok
                    if r.ok:
                        prog = normalize(last_line(r.stdout))
            certs["prog_answer"] = prog
            certs["cross_modal"] = bool(prog is not None and nl is not None and prog == nl
                                        and not certs.get("trivial_code"))
        ans = nl if nl is not None else prog
    certs["answer_missing"] = ans is None
    return ans, certs


def features(certs: dict, cand_kind: str = "solve") -> list[float]:
    has_both = certs.get("prog_answer") is not None and certs.get("nl_answer") is not None
    return [1.0,
            float(bool(certs.get("cross_modal"))),
            float(has_both and not certs.get("cross_modal") and not certs.get("trivial_code")),
            float(certs.get("has_code", False) and certs.get("exec_ok") is False),
            float(bool(certs.get("answer_missing"))),
            float(bool(certs.get("trivial_code"))),
            float(cand_kind == "redteam")]


def reliability(certs: dict, cand_kind: str = "solve", w: Weights | None = None) -> float:
    w = w or Weights()
    z = sum(a * b for a, b in zip(features(certs, cand_kind), w.as_list()))
    return 1.0 / (1.0 + math.exp(-z))


def fit_weights(samples: list[tuple[dict, str, bool]], epochs: int = 300, lr: float = 0.5,
                l2: float = 1e-2) -> Weights:
    """Logistic regression of 'candidate was correct' on certificate features.
    samples: (certs, candidate_kind, was_correct) from a labelled calibration set."""
    w = Weights().as_list()
    X = [features(c, k) for c, k, _ in samples]
    y = [1.0 if ok else 0.0 for _, _, ok in samples]
    n = max(1, len(X))
    for _ in range(epochs):
        g = [0.0] * len(w)
        for xi, yi in zip(X, y):
            p = 1.0 / (1.0 + math.exp(-sum(a * b for a, b in zip(xi, w))))
            for j, xj in enumerate(xi):
                g[j] += (p - yi) * xj
        w = [wj - lr * (gj / n + l2 * wj) for wj, gj in zip(w, g)]
    return Weights(*w)


# ----------------------------------------------------------------------------- code
def run_tests(solution: str, tests: list[str], timeout: float = 10.0) -> list[bool]:
    if not tests:
        return []
    lines = [solution, "", "import json as _j", "_res = []"]
    for t in tests:
        lines += ["try:", f"    {t}", "    _res.append(True)", "except BaseException:", "    _res.append(False)"]
    lines.append("print(_j.dumps(_res))")
    r = run_python("\n".join(lines), timeout=timeout)
    try:
        out = json.loads(last_line(r.stdout) or "[]")
        if isinstance(out, list) and len(out) == len(tests):
            return [bool(x) for x in out]
    except (json.JSONDecodeError, TypeError):
        pass
    return [False] * len(tests)


def codet_rank(solutions: list[str], tests: list[str], trusted: list[str] = (), timeout: float = 10.0):
    """Dual execution agreement. Returns clusters sorted by score:
    [{"members": [solution indices], "passed": n_generated_tests_passed, "score": s, "signature": str}]"""
    trusted = list(trusted)
    allt = trusted + list(tests)
    vecs = [tuple(run_tests(s, allt, timeout)) if s else tuple([False] * len(allt)) for s in solutions]
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, v in enumerate(vecs):
        if solutions[i]:
            groups[v].append(i)
    clusters = []
    for v, idx in groups.items():
        t_ok = all(v[:len(trusted)]) if trusted else True
        passed = sum(v[len(trusted):])
        score = len(idx) * (passed + 0.5) * (1.0 if t_ok else 0.01)
        clusters.append({"members": idx, "passed": passed, "trusted_ok": t_ok, "score": score,
                         "signature": "".join("1" if x else "0" for x in v)})
    return sorted(clusters, key=lambda c: -c["score"])
