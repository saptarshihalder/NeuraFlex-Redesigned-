"""Answer extraction and normalisation (math, short answer, multiple choice, code)."""
from __future__ import annotations

import re
from fractions import Fraction

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    """Drop <think>...</think> blocks emitted by reasoning models (keep the final part)."""
    if not text:
        return ""
    out = _THINK.sub("", text)
    if "</think>" in out:  # unterminated opening tag: keep what follows the last close
        out = out.rsplit("</think>", 1)[1]
    return out


def _boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    while idx != -1:
        j = text.find("{", idx)
        if j == -1:
            break
        depth = 0
        for k in range(j, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    return text[j + 1:k]
        idx = text.rfind("\\boxed", 0, idx)
    return None


def _as_number(s: str) -> str | None:
    t = s.replace(",", "").rstrip("%")
    t = re.sub(r"^\((-?[\d.]+)\)/\((-?[\d.]+)\)$", r"\1/\2", t)
    try:
        if re.fullmatch(r"[-+]?\d+(\.\d+)?", t) or re.fullmatch(r"[-+]?\d+/\d+", t):
            f = Fraction(t)
        else:
            return None
    except (ValueError, ZeroDivisionError):
        return None
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def normalize(ans) -> str | None:
    """Canonical form so that '1/2', '0.5', '\\frac{1}{2}' and '$0.50' compare equal."""
    if ans is None:
        return None
    s = str(ans).strip().strip(" .;:")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    for junk in ("\\!", "$", "\\,", "\\left", "\\right", "\\%"):
        s = s.replace(junk, "")
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\s+", "", s)
    if not s:
        return None
    num = _as_number(s)
    return num if num is not None else s.lower()


_FINAL = re.compile(r"(?:final answer\s*(?:is)?\s*[:=]?|the answer is\s*:?|answer\s*[:=])\s*\$?([^\n$]+)", re.I)
_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def _leading_number(cand: str) -> str | None:
    """'42 apples' -> '42', '$18.' -> '18'; but '2x+1' stays an expression (returns None)."""
    m = _NUM.match(cand)
    if not m:
        return None
    rest = cand[m.end():]
    return m.group(0) if (not rest or rest[0] in " \t.,;:)*") else None


def extract_final(text: str) -> str | None:
    """Final answer from a solution: \\boxed{}, 'Final answer: x', '#### x', else the last number."""
    if not text:
        return None
    body = strip_think(text)
    b = _boxed(body)
    if b is not None:
        return normalize(b)
    m = _FINAL.findall(body)
    if m:
        cand = m[-1].strip().strip("*").strip()
        b = _boxed(cand)
        if b is not None:
            return normalize(b)
        lead = _leading_number(cand)
        return normalize(lead if lead is not None else cand)
    m = re.findall(r"####\s*([^\n]+)", body)
    if m:
        lead = _leading_number(m[-1].strip())
        return normalize(lead if lead is not None else m[-1])
    nums = _NUM.findall(body)
    return normalize(nums[-1]) if nums else None


def extract_choice(text: str, n_choices: int = 4) -> str | None:
    """Multiple-choice letter: 'Answer: C', '(C)', or the last standalone capital letter."""
    if not text:
        return None
    body = strip_think(text)
    letters = "ABCDEFGHIJ"[:n_choices]
    m = re.findall(rf"answer\s*(?:is)?\s*[:=]?\s*\(?([{letters}])\)?\b", body, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\(([{letters}])\)|\b([{letters}])\b", body)
    picks = [a or b for a, b in m]
    return picks[-1] if picks else None


def extract_code(text: str) -> str | None:
    """Last fenced code block (```python ... ``` or ``` ... ```)."""
    if not text:
        return None
    body = strip_think(text)
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", body, re.S)
    return blocks[-1].strip() if blocks else None


def extract_asserts(text: str, entry_point: str | None = None) -> list[str]:
    """Assert statements from generated tests (optionally only those that call entry_point)."""
    code = extract_code(text) or text or ""
    out = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("assert ") and (entry_point is None or entry_point in s):
            out.append(s)
    return out


def parse_verdict(text: str) -> tuple[str | None, str | None]:
    """'Verdict: correct' / 'Verdict: incorrect, the answer is X' -> (verdict, alternative)."""
    if not text:
        return None, None
    body = strip_think(text)
    m = re.findall(r"verdict\s*[:=]\s*(correct|incorrect)([^\n]*)", body, re.I)
    if not m:
        return None, None
    verdict, rest = m[-1][0].lower(), m[-1][1]
    alt = None
    if verdict == "incorrect":
        a = re.search(r"answer\s*(?:is|should be|=|:)\s*\$?([^\n$]+)", rest, re.I)
        if a:
            alt = extract_final("Final answer: " + a.group(1))
    return verdict, alt
