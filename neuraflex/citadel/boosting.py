"""Colony boosting: train each member on the council's *residual* errors.

A council's weakness is correlated mistakes. AdaBoost's answer is to train each new
learner on what the ensemble got wrong. Here every confidently settled question
becomes a supervised example (the best certified solution), and it is routed to:

    members that answered wrong      weight 1 + difficulty   (they need it most)
    members of a family that missed  +0.5                    (fix family blind spots)
    members that never tried         0.5 * difficulty        (cheap coverage on hard items)
    members that already got it      eps                     (little to learn)

Over generations members drift apart into complementary specialists, which is exactly
what makes their agreement informative. Output is plain SFT JSONL per member
({"prompt", "completion", "weight"}), usable with any trainer (TRL, axolotl, our train.py).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field

from .members import Member
from .prompts import solve_prompt


@dataclass
class Record:
    question: str
    kind: str
    final: str | None
    confidence: float
    candidates: list = field(default_factory=list)  # desk Candidates
    choices: list | None = None


def record_from_verdict(question: str, verdict, choices=None) -> Record:
    return Record(question, verdict.kind, verdict.answer, verdict.confidence,
                  list(verdict.desk.candidates) if verdict.desk else [], choices)


def assign(records: list[Record], members: list[Member], min_conf: float = 0.8, eps: float = 0.05,
           truth: dict[str, str] | None = None) -> dict[str, list[dict]]:
    """Route settled questions to the members that need them. If `truth` (question ->
    gold answer) is given, it overrides the council's verdict (supervised mode)."""
    fam_of = {m.name: m.family for m in members}
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        final = (truth or {}).get(r.question, r.final)
        if final is None or (truth is None and r.confidence < min_conf):
            continue
        sols = [c for c in r.candidates if c.kind != "redteam"] or r.candidates
        right = [c for c in sols if c.answer == final]
        if not right:
            continue
        teacher = max(right, key=lambda c: (bool(c.certs.get("cross_modal")), c.reliability, -len(c.text)))
        tried = {c.member for c in sols}
        right_members = {c.member for c in right}
        wrong_members = tried - right_members
        missed_fams = {fam_of.get(c.member) for c in sols if c.member in wrong_members} - \
                      {fam_of.get(c.member) for c in right}
        difficulty = 1.0 - len(right) / max(1, len(sols))
        prompt = solve_prompt(r.question, r.kind, choices=r.choices)
        weight_scale = r.confidence if truth is None else 1.0
        for m in members:
            if m.name in wrong_members:
                w = 1.0 + difficulty
            elif m.name not in tried:
                w = 0.5 * difficulty
            else:
                w = eps
            if m.family in missed_fams:
                w += 0.5
            w *= weight_scale
            if w > 0:
                out[m.name].append({"prompt": prompt, "completion": teacher.text, "weight": round(w, 4),
                                    "teacher": teacher.member, "answer": final})
    return out


def write_jsonl(assignments: dict[str, list[dict]], out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, rows in assignments.items():
        path = os.path.join(out_dir, f"{name.replace('/', '_')}.jsonl")
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        paths[name] = path
    return paths
