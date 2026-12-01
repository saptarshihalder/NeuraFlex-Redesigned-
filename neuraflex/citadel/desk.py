"""The desk: the council's shared, append-only blackboard for one question.

Borrowed from the public research swarms: every attempt is a candidate with evidence,
refutations are kept, endorsements are kept, and failed approaches go to a graveyard
that later attempts are steered away from (tabu search for reasoning).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field

_P = (1 << 61) - 1


class MinHasher:
    """MinHash over word 3-grams: near-duplicate detection in O(k) per comparison."""

    def __init__(self, k: int = 64, shingle: int = 3, seed: int = 7):
        import random
        rng = random.Random(seed)
        self.k, self.s = k, shingle
        self.ab = [(rng.randrange(1, _P), rng.randrange(0, _P)) for _ in range(k)]

    def signature(self, text: str) -> tuple:
        words = re.findall(r"\w+", (text or "").lower())
        if len(words) < self.s:
            words = words + ["<pad>"] * (self.s - len(words))
        shingles = {" ".join(words[i:i + self.s]) for i in range(len(words) - self.s + 1)}
        hs = [int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little") for x in shingles]
        return tuple(min((a * h + b) % _P for h in hs) for a, b in self.ab)

    @staticmethod
    def similarity(a: tuple, b: tuple) -> float:
        return sum(x == y for x, y in zip(a, b)) / max(1, len(a))


@dataclass
class Candidate:
    answer: str | None
    text: str
    member: str
    family: str
    round: int
    kind: str = "solve"            # solve | revise | redteam
    certs: dict = field(default_factory=dict)
    reliability: float = 0.5


class Desk:
    def __init__(self, question: str, kind: str = "math", log_path: str | None = None,
                 tabu_threshold: float = 0.85):
        self.question, self.kind, self.log_path = question, kind, log_path
        self.tabu_threshold = tabu_threshold
        self.hasher = MinHasher()
        self.candidates: list[Candidate] = []
        self.refutations: dict[str, list[dict]] = defaultdict(list)
        self.endorsements: dict[str, list[dict]] = defaultdict(list)
        self.graveyard: list[dict] = []
        self.events: list[dict] = []
        self.post("open", question=question, kind=kind)

    # ------------------------------------------------------------ log
    def post(self, type_: str, **data):
        ev = {"t": round(time.time(), 3), "type": type_, **data}
        self.events.append(ev)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(ev, default=str) + "\n")

    # ------------------------------------------------------------ work
    def add(self, c: Candidate):
        self.candidates.append(c)
        self.post("candidate", member=c.member, family=c.family, round=c.round, kind=c.kind,
                  answer=c.answer, reliability=round(c.reliability, 3), certs=c.certs)

    def refute(self, answer: str, member: str, family: str, reason: str = "", round_: int = 0):
        self.refutations[answer].append({"member": member, "family": family, "reason": reason[:300]})
        self.post("refute", answer=answer, member=member, family=family, round=round_, reason=reason[:300])

    def endorse(self, answer: str, member: str, family: str, round_: int = 0):
        self.endorsements[answer].append({"member": member, "family": family})
        self.post("endorse", answer=answer, member=member, family=family, round=round_)

    def bury(self, text: str, answer: str | None, reason: str):
        self.graveyard.append({"sig": self.hasher.signature(text), "answer": answer, "reason": reason[:200],
                               "summary": (text or "")[:160].replace("\n", " ")})
        self.post("dead", answer=answer, reason=reason[:200])

    def is_tabu(self, text: str) -> bool:
        if not self.graveyard:
            return False
        sig = self.hasher.signature(text)
        return any(MinHasher.similarity(sig, g["sig"]) >= self.tabu_threshold for g in self.graveyard)

    # ------------------------------------------------------------ views
    def by_answer(self) -> dict[str, list[Candidate]]:
        out: dict[str, list[Candidate]] = defaultdict(list)
        for c in self.candidates:
            if c.answer is not None:
                out[c.answer].append(c)
        return out

    def families_for(self, answer: str) -> set[str]:
        fams = {c.family for c in self.candidates if c.answer == answer}
        return fams | {e["family"] for e in self.endorsements.get(answer, [])}

    def brief(self, top: int = 4, max_chars: int = 1600) -> str:
        """Compact summary that later rounds read before trying again."""
        groups = sorted(self.by_answer().items(), key=lambda kv: -sum(c.reliability for c in kv[1]))
        lines = ["Attempts so far (answer: evidence):"]
        for ans, cs in groups[:top]:
            fams = len({c.family for c in cs})
            checked = sum(bool(c.certs.get("cross_modal")) for c in cs)
            refs = self.refutations.get(ans, [])
            line = f"- {ans}: {len(cs)} attempt(s) from {fams} model famil{'y' if fams == 1 else 'ies'}"
            if checked:
                line += f"; program check agreed {checked}x"
            if refs:
                line += f"; REFUTED by {len(refs)} reviewer(s): " + "; ".join(r["reason"][:80] for r in refs[:2])
            lines.append(line)
        if self.graveyard:
            lines.append("Dead ends (do not repeat):")
            for g in self.graveyard[-3:]:
                lines.append(f"- {g['summary'][:120]} ({g['reason'][:60]})")
        text = "\n".join(lines)
        return text[:max_chars]

    def to_dict(self) -> dict:
        return {"question": self.question, "kind": self.kind,
                "candidates": [asdict(c) for c in self.candidates],
                "refutations": dict(self.refutations), "endorsements": dict(self.endorsements),
                "graveyard": [{k: v for k, v in g.items() if k != "sig"} for g in self.graveyard],
                "events": self.events}
