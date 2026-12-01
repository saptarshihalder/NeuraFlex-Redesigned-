"""Compute market: Thompson sampling over (member, domain) success rates.

Each member keeps a Beta posterior per domain of "how often its answers survive the
council". Samples go to members whose posterior draw, divided by cost^rho, is highest,
with a cap on any one family's share, so the council stays diverse. Rewards are
fractional (weighted by the council's confidence), so uncertain verdicts teach little.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict

from .members import Member


class Market:
    def __init__(self, members: list[Member], prior: tuple[float, float] = (1.0, 1.0),
                 cost_exponent: float = 0.5, max_family_share: float = 0.5, seed: int = 0):
        self.members = list(members)
        self.prior = prior
        self.rho = cost_exponent
        self.max_share = max_family_share
        self.rng = random.Random(seed)
        self.ab: dict[tuple[str, str], list[float]] = defaultdict(lambda: list(self.prior))

    def pick(self, domain: str, k: int, exclude_families: set[str] | None = None,
             role: str | None = None, kind: str | None = None) -> list[Member]:
        """k members for `role` on a `kind` of task. Specialists are only asked to do what
        they are configured for; family exclusion is dropped before role/kind limits are."""
        able = [m for m in self.members if m.can(role, kind)] or [m for m in self.members if m.can(role)] \
            or list(self.members)
        pool = [m for m in able if not exclude_families or m.family not in exclude_families] or able
        n_fams = len({m.family for m in pool})
        cap = k if n_fams <= 1 else max(1, math.ceil(k * self.max_share))
        chosen: list[Member] = []
        fam = Counter()
        while len(chosen) < k:
            best, best_v = None, -1.0
            for m in pool:
                if fam[m.family] >= cap:
                    continue
                a, b = self.ab[(m.name, domain)]
                v = self.rng.betavariate(a, b) / (max(m.params_b, 0.05) ** self.rho)
                if v > best_v:
                    best, best_v = m, v
            if best is None:  # every family at its cap: relax
                fam.clear()
                continue
            chosen.append(best)
            fam[best.family] += 1
        return chosen

    def update(self, member: str, domain: str, reward: float, weight: float = 1.0):
        reward = min(1.0, max(0.0, reward))
        ab = self.ab[(member, domain)]
        ab[0] += weight * reward
        ab[1] += weight * (1 - reward)

    def mean(self, member: str, domain: str) -> float:
        a, b = self.ab[(member, domain)]
        return a / (a + b)

    def leaderboard(self, domain: str) -> list[tuple[str, float]]:
        return sorted(((m.name, self.mean(m.name, domain)) for m in self.members), key=lambda x: -x[1])

    def to_json(self) -> str:
        return json.dumps({f"{m}|{d}": v for (m, d), v in self.ab.items()})

    def load_json(self, s: str):
        for k, v in json.loads(s).items():
            m, d = k.split("|", 1)
            self.ab[(m, d)] = list(v)
