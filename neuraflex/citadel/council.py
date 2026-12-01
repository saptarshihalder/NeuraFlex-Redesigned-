"""The Citadel council: adaptive, adversarial, certificate-weighted deliberation.

Round 1  a few cheap attempts, picked by the market (diverse families).
Stop?    if the leading answer has high posterior AND support from >= 2 model families
         (or >= 2 independent program checks) AND nobody refuted it.
Round r  (a) red-team court: reviewers from *other* families attack the leader;
         (b) fresh attempts that first read the desk brief (attempts, refutations, dead ends).
Settle   the market pays members whose answers survived, scaled by the final confidence.

Posterior over answers:
    E(a) = sum over families f of ( sum of reliabilities of f's candidates for a ) ** s
           + endorsements - refute_penalty * (#families refuting a)
    P(a) proportional to E(a) ** gamma, with an "unknown answer" pseudo-mass
s < 1 saturates agreement *inside* a family (copies of one model share mistakes), so
two families agreeing outweigh five samples of one model.
"""
from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .answers import extract_asserts, extract_code, parse_verdict
from .desk import Candidate, Desk
from .library import Library
from .market import Market
from .members import Member, estimate_tokens
from .prompts import REDTEAM, REVISE_CODE, SOLVE_CODE, TESTGEN, raw_prompt, solve_prompt
from .verify import Weights, certify, codet_rank, reliability, run_tests


@dataclass
class CitadelConfig:
    first_round: int = 3
    per_round: int = 4
    max_rounds: int = 3
    redteam: int = 2
    redteam_top: int = 1
    stop_confidence: float = 0.8
    min_families: int = 2
    budget_gflops: float | None = None
    temperature: float = 0.7
    max_tokens: int = 1024
    exec_timeout: float = 5.0
    family_saturation: float = 0.5
    sharpness: float = 2.0
    unknown_mass: float = 0.9
    refute_penalty: float = 0.6
    endorse_weight: float = 0.6
    library_k: int = 3
    use_library_for: tuple = ("qa", "mcq")
    tabu: bool = True
    parallel: int = 8
    code_tests_per_member: int = 5


@dataclass
class Verdict:
    answer: str | None
    confidence: float
    rounds: int
    gflops: float
    calls: int
    kind: str
    posterior: dict = field(default_factory=dict)
    desk: Desk | None = None
    used: Counter = field(default_factory=Counter)


class Citadel:
    def __init__(self, members: list[Member], config: CitadelConfig | None = None, market: Market | None = None,
                 library: Library | None = None, weights: Weights | None = None, log_dir: str | None = None):
        assert members, "the council needs at least one member"
        self.members = list(members)
        self.cfg = config or CitadelConfig()
        self.market = market or Market(self.members)
        self.library = library
        self.weights = weights or Weights()
        self.log_dir = log_dir
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    # ------------------------------------------------------------ accounting
    def _total(self) -> float:
        return sum(m.spent_gflops() for m in self.members)

    def _calls(self) -> int:
        return sum(m.usage.calls for m in self.members)

    def _max_tokens(self, m: Member) -> int:
        return m.max_tokens or self.cfg.max_tokens

    def _affordable(self, m: Member, prompt: str, n: int, start: float) -> int:
        if self.cfg.budget_gflops is None:
            return n
        per = m.gflops(estimate_tokens(prompt) + self._max_tokens(m) // 2)
        left = self.cfg.budget_gflops - (self._total() - start)
        return max(0, min(n, int(left // max(per, 1e-9))))

    def _ask_many(self, jobs: list[tuple[Member, str, int]], desk: Desk, start: float,
                  temperature: float | None = None) -> list[list[str]]:
        """Run jobs; one thread per member (keeps each member's calls ordered), members in parallel."""
        temp = self.cfg.temperature if temperature is None else temperature
        sized = [(m, p, self._affordable(m, p, n, start)) for m, p, n in jobs]
        by_member: dict[str, list[int]] = defaultdict(list)
        for i, (m, _, n) in enumerate(sized):
            if n > 0:
                by_member[m.name].append(i)
        results: list[list[str]] = [[] for _ in sized]

        def work(idxs):
            for i in idxs:
                m, p, n = sized[i]
                try:
                    t = temp if m.temperature is None else m.temperature
                    results[i] = m.generate(p, n=n, temperature=t, max_tokens=self._max_tokens(m))
                except Exception as e:  # a dead server must not kill the council
                    desk.post("error", member=m.name, error=f"{type(e).__name__}: {e}"[:300])

        groups = list(by_member.values())
        if len(groups) <= 1 or self.cfg.parallel <= 1:
            for g in groups:
                work(g)
        else:
            with ThreadPoolExecutor(max_workers=min(self.cfg.parallel, len(groups))) as ex:
                list(ex.map(work, groups))
        return results

    # ------------------------------------------------------------ posterior
    def posterior(self, desk: Desk) -> tuple[dict, float, str | None]:
        cfg = self.cfg
        support: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for c in desk.candidates:
            if c.answer is not None:
                support[c.answer][c.family] += c.reliability
        for ans, ends in desk.endorsements.items():
            for e in ends:
                support[ans][e["family"]] += cfg.endorse_weight
        if not support:
            return {}, 0.0, None
        E = {}
        for a, fams in support.items():
            e = sum(v ** cfg.family_saturation for v in fams.values())
            e -= cfg.refute_penalty * len({r["family"] for r in desk.refutations.get(a, [])})
            E[a] = max(e, 1e-3)
        Z = sum(e ** cfg.sharpness for e in E.values()) + cfg.unknown_mass ** cfg.sharpness
        P = {a: e ** cfg.sharpness / Z for a, e in E.items()}
        top = max(P, key=P.get)
        return P, P[top], top

    def _should_stop(self, desk: Desk, top: str | None, conf: float) -> bool:
        if top is None:
            return False
        n_fams_total = len({m.family for m in self.members})
        need = min(self.cfg.min_families, n_fams_total)
        certified = sum(bool(c.certs.get("cross_modal")) for c in desk.by_answer().get(top, []))
        return (conf >= self.cfg.stop_confidence
                and (len(desk.families_for(top)) >= need or certified >= 2)
                and not desk.refutations.get(top))

    # ------------------------------------------------------------ solve
    def solve(self, question: str, kind: str = "math", domain: str | None = None,
              choices: list[str] | None = None, tests: list[str] | None = None,
              entry_point: str | None = None) -> Verdict:
        log = None
        if self.log_dir:
            log = os.path.join(self.log_dir, hashlib.sha1(question.encode()).hexdigest()[:16] + ".jsonl")
        desk = Desk(question, kind, log)
        if kind == "code":
            return self._solve_code(question, desk, domain or "code", tests or [], entry_point)
        return self._solve_answer(question, desk, kind, domain or kind, choices)

    def _gather(self, desk, members, prompt, kind, cand_kind, round_, start, n_choices):
        """`prompt` is the full council prompt; members with prompt_style="raw" get the bare
        problem instead (single-turn specialists: a fresh independent attempt every round)."""
        raw = raw_prompt(desk.question, kind)
        jobs = [(m, raw if (m.prompt_style == "raw" and raw) else prompt, n) for m, n in _count(members)]
        outs = self._ask_many(jobs, desk, start)
        for (m, _, _), texts in zip(jobs, outs):
            for t in texts:
                if self.cfg.tabu and desk.is_tabu(t):
                    desk.post("tabu_skip", member=m.name, round=round_)
                    continue
                ans, certs = certify(t, kind, self.cfg.exec_timeout, n_choices)
                desk.add(Candidate(ans, t, m.name, m.family, round_, cand_kind, certs,
                                   reliability(certs, cand_kind, self.weights)))

    def _solve_answer(self, question, desk, kind, domain, choices) -> Verdict:
        cfg = self.cfg
        start, calls0 = self._total(), self._calls()
        used0 = Counter({m.name: m.usage.calls for m in self.members})
        notes = self.library.notes(question, cfg.library_k) if self.library and kind in cfg.use_library_for else ""
        n_choices = len(choices) if choices else 4

        self._gather(desk, self.market.pick(domain, cfg.first_round, role="solve", kind=kind),
                     solve_prompt(question, kind, notes, choices),
                     kind, "solve", 1, start, n_choices)
        P, conf, top = self.posterior(desk)
        desk.post("round_end", round=1, top=top, confidence=round(conf, 4))
        r = 1
        while not self._should_stop(desk, top, conf) and r < cfg.max_rounds and self._has_budget(start):
            r += 1
            for ans in [a for a, _ in sorted(P.items(), key=lambda kv: -kv[1])[:cfg.redteam_top]]:
                self._court(desk, question, kind, domain, ans, r, start, n_choices)
            brief = desk.brief()
            self._gather(desk, self.market.pick(domain, cfg.per_round, role="solve", kind=kind),
                         solve_prompt(question, kind, notes, choices, brief=brief), kind, "revise", r, start, n_choices)
            P, conf, top = self.posterior(desk)
            desk.post("round_end", round=r, top=top, confidence=round(conf, 4))

        self._settle(desk, domain, top, conf)
        used = Counter({m.name: m.usage.calls - used0[m.name] for m in self.members})
        return Verdict(top, conf, r, self._total() - start, self._calls() - calls0, kind, P, desk, +used)

    def _court(self, desk, question, kind, domain, ans, round_, start, n_choices):
        cands = desk.by_answer().get(ans, [])
        if not cands:
            return
        best = max(cands, key=lambda c: c.reliability)
        judges = self.market.pick(f"{domain}:review", self.cfg.redteam, exclude_families=desk.families_for(ans),
                                  role="review", kind=kind)
        prompt = REDTEAM.format(question=question, solution=best.text[-3000:], answer=ans)
        outs = self._ask_many([(j, prompt, n) for j, n in _count(judges)], desk, start, temperature=0.3)
        for (j, _), texts in zip(_count(judges), outs):
            for t in texts:
                verdict, alt = parse_verdict(t)
                if kind == "mcq" and alt:
                    alt = alt.upper()[:1]
                if verdict == "correct":
                    desk.endorse(ans, j.name, j.family, round_)
                elif verdict == "incorrect":
                    desk.refute(ans, j.name, j.family, reason=t.strip()[-300:], round_=round_)
                    if alt and alt != ans:
                        a2, certs = certify(t, kind, self.cfg.exec_timeout, n_choices)
                        if a2 != alt:
                            certs = {"nl_answer": alt, "answer_missing": False}
                        desk.add(Candidate(alt, t, j.name, j.family, round_, "redteam", certs,
                                           reliability(certs, "redteam", self.weights)))
        refuters = {r["family"] for r in desk.refutations.get(ans, [])}
        endorsers = {e["family"] for e in desk.endorsements.get(ans, [])}
        if len(refuters) >= 2 and len(refuters) > len(endorsers):
            desk.bury(best.text, ans, f"refuted by {len(refuters)} reviewer families")

    def _has_budget(self, start: float) -> bool:
        return self.cfg.budget_gflops is None or (self._total() - start) < self.cfg.budget_gflops

    def _settle(self, desk: Desk, domain: str, top: str | None, conf: float):
        if top is None:
            return
        for c in desk.candidates:
            self.market.update(c.member, domain, 1.0 if c.answer == top else 0.0, weight=conf)
        for ans, refs in desk.refutations.items():
            for rf in refs:  # a refutation of the eventual winner was a bad review
                self.market.update(rf["member"], f"{domain}:review", 0.0 if ans == top else 1.0, weight=conf)
        for ans, ends in desk.endorsements.items():
            for e in ends:
                self.market.update(e["member"], f"{domain}:review", 1.0 if ans == top else 0.0, weight=conf)
        desk.post("settled", answer=top, confidence=round(conf, 4))

    # ------------------------------------------------------------ code
    def _solve_code(self, question, desk, domain, trusted, entry_point) -> Verdict:
        cfg = self.cfg
        start, calls0 = self._total(), self._calls()
        used0 = Counter({m.name: m.usage.calls for m in self.members})
        entry = entry_point or "solution"
        solutions: list[tuple[str, Member]] = []
        tests: list[str] = []
        test_owner: dict[str, str] = {}
        r, failures = 0, ""
        clusters, conf = [], 0.0
        while r < cfg.max_rounds and self._has_budget(start):
            r += 1
            solvers = self.market.pick(domain, cfg.first_round if r == 1 else cfg.per_round, role="solve", kind="code")
            fams = {m.family for m in solvers}
            testers = self.market.pick(f"{domain}:tests", max(1, cfg.redteam), exclude_families=fams,
                                       role="tests", kind="code")
            sp = SOLVE_CODE.format(question=question) if r == 1 else REVISE_CODE.format(question=question, failures=failures)
            tp = TESTGEN.format(n=cfg.code_tests_per_member, entry=entry, question=question)
            sj, tj = _count(solvers), _count(testers)
            outs = self._ask_many([(m, sp, n) for m, n in sj] + [(m, tp, n) for m, n in tj], desk, start)
            for (m, _), texts in zip(sj, outs[:len(sj)]):
                for t in texts:
                    code = extract_code(t) or ""
                    if code:
                        solutions.append((code, m))
            for (m, _), texts in zip(tj, outs[len(sj):]):
                for t in texts:
                    for a in extract_asserts(t, entry_point):
                        if a not in test_owner and len(tests) < 40:
                            tests.append(a)
                            test_owner[a] = m.name
            if not solutions:
                continue
            clusters = codet_rank([s for s, _ in solutions], tests, trusted, timeout=cfg.exec_timeout * 2)
            scores = [c["score"] ** cfg.sharpness for c in clusters]
            conf = scores[0] / (sum(scores) + 1e-9)
            top = clusters[0]
            desk.post("round_end", round=r, top=top["signature"], confidence=round(conf, 4),
                      clusters=[(c["signature"], len(c["members"]), c["passed"]) for c in clusters[:5]])
            top_fams = {solutions[i][1].family for i in top["members"]}
            if conf >= cfg.stop_confidence and (len(top["members"]) >= 2 or len(top_fams) >= 2) and top["trusted_ok"]:
                break
            rep = solutions[top["members"][0]][0]
            failed = [t for t, ok in zip(tests, run_tests(rep, tests, cfg.exec_timeout * 2)) if not ok]
            failures = "\n".join(failed[:6]) or "(no failing tests recorded; make the solution more robust)"

        if not solutions:
            return Verdict(None, 0.0, r, self._total() - start, self._calls() - calls0, "code", {}, desk)
        top = clusters[0]
        winner = solutions[top["members"][0]][0]
        for i, (code, m) in enumerate(solutions):
            desk.add(Candidate(clusters[0]["signature"] if i in top["members"] else None, code, m.name, m.family, 0,
                               "solve", {"cluster_rank": next(k for k, c in enumerate(clusters) if i in c["members"])},
                               1.0 if i in top["members"] else 0.0))
            self.market.update(m.name, domain, 1.0 if i in top["members"] else 0.0, weight=conf)
        if tests:
            verdicts = dict(zip(tests, run_tests(winner, tests, cfg.exec_timeout * 2)))
            for t, owner in test_owner.items():
                self.market.update(owner, f"{domain}:tests", 1.0 if verdicts.get(t) else 0.0, weight=conf)
        desk.post("settled", answer=top["signature"], confidence=round(conf, 4))
        used = Counter({m.name: m.usage.calls - used0[m.name] for m in self.members})
        post = {c["signature"]: s for c, s in zip(clusters, [c["score"] for c in clusters])}
        return Verdict(winner, conf, r, self._total() - start, self._calls() - calls0, "code", post, desk, +used)


def _count(members: list[Member]) -> list[tuple[Member, int]]:
    """Merge repeated picks of one member into a single call with n samples (order preserved)."""
    order, counts = [], Counter()
    for m in members:
        if m.name not in counts:
            order.append(m)
        counts[m.name] += 1
    return [(m, counts[m.name]) for m in order]
