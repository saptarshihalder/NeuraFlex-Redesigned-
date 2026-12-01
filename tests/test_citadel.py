import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from neuraflex import NeuraFlex, preset
from neuraflex.citadel.answers import extract_choice, extract_final, normalize, parse_verdict
from neuraflex.citadel.bench import _calibrate, grade, run_vote
from neuraflex.citadel.boosting import Record, assign
from neuraflex.citadel.council import Citadel, CitadelConfig
from neuraflex.citadel.desk import Candidate, Desk
from neuraflex.citadel.distill import build_examples, distill_epoch, round_targets
from neuraflex.citadel.library import Library
from neuraflex.citadel.market import Market
from neuraflex.citadel.members import NeuraFlexMember, OpenAIMember, ScriptedMember
from neuraflex.citadel.sandbox import run_python
from neuraflex.citadel.sim import make_colony, make_task
from neuraflex.citadel.verify import certify, codet_rank, fit_weights, reliability
from neuraflex.muon import OptimizerGroup


def test_answer_normalisation():
    assert extract_final("so \\boxed{\\frac{1}{2}}") == extract_final("Final answer: 0.5") == "1/2"
    assert extract_final("**Final answer: $1,250.**") == "1250"
    assert extract_final("<think>maybe 5</think>Final answer: 7 apples") == "7"
    assert extract_final("#### 72") == "72" and extract_final("Final answer: 2x+1") == "2x+1"
    assert extract_choice("...therefore Answer: (c)") == "C"
    assert parse_verdict("Verdict: incorrect, the answer is 41") == ("incorrect", "41")
    assert normalize("12.0") == "12"


def test_sandbox_limits():
    assert run_python("print(sum(range(10)))").stdout.strip() == "45"
    assert run_python("while True: pass", timeout=1, cache=False).timeout
    assert not run_python("x = bytearray(2 * 1024 ** 3)", mem_mb=256, cache=False).ok


def test_certificates_reward_real_checks_only():
    real, c1 = certify("```python\nprint(6*7)\n```\nFinal answer: 42")
    fake, c2 = certify("```python\nprint(42)\n```\nFinal answer: 42")   # hard-coded: checks nothing
    wrong, c3 = certify("```python\nprint(6*8)\n```\nFinal answer: 42")
    assert real == fake == wrong == "42"
    assert reliability(c1) > reliability(c2) > reliability(c3)
    assert c1["cross_modal"] and not c2["cross_modal"]


def test_codet_picks_consensus_solution():
    sols = ["def add(a,b):\n    return a+b", "def add(a,b):\n    return b+a",
            "def add(a,b):\n    return a-b", "def add(a,b):\n    return a+b+1"]
    tests = ["assert add(1,2)==3", "assert add(0,0)==0", "assert add(-1,1)==0", "assert add(1,1)==3"]  # last is wrong
    best = codet_rank(sols, tests)[0]
    assert sorted(best["members"]) == [0, 1]


def test_tabu_graveyard():
    d = Desk("q")
    d.bury("first multiply 12 by 3 then add the remaining 4 to get 41", "41", "refuted")
    assert d.is_tabu("first multiply 12 by 3 then add the remaining 4 to get 41")
    assert not d.is_tabu("divide the total by the number of boxes, which gives 9")


def test_market_learns_specialists():
    a = ScriptedMember("a", "f1", 2.0, lambda p, r: "")
    b = ScriptedMember("b", "f2", 2.0, lambda p, r: "")
    mk = Market([a, b], seed=0)
    for _ in range(60):
        mk.update("a", "algebra", 1.0); mk.update("b", "algebra", 0.0)
        mk.update("a", "code", 0.0); mk.update("b", "code", 1.0)
    alg = [m.name for m in mk.pick("algebra", 20)]
    code = [m.name for m in mk.pick("code", 20)]
    # family cap keeps the council diverse, but the specialist leads its domain
    assert alg.count("a") >= alg.count("b") and code.count("b") >= code.count("a")
    assert mk.mean("a", "algebra") > 0.9 and mk.mean("b", "algebra") < 0.1


def test_council_beats_compute_matched_vote_under_correlated_errors():
    rng = random.Random(1)
    tasks = [make_task(rng) for _ in range(60)]
    members = make_colony(0)
    council = Citadel(members, CitadelConfig(max_tokens=64))
    res = [council.solve(q) for q, _ in tasks]
    acc = sum(v.answer == str(t) for v, (_, t) in zip(res, tasks)) / len(tasks)
    spent = sum(v.gflops for v in res) / len(tasks)
    vm = make_colony(0)
    k = max(1, round(spent / _calibrate(vm, {"question": tasks[0][0], "kind": "math"}, 64)))
    vm = make_colony(0)
    vacc = sum(run_vote(vm, {"question": q, "kind": "math"}, k, 64) == str(t) for q, t in tasks) / len(tasks)
    assert acc > vacc + 0.15, (acc, vacc, k)
    rounds = [v.rounds for v in res]
    assert min(rounds) == 1 and max(rounds) > 1          # adaptive: easy tasks stop early


def test_budget_is_respected():
    rng = random.Random(2)
    members = make_colony(0)
    council = Citadel(members, CitadelConfig(max_tokens=64, budget_gflops=800))
    for _ in range(10):
        q, _ = make_task(rng)
        v = council.solve(q)
        assert v.gflops <= 800 * 1.3


def test_library_retrieval():
    lib = Library(["The Krebs cycle takes place in the mitochondrial matrix.",
                   "Photosynthesis happens in chloroplasts.", "Mitosis has four phases."])
    hits = lib.search("where does the krebs cycle occur", k=1)
    assert "mitochondrial" in hits[0][1]
    assert "Reference notes" in lib.notes("chloroplasts photosynthesis")


def _code_policy(skill):
    def policy(prompt, rng):
        if "test cases" in prompt:
            return "```python\nassert inc(1) == 2\nassert inc(-1) == 0\nassert inc(10) == 11\n```"
        body = "return x + 1" if rng.random() < skill else rng.choice(["return x + 2", "return x * 2"])
        return f"```python\ndef inc(x):\n    {body}\n```"
    return policy


def test_council_code_path_and_grading():
    members = [ScriptedMember(f"c{i}", f"fam{i % 3}", 2.0, _code_policy(0.7), seed=i) for i in range(4)]
    council = Citadel(members, CitadelConfig(max_tokens=64))
    task = {"question": "def inc(x):\n    \"\"\"Return x plus one.\"\"\"\n", "kind": "code", "entry_point": "inc",
            "test": "def check(f):\n    assert f(3) == 4\n    assert f(-5) == -4\n"}
    v = council.solve(task["question"], kind="code", entry_point="inc")
    assert "return x + 1" in v.answer and grade(task, v.answer)


class _Handler(BaseHTTPRequestHandler):
    honor_n = True

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = body.get("n", 1) if _Handler.honor_n else 1
        resp = {"choices": [{"message": {"content": f"```python\nprint(40+2)\n```\nFinal answer: 42"}} for _ in range(n)],
                "usage": {"prompt_tokens": 10, "completion_tokens": 7 * n}}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_compatible_member():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        m = OpenAIMember("mock", "mockfam", 1.0, url, model="mock")
        assert len(m.generate("hi", n=3)) == 3 and m.usage.completion_tokens == 21
        _Handler.honor_n = False                      # servers that ignore n still give n samples
        assert len(m.generate("hi", n=3)) == 3
        v = Citadel([m, OpenAIMember("mock2", "other", 1.0, url)], CitadelConfig(max_tokens=32)).solve("6*7?")
        assert v.answer == "42" and v.rounds == 1
    finally:
        _Handler.honor_n = True
        srv.shutdown()


def test_boosting_routes_examples_to_who_failed():
    cands = [Candidate("42", "```python\nprint(6*7)\n```\nFinal answer: 42", "good", "A", 1,
                       certs={"cross_modal": True}, reliability=0.83),
             Candidate("48", "Final answer: 48", "bad", "B", 1, reliability=0.5)]
    members = [ScriptedMember(n, f, 1.0, lambda p, r: "") for n, f in [("good", "A"), ("bad", "B"), ("new", "C")]]
    out = assign([Record("6*7?", "math", "42", 0.9, cands)], members)
    w = {k: v[0]["weight"] for k, v in out.items()}
    assert w["bad"] > w["new"] > w["good"]
    assert "print(6*7)" in out["bad"][0]["completion"]


def test_round_to_loop_distillation_and_neuraflex_member():
    torch.manual_seed(0)
    members = make_colony(0)
    council = Citadel(members, CitadelConfig(max_tokens=64))
    rng = random.Random(3)
    items = []
    for _ in range(6):
        q, _ = make_task(rng)
        items.append((q, round_targets(council.solve(q).desk)))
    enc = lambda s: list(s.encode())
    ex = build_examples(items, enc, loops_per_round=1, max_loops=6, mode="council")
    assert all(t[0][0] >= 1 for _, t in ex)
    model = NeuraFlex(preset("debug"))
    opt = OptimizerGroup(model, 3e-3)
    first = distill_epoch(model, opt, ex)
    for _ in range(4):
        last = distill_epoch(model, opt, ex)
    assert last < first
    # the distilled model can sit on the council like any other member
    nf = NeuraFlexMember("ouroboros-tiny", model.eval(), n_loops=2)
    v = Citadel([members[3], nf], CitadelConfig(max_tokens=24, max_rounds=1, first_round=2)).solve(items[0][0])
    assert nf.usage.calls == 1 and any(c.member == "ouroboros-tiny" for c in v.desk.candidates)


def test_fit_weights_learns_that_cross_modal_matters():
    good = {"cross_modal": True, "prog_answer": "1", "nl_answer": "1", "has_code": True, "exec_ok": True}
    bad = {"cross_modal": False, "prog_answer": "2", "nl_answer": "1", "has_code": True, "exec_ok": True}
    samples = [(good, "solve", True)] * 40 + [(good, "solve", False)] * 5 + \
              [(bad, "solve", False)] * 40 + [(bad, "solve", True)] * 5
    w = fit_weights(samples)
    assert reliability(good, "solve", w) > 0.8 > 0.2 > reliability(bad, "solve", w)


# ----------------------------------------------------------------------------- specialists
class _Recording(ScriptedMember):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prompts, self.max_tokens_seen = [], []

    def generate(self, prompt, n=1, temperature=0.7, max_tokens=768):
        self.prompts.append(prompt)
        self.max_tokens_seen.append(max_tokens)
        return super().generate(prompt, n, temperature, max_tokens)


def _violetto_like(seed=0):
    """A single-turn math specialist: answers in \\boxed{}, writes no programs, follows no format."""
    import re as _re

    def policy(prompt, rng):
        m = _re.search(r"Compute (\d+) \* (\d+) \+ (\d+)\.", prompt)
        if not m:                                   # reinterprets anything as a math problem
            return "Let us treat this as a math problem... \\boxed{0}"
        a, b, c = map(int, m.groups())
        ans = a * b + c if rng.random() < 0.9 else a * b - c
        return f"We compute the product, then add.\nSo the result is \\boxed{{{ans}}}."
    return _Recording("limite-1b-violetto", "paradigma", 1.0, policy, seed=seed).specialise(
        roles={"solve"}, kinds={"math"}, prompt_style="raw", max_tokens=4096)


def test_market_respects_roles_and_kinds():
    v = _violetto_like()
    gen = make_colony(0)[3]
    mk = Market([v, gen], seed=0)
    assert all(m is gen for m in mk.pick("math:review", 6, role="review", kind="math"))
    assert all(m is gen for m in mk.pick("qa", 6, role="solve", kind="qa"))
    assert v in mk.pick("math", 6, role="solve", kind="math")
    only = Market([v], seed=0)                       # nobody qualified: degrade, never crash
    assert only.pick("math:review", 2, role="review", kind="math") == [v, v]


def test_specialist_gets_raw_prompts_and_never_reviews():
    v = _violetto_like()
    members = make_colony(0) + [v]
    council = Citadel(members, CitadelConfig(max_tokens=64))
    rng = random.Random(5)
    tasks = [make_task(rng) for _ in range(25)]
    acc = sum(council.solve(q).answer == str(t) for q, t in tasks) / len(tasks)
    assert v.prompts, "the market should use the specialist on math"
    for p in v.prompts:
        assert "\\boxed{}" in p and "Python" not in p and "Proposed answer" not in p and "Attempts so far" not in p
    assert set(v.max_tokens_seen) == {4096}
    n_before = len(v.prompts)
    council.solve("What is the capital of Italy?", kind="qa")
    assert len(v.prompts) == n_before                 # math-only specialist stays out of QA
    base = Citadel(make_colony(0), CitadelConfig(max_tokens=64))
    base_acc = sum(base.solve(q).answer == str(t) for q, t in tasks) / len(tasks)
    assert acc >= base_acc


def test_build_member_specialisation_keys():
    from neuraflex.citadel.members import build_member
    m = build_member({"type": "openai", "name": "limite-1b-violetto", "family": "paradigma", "params_b": 1.0,
                      "base_url": "http://localhost:8000/v1", "model": "paradigma-inc/limite-1b-violetto",
                      "roles": ["solve"], "kinds": ["math"], "prompt_style": "raw", "max_tokens": 16384,
                      "_comment": "ignored"})
    assert m.roles == {"solve"} and m.kinds == {"math"} and m.prompt_style == "raw" and m.max_tokens == 16384
    assert m.can("solve", "math") and not m.can("review", "math") and not m.can("solve", "code")
    import pytest
    with pytest.raises(ValueError):
        m.specialise(roles={"judge"})


def test_bench_uses_raw_prompt_for_specialist():
    from neuraflex.citadel.bench import run_vote as rv
    v = _violetto_like()
    q, t = make_task(random.Random(9))
    rv([v], {"question": q, "kind": "math"}, 3, 64)
    assert len(v.prompts) == 3 and all(p.startswith(q) for p in v.prompts)
