"""Equal-compute benchmark: single model vs. compute-matched voting vs. the Citadel.

    python -m neuraflex.citadel.bench --config configs/citadel.example.json --tasks gsm8k --limit 200
    python -m neuraflex.citadel.bench --config ... --tasks my_tasks.jsonl --modes single,vote,citadel

Modes
  single        : the largest member, one greedy sample (the "just use one model" baseline)
  single:<name> : one greedy sample from a named member (e.g. single:limite-1b-violetto)
  vote          : self-consistency across members, with as many samples as the Citadel spent
                  on average (compute-matched, measured in GFLOPs = 2 x params x tokens)
  vote:<name>   : compute-matched self-consistency of ONE member. For math, run
                  vote:<your best specialist>: if the council can't beat its best member
                  sampled at equal compute, the council isn't paying for itself.
  citadel       : the full council

Tasks: gsm8k | math500 | humaneval | mmlu_pro | a local JSONL with
  {"question", "answer", "kind": math|qa|mcq|code, "choices"?, "entry_point"?, "test"?}
Always report accuracy *and* compute; a swarm that wins by spending 10x is not a result.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter

from .answers import extract_code, normalize
from .council import Citadel
from .members import Member
from .prompts import SOLVE_CODE, raw_prompt, solve_prompt
from .sandbox import run_python
from .verify import certify


def load_tasks(spec: str, limit: int | None = None, seed: int = 0) -> list[dict]:
    if os.path.exists(spec):
        rows = [json.loads(line) for line in open(spec) if line.strip()]
        for r in rows:
            r.setdefault("kind", "math")
    else:
        from datasets import load_dataset
        if spec == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test")
            rows = [{"question": d["question"], "answer": d["answer"].split("####")[-1].strip(), "kind": "math"}
                    for d in ds]
        elif spec == "math500":
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            rows = [{"question": d["problem"], "answer": d["answer"], "kind": "math"} for d in ds]
        elif spec == "humaneval":
            ds = load_dataset("openai/openai_humaneval", split="test")
            rows = [{"question": d["prompt"], "answer": None, "kind": "code", "entry_point": d["entry_point"],
                     "test": d["test"]} for d in ds]
        elif spec == "mmlu_pro":
            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            rows = [{"question": d["question"], "choices": d["options"], "answer": d["answer"], "kind": "mcq"}
                    for d in ds]
        else:
            raise ValueError(f"unknown task set {spec!r}")
    if limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def grade(task: dict, pred) -> bool:
    if pred is None:
        return False
    kind = task.get("kind", "math")
    if kind == "code":
        prog = f"{pred}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
        return run_python(prog, timeout=20, cache=False).ok
    if kind == "mcq":
        return str(pred).strip().upper()[:1] == str(task["answer"]).strip().upper()[:1]
    return normalize(pred) == normalize(task["answer"])


def _spent(members: list[Member]) -> tuple[float, int]:
    return sum(m.spent_gflops() for m in members), sum(m.usage.calls for m in members)


def _sample(member: Member, task: dict, temperature: float, max_tokens: int):
    kind = task.get("kind", "math")
    max_tokens = member.max_tokens or max_tokens
    if member.temperature is not None and temperature > 0:
        temperature = member.temperature
    if kind == "code":
        text = member.generate(SOLVE_CODE.format(question=task["question"]), 1, temperature, max_tokens)
        return extract_code(text[0]) if text else None
    prompt = raw_prompt(task["question"], kind) if member.prompt_style == "raw" else None
    text = member.generate(prompt or solve_prompt(task["question"], kind, choices=task.get("choices")), 1,
                           temperature, max_tokens)
    if not text:
        return None
    ans, _ = certify(text[0], kind, run=False, n_choices=len(task.get("choices") or []) or 4)
    return ans


def _calibrate(members, task, max_tokens) -> float:
    """Average GFLOPs of one vote sample (one sample from each member, averaged)."""
    g0, _ = _spent(members)
    for m in members:
        _sample(m, task, 0.7, max_tokens)
    g1, _ = _spent(members)
    return (g1 - g0) / max(1, len(members))


def _able(members, task):
    kind = task.get("kind", "math")
    return [m for m in members if m.can("solve", kind)] or list(members)


def run_single(members, task, max_tokens=1024):
    best = max(_able(members, task), key=lambda m: m.params_b)
    return _sample(best, task, 0.0, max_tokens)


def run_vote(members, task, k, max_tokens=1024, temperature=0.7):
    order = sorted(_able(members, task), key=lambda m: (m.family, m.name))
    answers = [_sample(order[i % len(order)], task, temperature, max_tokens) for i in range(k)]
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    if task.get("kind") == "code":
        return answers[0]  # no tests at inference: plain sampling
    return Counter(answers).most_common(1)[0][0]


def main():
    from .run import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--modes", default="single,citadel,vote")
    ap.add_argument("--out", default="citadel_bench.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-weights", default=None,
                    help="after the citadel run, fit certificate weights on these labelled tasks and save JSON")
    a = ap.parse_args()
    members, ccfg, library, weights = load_config(a.config)
    tasks = load_tasks(a.tasks, a.limit, a.seed)
    council = Citadel(members, ccfg, library=library, weights=weights)
    results, per_mode, calib = {}, {}, []
    modes = a.modes.split(",")
    if "citadel" in modes:  # citadel first: every vote mode is matched to its compute
        modes = [m for m in modes if not m.startswith("vote")] + [m for m in modes if m.startswith("vote")]
    by_name = {m.name: m for m in members}
    for mode in modes:
        if ":" in mode and mode.split(":", 1)[1] not in by_name:
            raise SystemExit(f"unknown member in mode {mode!r}; members: {sorted(by_name)}")
    for mode in modes:
        rows, t0 = [], time.time()
        k_vote = 5
        pool = [by_name[mode.split(":", 1)[1]]] if ":" in mode else members
        if mode.startswith("vote") and "citadel" in per_mode:
            sample_cost = _calibrate(pool, tasks[0], ccfg.max_tokens)
            k_vote = max(1, round(per_mode["citadel"]["gflops"] / max(sample_cost, 1e-9)))
            print(f"{mode}: {k_vote} samples/task to match the Citadel's compute", flush=True)
        for task in tasks:
            g0, c0 = _spent(members)
            if mode.startswith("single"):
                pred = run_single(pool, task, ccfg.max_tokens)
            elif mode == "citadel":
                v = council.solve(task["question"], kind=task.get("kind", "math"), choices=task.get("choices"),
                                  entry_point=task.get("entry_point"))
                pred = v.answer
                if a.fit_weights and v.desk is not None and task.get("kind") != "code":
                    calib += [(c.certs, c.kind, grade(task, c.answer)) for c in v.desk.candidates]
            else:
                pred = run_vote(pool, task, k_vote, ccfg.max_tokens)
            g1, c1 = _spent(members)
            rows.append({"correct": grade(task, pred), "gflops": g1 - g0, "calls": c1 - c0,
                         "pred": pred if task.get("kind") != "code" else None})
        acc = sum(r["correct"] for r in rows) / max(1, len(rows))
        gfl = sum(r["gflops"] for r in rows) / max(1, len(rows))
        per_mode[mode] = {"accuracy": acc, "gflops": gfl, "calls": sum(r["calls"] for r in rows) / max(1, len(rows)),
                          "seconds": time.time() - t0}
        results[mode] = rows
        print(f"{mode:28s} acc {acc:6.1%} | {gfl:10,.0f} GFLOPs/task | {per_mode[mode]['calls']:.1f} calls/task",
              flush=True)
    if a.fit_weights and calib:
        from dataclasses import asdict

        from .verify import fit_weights
        w = fit_weights(calib)
        json.dump(asdict(w), open(a.fit_weights, "w"), indent=1)
        print(f"fitted certificate weights on {len(calib)} candidates -> {a.fit_weights} "
              f"(add \"weights\": <that file> to your config)")
    json.dump({"summary": per_mode, "tasks": a.tasks, "n": len(tasks), "rows": results}, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
