"""Reproduce the simulated-colony comparison in docs/CITADEL.md (decision logic only, no real models).

    python scripts/citadel_sim.py --tasks 120
"""
import argparse
import random
import sys

sys.path.insert(0, ".")
from neuraflex.citadel.bench import _calibrate, _spent, run_vote  # noqa: E402
from neuraflex.citadel.council import Citadel, CitadelConfig  # noqa: E402
from neuraflex.citadel.sim import make_colony, make_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks = [make_task(rng) for _ in range(a.tasks)]
    print(f"{'budget':>8} | {'citadel':>8} {'GFLOPs':>8} | {'vote':>6} {'k':>3} {'GFLOPs':>8}")
    for budget in [None, 3000, 1500]:
        members = make_colony(0)
        council = Citadel(members, CitadelConfig(max_tokens=64, budget_gflops=budget))
        res = [council.solve(q) for q, _ in tasks]
        acc = sum(v.answer == str(t) for v, (_, t) in zip(res, tasks)) / len(tasks)
        g = sum(v.gflops for v in res) / len(tasks)
        k = max(1, round(g / _calibrate(make_colony(0), {"question": tasks[0][0], "kind": "math"}, 64)))
        vm = make_colony(0)
        vacc = sum(run_vote(vm, {"question": q, "kind": "math"}, k, 64) == str(t) for q, t in tasks) / len(tasks)
        print(f"{str(budget):>8} | {acc:8.1%} {g:8,.0f} | {vacc:6.1%} {k:3d} {_spent(vm)[0] / len(tasks):8,.0f}")


if __name__ == "__main__":
    main()
