"""Ask the Citadel one question.

    python -m neuraflex.citadel.run --config configs/citadel.example.json \
        --kind math "A train travels 120 km in 1.5 hours. What is its average speed in km/h?"
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields

from .council import Citadel, CitadelConfig
from .library import Library
from .members import build_member
from .verify import Weights


def load_config(path: str):
    cfg = json.load(open(path))
    members = [build_member(s) for s in cfg["members"]]
    allowed = {f.name for f in fields(CitadelConfig)}
    ccfg = CitadelConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                            for k, v in cfg.get("citadel", {}).items() if k in allowed})
    library = Library.from_files(cfg["library"]) if cfg.get("library") else None
    weights = None
    if cfg.get("weights"):
        w = cfg["weights"]
        weights = Weights(**(json.load(open(w)) if isinstance(w, str) else w))
    return members, ccfg, library, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", default="math", choices=["math", "qa", "mcq", "code"])
    ap.add_argument("--choices", nargs="*", default=None, help="options for --kind mcq")
    ap.add_argument("--entry-point", default=None, help="function name for --kind code")
    ap.add_argument("--desk", default=None, help="write the full desk (all attempts, reviews) to this JSON file")
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()
    members, ccfg, library, weights = load_config(a.config)
    council = Citadel(members, ccfg, library=library, weights=weights, log_dir=a.log_dir)
    v = council.solve(a.question, kind=a.kind, choices=a.choices, entry_point=a.entry_point)
    print(v.answer if a.kind == "code" else f"Answer: {v.answer}")
    print(f"\nconfidence {v.confidence:.2f} | rounds {v.rounds} | calls {v.calls} | ~{v.gflops:,.0f} GFLOPs | "
          f"members used: {dict(v.used)}")
    if v.desk is not None and a.kind != "code":
        print("\n" + v.desk.brief())
    if a.desk and v.desk is not None:
        json.dump(v.desk.to_dict(), open(a.desk, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
