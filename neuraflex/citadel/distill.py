"""Round-to-Loop distillation: fold the council into one looped NeuraFlex model.

The council improves its answer round by round; Ouroboros improves its hidden state loop
by loop. So we align the two: after `loops_per_round * r` loops, the model is trained to
say what the council believed after round r. Early loops learn the quick consensus,
later loops learn the deliberated, verified answer, and "think longer" at inference
literally means "consult more of the council, internally".

    mode="council": loop budget r is supervised with the round-r consensus (curriculum)
    mode="final"  : every loop budget is supervised with the final verified answer
                    (deep supervision baseline for the ablation)

This is amplification -> distillation (as in AlphaZero: search improves the policy, the
policy absorbs the search). The distilled model can then rejoin the council as a member.
"""
from __future__ import annotations

import random

import torch


def round_targets(desk, min_conf: float = 0.0) -> list[tuple[int, str]]:
    """[(round, consensus answer after that round)] from a settled desk."""
    out = []
    for ev in desk.events:
        if ev["type"] == "round_end" and ev.get("top") is not None and ev.get("confidence", 0) >= min_conf:
            out.append((ev["round"], str(ev["top"])))
    return out


def build_examples(items: list[tuple[str, list[tuple[int, str]]]], encode, loops_per_round: int = 2,
                   max_loops: int = 16, mode: str = "council", early_weight: float = 0.5):
    """items: [(question, [(round, answer), ...])] -> training examples.
    Each example: (prompt_ids, [(n_loops, target_ids, weight), ...])."""
    examples = []
    for q, rounds in items:
        if not rounds:
            continue
        final = rounds[-1][1]
        prompt = encode(f"Problem: {q}\nAnswer:")
        targets = []
        for i, (r, ans) in enumerate(rounds):
            last = i == len(rounds) - 1
            text = final if mode == "final" else ans
            n_loops = min(max_loops, max(1, r * loops_per_round))
            targets.append((n_loops, encode(f" {text}\n"), 1.0 if last else early_weight))
        examples.append((prompt, targets))
    return examples


def _labels(prompt_ids, target_ids):
    seq = list(prompt_ids) + list(target_ids)
    x = seq[:-1]
    y = [tok if (t + 1) >= len(prompt_ids) else -100 for t, tok in enumerate(seq[1:])]
    return torch.tensor([x]), torch.tensor([y])


def distill_epoch(model, optimizer, examples, rng: random.Random | None = None) -> float:
    """One pass over the examples. Works with any optimizer exposing step()/zero_grad()."""
    rng = rng or random.Random(0)
    order = list(range(len(examples)))
    rng.shuffle(order)
    model.train()
    total, n = 0.0, 0
    for i in order:
        prompt, targets = examples[i]
        loss = 0.0
        for n_loops, tgt, w in targets:
            x, y = _labels(prompt, tgt)
            out = model(x, labels=y, n_loops=n_loops)
            loss = loss + w * out.ce
        loss = loss / sum(w for _, _, w in targets)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if hasattr(model, "update_router_biases"):
            model.update_router_biases()
        total += float(loss.detach())
        n += 1
    return total / max(1, n)


@torch.no_grad()
def answer_with_loops(model, question: str, encode, decode, n_loops: int, max_new_tokens: int = 16) -> str:
    """Greedy answer at a given loop budget (to measure 'more loops = more council')."""
    model.eval()
    ids = torch.tensor([encode(f"Problem: {question}\nAnswer:")])
    out, _ = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0, n_loops=n_loops)
    return decode(out[0, ids.shape[1]:].tolist()).split("\n")[0].strip()
