# NeuraFlex Citadel

> A council of small models that works like a research swarm, then teaches itself to think alone.

## 0. Why this could keep pace with the frontier, and where it can't

Three results from 2025–26 point the same way:

1. **Verifiable reasoning compresses into small models.** VibeThinker-3B (June 2026) reports 94.3 on AIME 2026 (97.1 with test-time claim-level reliability scoring) and 80.2 on LiveCodeBench v6 with **3B parameters**, yet only ~70 on GPQA-Diamond. Its authors call this the *Parametric Compression-Coverage Hypothesis*: verifiable reasoning compresses into a small "reasoning core", while open-domain knowledge needs broad parameter coverage.
2. **Test-time compute substitutes for parameters on reasoning.** Snell et al. (ICLR 2025) found compute-optimal test-time scaling can beat a 14× larger model. Liu et al. (2025) report a 1B model beating a 405B model on MATH-500 with compute-optimal search. rStar-Math took Qwen2.5-Math-7B from 58.8% to 90.0% on MATH with small-model search and a small verifier.
3. **Verification composes.** CodeT lifted HumanEval pass@1 by 18.8 points by choosing among solutions with *generated* tests. Cache-to-Cache (ICLR 2026) showed that models can even exchange internal state directly, beating text-based collaboration.

So the design splits the job by what compresses:

| Ingredient | Where it lives in Citadel |
|---|---|
| Reasoning | many small (1–4B), *diverse* reasoning cores, one per free machine |
| Knowledge | one shared **Library** in RAM, not duplicated inside every member |
| Verification | **certificates and courts** instead of votes |
| Learning | an amplify → distil flywheel: the council trains its members and a looped student |

**Honest target:** frontier-level accuracy on *verifiable* tasks (math, code, checkable STEM) at small-model cost. Knowledge-heavy and open-ended tasks will lag frontier models; the Library narrows that gap but doesn't close it.

## 1. Architecture

```
                 ┌──────────────────────── THE DESK (one per question) ──────────────────────────┐
 question ──►    │ candidates + certificates │ refutations │ endorsements │ graveyard of dead ends│
    │            └──────▲───────────────▲────────────────▲─────────────────▲─────────────────────┘
    │                   │ solve         │ court          │ revise (reads   │ tabu: near-duplicates
    │   Library ──notes─┤               │ (other         │  the desk brief)│ of refuted attempts
    │   (shared memory) │               │  families)     │                 │ are skipped
    │                   └───────────────┴────────────────┴─────────────────┘
    │            Members: 1–4B models from different families (llama.cpp / vLLM / Ollama / NeuraFlex)
    │            Market: Thompson sampling per (member, domain) decides who works next
    ▼
 Posterior = family-saturated, certificate-weighted, refutation-penalised  ──►  stop, or escalate a round
    ▼
 Verdict ──► Colony boosting: each member trains on the council's residual errors
        └──► Round-to-Loop distillation ──► Ouroboros student ──► rejoins the council (next generation)
```

## 2. Mechanisms

### 2.1 Certificates, not votes (`verify.py`)
For math, every solver must reason in words **and** write a program that prints the answer. If the program runs and agrees with the words, the candidate earns a *cross-modal certificate*. Hard-coded programs like `print(42)` are detected (AST check) and earn nothing.

Each certificate adds to the candidate's reliability in log-odds. The default weights are hand-set, and `bench.py --fit-weights` re-fits them by logistic regression on *your* models' labelled runs, so the council learns how far to trust each kind of evidence.

### 2.2 Family saturation (`council.py`)
Copies of one model share mistakes, so support for an answer is computed per family and compressed: `E(a) = Σ_families (Σ reliability)^0.5`. Two families agreeing beat five samples of one model. This is the main defence against the failure that sinks plain majority voting.

### 2.3 Adaptive rounds
- **Round 1:** 3 cheap attempts.
- **Stop rule:** stop if the leader's posterior is ≥ 0.8 (with an "unknown answer" pseudo-mass, so a lone answer is never 100%), it has support from ≥ 2 families or ≥ 2 independent program checks, and nobody refuted it.
- **Otherwise escalate.** Easy questions cost 3 samples; hard ones get the whole council. This is the cross-model version of Ouroboros's per-token early exit.

### 2.4 The court
Before each new round, reviewers from **families that did not propose the leading answer** attack it.
- A reviewer either endorses it or refutes it.
- A refutation can carry an alternative answer, often with its own program check, which joins the desk as a new candidate.
- When two or more families refute an answer and fewer endorse it, its solution goes to the graveyard.

### 2.5 Graveyard (tabu search for reasoning)
Refuted approaches are fingerprinted with MinHash. Later attempts that near-duplicate a dead end are skipped, and the desk brief tells revising solvers what not to repeat. This is the public swarms' "graveyard", turned into a search operator.

### 2.6 Compute market (`market.py`)
Each (member, domain) pair keeps a Beta posterior over "how often this member's answers survive the council". Samples go to the highest Thompson draw divided by cost^0.5, with at most half the slots for any one family.
- Rewards are scaled by the final confidence, so uncertain verdicts teach little.
- Reviewing skill and test-writing skill are tracked separately from solving skill.

### 2.7 Code
CodeT-style dual execution agreement:
- Solutions and tests come from **different** families.
- Solutions that behave identically on the same tests form clusters.
- A cluster scores (#solutions × #tests passed), and failing tests are fed back into revisions.

### 2.8 The Library (`library.py`)
Knowledge is kept out of the members: BM25 over local text, injected as "reference notes" for knowledge and multiple-choice questions. It's built to be swapped for the product-key memory in `sparse.py` or a vector index at scale.

### 2.9 Colony boosting (`boosting.py`)
Every confidently settled question becomes a training example (the best-certified solution), routed AdaBoost-style:
- members that got it wrong: weight 1 + difficulty;
- members whose whole family missed: +0.5;
- members that never tried: 0.5 × difficulty;
- members that already solved it: ~0.

Members drift into **complementary specialists**, which is what makes their agreement informative. The output is plain SFT JSONL for any trainer.

### 2.10 Round-to-Loop distillation (`distill.py`)
The council improves its answer round by round; Ouroboros improves its hidden state loop by loop. Distillation aligns the two: after `r × loops_per_round` loops, the student is trained to output the council's belief after round r. "Think longer" then means "consult more of the council, internally".

This is amplification → distillation, as in AlphaZero (search improves the policy; the policy absorbs the search). The student rejoins the council as a member (`NeuraFlexMember`), and an open-weights looped transformer reaching the efficiency frontier in Nov 2026 suggests the student architecture is viable.

### 2.11 Specialist members (example: Limite 1B Violetto)
Members can be restricted by **role** (solve / review / tests) and **task kind** (math / qa / mcq / code), given a **raw prompt style** (only the bare problem plus "put your final answer within \boxed{}"), and their own `max_tokens` and `temperature`. The market never asks a specialist to do anything else.

**Limite 1B Violetto** (Paradigma, Rome, September 2026) is the first specialist in the example config:
- **What it is:** a dense 1B model trained **from scratch** on under 300B curated tokens, with a 131k context. The weights, the base model and the vLLM serving code are Apache-2.0.
- **Why it fits:** Paradigma built it to solve hard maths fast enough for repeated use inside multi-agent research systems, which is exactly a council member's job.
- **Vendor-reported scores:** AIME 2026 94.0%, HMMT Feb 2026 83.6%, BeyondAIME 74.3%, AIME 2025 90.2%. These are self-reported, and evaluation setups differ; validate them with `bench.py`.
- **Limits:** it handles single-turn maths only. It is lightly instruction-tuned and tends to reinterpret any input as a maths problem.

**How the council uses it:**
- `roles: ["solve"]`, `kinds: ["math"]`, `prompt_style: "raw"`, `max_tokens: 16384`, because competition maths produces long chains of thought.
- It never sits on the court or writes tests, and every round it makes a fresh, independent attempt instead of reading the desk.
- **Division of labour:** the specialist proposes; generalist members from other families audit its answer in the court, recomputing with programs. A strong proposer plus program-checking auditors is the pattern the council is built for.
- **Diversity value:** because it is not distilled from the Qwen/Llama lineages, its mistakes should correlate less with the other members'. This is worth more to the council than a 4B model from an existing family. Verify it by measuring error correlation.
- **Serving:** Paradigma's custom vLLM plugin (`github.com/paradigma-inc/limite-violetto`; the quickstart targets Linux x86-64 with an NVIDIA GPU and a CUDA-13-compatible driver). It reportedly uses under 2 GB of VRAM. There is no GGUF, so no llama.cpp. On CPU, use `{"type": "hf", "model_id": "paradigma-inc/limite-1b-violetto", "trust_remote_code": true, ...}`; it works but is slow for long reasoning.
- **Benchmark against it:** `--modes single:limite-1b-violetto,citadel,vote:limite-1b-violetto`. On maths, the council must beat **Violetto sampled at equal compute**, or it isn't paying for itself.

## 3. The flywheel

```
Gen 0: open 1–4B members ─► Citadel on unlabelled verifiable problems ─► certified traces
          ▲                                                                 │
          │                       ┌─ colony boosting (per-member SFT) ◄─────┤
          └── Gen n+1 council ◄───┤                                         │
                                  └─ Round-to-Loop distillation ─► Ouroboros student ◄┘
```

For verifiable domains no labels are needed: certificates and courts supply the signal. Kill each generation if the council's accuracy at fixed compute doesn't rise, or if error correlation between members doesn't fall.

## 4. Crazier roadmap (not built yet)

- **Latent desk.** Members exchange KV caches instead of text: Cache-to-Cache reports +8.5–10.5% over single models and +3–5% over text exchange at ~2× lower latency, and *Latent Cache Flow* extends this to members with different contexts.
- **Shared product-key memory server.** The Library becomes `ProductKeyExperts` tables in one box's RAM, read by every member.
- **Speculative council.** 1B members draft; 4B members verify, at the swarm level.
- **Open Citadel.** A public desk with a `join.txt`, so volunteers' models join, as on pequalnp.com, with Hive as the transport. This needs strict prompt-injection handling and sandboxing first.
- **Process verifier.** Train a small step-level judge from desk logs (refuted vs surviving steps), like rStar-Math's process preference model.

## 5. Status and evidence

**Built and tested (18 tests):**
- answer extraction for math, multiple choice, code, verdicts and reasoning-model `<think>` blocks;
- the sandbox (timeouts, memory caps);
- certificates with trivial-program detection, and fitted certificate weights;
- CodeT selection, MinHash tabu, the market, the Library, the council (math, short-answer, multiple-choice and code paths, budgets, the court);
- an OpenAI-compatible member tested against a mock server (including servers that ignore `n`);
- boosting, and Round-to-Loop distillation on a tiny NeuraFlex model that then joins the council;
- specialist members: role and task-kind routing, raw prompts, per-member token budgets (a simulated Violetto-like member is used for math solving only and never reviews).

**Simulation (decision logic only, not real models).** `scripts/citadel_sim.py` uses 6 members in 4 families; the biggest family (3 members) shares one wrong answer, and its errors are 70% correlated. Reviewers are right 60–70% of the time. Voting is matched to the council's compute:

| Budget (GFLOPs/question) | Citadel | Compute-matched vote |
|---|---|---|
| no cap (~6.7k used) | **87.5%** | 53.3% (k=20) |
| 3,000 | **85.0%** | 46.7% (k=10) |
| 1,500 | **80.8%** | 45.8% (k=4) |

This shows the machinery does what it is designed to do in the regime it targets: correlated errors, partially reliable checks. It says nothing yet about real models; that number comes from `bench.py`.

## 6. Run it

```bash
# 1. serve members (one per machine, or several ports on one box), e.g. llama.cpp:
llama-server -m qwen3.5-4b-q4_k_m.gguf --port 8081 &
llama-server -m phi-4-mini-reasoning-q4_k_m.gguf --port 8082 &
#    Limite 1B Violetto needs Paradigma's vLLM plugin (NVIDIA GPU; see its quickstart):
#    git clone https://github.com/paradigma-inc/limite-violetto && cd limite-violetto && uv sync --locked
#    then start its vLLM server on port 8000 as the quickstart describes
#    ... edit configs/citadel.example.json to match

# 2. ask one question
python -m neuraflex.citadel.run --config configs/citadel.example.json --kind math "..."

# 3. benchmark at equal compute (single vs compute-matched vote vs citadel) and fit certificate weights
python -m neuraflex.citadel.bench --config configs/citadel.example.json --tasks math500 --limit 200 \
    --modes single,single:limite-1b-violetto,citadel,vote,vote:limite-1b-violetto --fit-weights weights.json

# 4. close the loop
#    boosting.assign(records, members) -> per-member SFT JSONL; distill.build_examples + distill_epoch -> Ouroboros
```

## 7. Experiments, each with a kill condition

| # | Question | Kill if |
|---|---|---|
| C1 | Citadel vs best single member vs compute-matched vote (MATH-500, GSM8K, HumanEval, LiveCodeBench) | it doesn't beat both at equal compute |
| C2 | Family saturation on/off | no gain on C1 |
| C3 | Court on/off | no gain, or > 30% extra compute for < 1 point |
| C4 | Library on/off (MMLU-Pro, GPQA) | no gain on knowledge tasks |
| C5 | Boosting vs plain SFT on all certified traces | member error correlation doesn't drop |
| C6 | Round-to-Loop, council vs final targets | held-out accuracy doesn't rise with loops |
| C7 | Distilled student added to the council | council accuracy at fixed compute doesn't rise |

## 8. Honest limits

- **Compute.** A council spends many single samples' worth of compute (about 28× in the simulation without a cap). Always report accuracy *and* GFLOPs.
- **Hidden correlation.** Many small models are distilled from similar big teachers, so "different families" can still share blind spots. Measure error correlation on a calibration set instead of trusting family labels.
- **Self-training risk.** Self-training can amplify confident mistakes. Keep the confidence threshold high, seed with labelled data, and audit samples.
- **Executed code.** The sandbox is a speed bump, not a security boundary; run untrusted members in a container.
- **Contamination.** Small models may have seen benchmark problems; prefer fresh sets (e.g. AIME 2026, recent LiveCodeBench).

## References
Paradigma 2026 (Limite 1B Violetto) · Xu et al. 2026 (VibeThinker-3B) · Snell et al. 2025 (compute-optimal test-time scaling) · Liu et al. 2025 (Can 1B surpass 405B?) · Guan et al. 2025 (rStar-Math) · Chen et al. 2023 (CodeT) · Fu et al. 2026 (Cache-to-Cache) · Latent Cache Flow 2026 · Li et al. 2024 (More Agents Is All You Need) · Wang et al. 2024 (Mixture-of-Agents) · Du et al. 2023 (multi-agent debate) · Freund & Schapire 1997 (AdaBoost) · Silver et al. 2017 (AlphaZero) · Lample et al. 2019 (product-key memory)
