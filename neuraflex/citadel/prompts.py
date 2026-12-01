"""Prompt templates. Kept short: 1-4B models follow short, explicit formats best."""

SOLVE_MATH = """Solve the problem below.
1. Reason step by step.
2. Write a short Python program in a ```python block that computes the answer and prints only the final answer.
3. End with a line exactly like: Final answer: <answer>

{notes}Problem: {question}
"""

REVISE_MATH = """Solve the problem below. Other solvers already tried; learn from their attempts.

{brief}

Do not repeat a refuted answer or a dead end unless you can show the refutation is wrong.
1. Reason step by step.
2. Write a short Python program in a ```python block that computes the answer and prints only the final answer.
3. End with a line exactly like: Final answer: <answer>

{notes}Problem: {question}
"""

SOLVE_QA = """Answer the question. Think briefly, then end with a line exactly like: Final answer: <short answer>

{notes}Question: {question}
"""

REVISE_QA = """Answer the question. Other solvers already tried:

{brief}

Think briefly, then end with a line exactly like: Final answer: <short answer>

{notes}Question: {question}
"""

SOLVE_MCQ = """Answer the multiple-choice question. Think step by step, then end with a line exactly like: Answer: <letter>

{notes}Question: {question}

{choices}
"""

REVISE_MCQ = """Answer the multiple-choice question. Other solvers already tried:

{brief}

Think step by step, then end with a line exactly like: Answer: <letter>

{notes}Question: {question}

{choices}
"""

REDTEAM = """You are reviewing a proposed solution. Recompute the result independently (you may use a ```python block)
and look for the single most likely error. Be skeptical but fair.

Problem: {question}

Proposed solution:
{solution}

Proposed answer: {answer}

End with exactly one line, either
Verdict: correct
or
Verdict: incorrect, the answer is <your answer>
"""

SOLVE_CODE = """Write a correct, efficient Python solution.

{question}

Return only the complete code in one ```python block."""

REVISE_CODE = """Write a correct, efficient Python solution. Previous attempts failed these tests:

{failures}

{question}

Return only the complete code in one ```python block."""

TESTGEN = """Write {n} independent test cases for `{entry}` described below, as Python assert statements.
Do not implement the function. Include edge cases. Output only the asserts in one ```python block.

{question}"""


RAW_MATH = """{question}

Please reason step by step, and put your final answer within \\boxed{{}}."""


def raw_prompt(question: str, kind: str) -> str | None:
    """Bare-problem prompt for lightly instruction-tuned specialists (None: no raw form)."""
    return RAW_MATH.format(question=question) if kind == "math" else None


def format_choices(choices: list[str]) -> str:
    return "\n".join(f"{'ABCDEFGHIJ'[i]}. {c}" for i, c in enumerate(choices))


def solve_prompt(question: str, kind: str, notes: str = "", choices: list[str] | None = None,
                 brief: str | None = None) -> str:
    if kind == "math":
        t = REVISE_MATH if brief else SOLVE_MATH
    elif kind == "mcq":
        t = REVISE_MCQ if brief else SOLVE_MCQ
    else:
        t = REVISE_QA if brief else SOLVE_QA
    return t.format(question=question, notes=notes, brief=brief or "",
                    choices=format_choices(choices or []))
