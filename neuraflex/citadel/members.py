"""Council members: anything that turns a prompt into text.

* OpenAIMember   - any OpenAI-compatible server: llama.cpp `llama-server`, vLLM, SGLang,
                   Ollama, LM Studio, or a hosted API. The easy way to run 1-4B models,
                   one per free CPU box.
* HFMember       - a transformers model in-process.
* NeuraFlexMember- a NeuraFlex checkpoint (lets distilled Ouroboros models rejoin the council).
* ScriptedMember - a simulated member for tests and what-if studies.

`family` groups members that share a base model. Members of one family tend to make the
same mistakes, so the council discounts agreement inside a family (see council.py).

Specialists are first-class: `roles` (solve / review / tests) and `kinds` (math, qa, mcq,
code) restrict what the market will ask a member to do, `prompt_style="raw"` sends only the
bare problem (for lightly instruction-tuned models such as Limite 1B Violetto), and
`max_tokens` / `temperature` override the council's sampling for that member.
"""
from __future__ import annotations

import json
import random
import threading
import urllib.request
from dataclasses import dataclass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def snapshot(self) -> tuple[int, int, int]:
        return self.prompt_tokens, self.completion_tokens, self.calls


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class Member:
    ALL_ROLES = frozenset({"solve", "review", "tests"})

    def __init__(self, name: str, family: str, params_b: float):
        self.name, self.family, self.params_b = name, family, float(params_b)
        self.usage = Usage()
        self._lock = threading.Lock()
        self.roles: frozenset = self.ALL_ROLES
        self.kinds: frozenset | None = None       # None = every task kind
        self.prompt_style = "full"                 # "full" | "raw"
        self.max_tokens: int | None = None
        self.temperature: float | None = None

    def specialise(self, roles=None, kinds=None, prompt_style=None, max_tokens=None, temperature=None) -> "Member":
        if roles is not None:
            bad = set(roles) - self.ALL_ROLES
            if bad:
                raise ValueError(f"unknown roles {bad}; use {sorted(self.ALL_ROLES)}")
            self.roles = frozenset(roles)
        if kinds is not None:
            self.kinds = frozenset(kinds)
        if prompt_style is not None:
            if prompt_style not in ("full", "raw"):
                raise ValueError("prompt_style must be 'full' or 'raw'")
            self.prompt_style = prompt_style
        if max_tokens is not None:
            self.max_tokens = int(max_tokens)
        if temperature is not None:
            self.temperature = float(temperature)
        return self

    def can(self, role: str | None = None, kind: str | None = None) -> bool:
        return (role is None or role in self.roles) and (kind is None or self.kinds is None or kind in self.kinds)

    def generate(self, prompt: str, n: int = 1, temperature: float = 0.7, max_tokens: int = 768) -> list[str]:
        raise NotImplementedError

    def gflops(self, tokens: int) -> float:
        """Forward compute in GFLOPs: ~2 x parameters x tokens."""
        return 2.0 * self.params_b * tokens

    def spent_gflops(self) -> float:
        return self.gflops(self.usage.prompt_tokens + self.usage.completion_tokens)

    def _account(self, prompt_tokens: int, completion_tokens: int, calls: int = 1):
        with self._lock:
            self.usage.prompt_tokens += prompt_tokens
            self.usage.completion_tokens += completion_tokens
            self.usage.calls += calls

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r}, family={self.family!r}, {self.params_b:g}B)"


class ScriptedMember(Member):
    """Simulated member. `policy(prompt, rng) -> text` decides what it says."""

    def __init__(self, name, family, params_b, policy, seed: int = 0):
        super().__init__(name, family, params_b)
        self.policy = policy
        self.rng = random.Random(f"{name}:{seed}")

    def generate(self, prompt, n=1, temperature=0.7, max_tokens=768):
        outs = [self.policy(prompt, self.rng) for _ in range(n)]
        self._account(estimate_tokens(prompt) * n, sum(estimate_tokens(o) for o in outs), n)
        return outs


class OpenAIMember(Member):
    """OpenAI-compatible chat endpoint (base_url like http://host:8080/v1)."""

    def __init__(self, name, family, params_b, base_url, model=None, api_key=None,
                 system: str | None = None, timeout: float = 600, extra: dict | None = None):
        super().__init__(name, family, params_b)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.system = model or name, api_key, system
        self.timeout, self.extra = timeout, extra or {}

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def generate(self, prompt, n=1, temperature=0.7, max_tokens=768):
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + \
               [{"role": "user", "content": prompt}]
        outs: list[str] = []
        while len(outs) < n:
            want = n - len(outs)
            body = {"model": self.model, "messages": msgs, "temperature": temperature,
                    "max_tokens": max_tokens, "n": want, **self.extra}
            resp = self._post(body)
            got = [(c.get("message") or {}).get("content") or c.get("text") or "" for c in resp.get("choices", [])]
            if not got:
                break
            outs.extend(got[:want])  # servers that ignore `n` return one choice: loop
            u = resp.get("usage") or {}
            self._account(u.get("prompt_tokens", estimate_tokens(prompt)),
                          u.get("completion_tokens", sum(estimate_tokens(g) for g in got)))
        return outs


class HFMember(Member):
    """A Hugging Face transformers causal LM, run in-process."""

    def __init__(self, name, family, model_id, params_b: float | None = None, device: str = "cpu",
                 dtype: str = "auto", chat: bool = True, trust_remote_code: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype,
                                                          trust_remote_code=trust_remote_code).to(device).eval()
        n = sum(p.numel() for p in self.model.parameters()) / 1e9
        super().__init__(name, family, params_b or n)
        self.device, self.chat = device, chat

    def generate(self, prompt, n=1, temperature=0.7, max_tokens=768):
        import torch
        if self.chat and getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True)
        else:
            text = prompt
        enc = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                      top_p=0.95, max_new_tokens=max_tokens, num_return_sequences=n,
                                      pad_token_id=self.tok.eos_token_id)
        L = enc["input_ids"].shape[1]
        outs = [self.tok.decode(o[L:], skip_special_tokens=True) for o in out]
        self._account(L * n, int((out[:, L:] != self.tok.eos_token_id).sum()))
        return outs


class NeuraFlexMember(Member):
    """A NeuraFlex model as a member. Byte-level by default; pass encode/decode for a tokenizer."""

    def __init__(self, name, model, family: str = "neuraflex", encode=None, decode=None,
                 n_loops: int | None = None, exit_threshold: float | None = None):
        counts = model.param_counts()
        super().__init__(name, family, counts["active_non_embedding_per_pass"] / 1e9)
        self.model, self.n_loops, self.exit_threshold = model, n_loops, exit_threshold
        self.encode = encode or (lambda s: list(s.encode("utf-8", errors="replace")))
        self.decode = decode or (lambda ids: bytes(i % 256 for i in ids).decode("utf-8", errors="replace"))

    def generate(self, prompt, n=1, temperature=0.7, max_tokens=256):
        import torch
        ids = self.encode(prompt)
        keep = max(1, self.model.cfg.max_seq_len - max_tokens - 1)
        ids = torch.tensor([ids[-keep:]], dtype=torch.long)
        outs = []
        for _ in range(n):
            out, _ = self.model.generate(ids, max_new_tokens=max_tokens, temperature=temperature,
                                         n_loops=self.n_loops, exit_threshold=self.exit_threshold)
            outs.append(self.decode(out[0, ids.shape[1]:].tolist()))
        self._account(ids.shape[1] * n, max_tokens * n, n)
        return outs


def build_member(spec: dict) -> Member:
    """Factory used by JSON configs: {"type": "openai"|"hf"|"neuraflex", ...}.
    Optional specialisation keys for any type: roles, kinds, prompt_style, max_tokens, temperature."""
    spec = {k: v for k, v in spec.items() if not k.startswith("_")}
    special = {k: spec.pop(k) for k in ("roles", "kinds", "prompt_style", "max_tokens", "temperature") if k in spec}
    return _build(spec).specialise(**special)


def _build(spec: dict) -> Member:
    kind = spec.pop("type")
    if kind == "openai":
        return OpenAIMember(spec.pop("name"), spec.pop("family"), spec.pop("params_b"), spec.pop("base_url"), **spec)
    if kind == "hf":
        return HFMember(spec.pop("name"), spec.pop("family"), spec.pop("model_id"), **spec)
    if kind == "neuraflex":
        import os

        import torch

        from ..config import NeuraFlexConfig
        from ..model import NeuraFlex
        ckpt = spec.pop("checkpoint")
        cfg = NeuraFlexConfig.from_json(spec.pop("config", os.path.join(os.path.dirname(ckpt), "config.json")))
        model = NeuraFlex(cfg)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd))
        return NeuraFlexMember(spec.pop("name"), model.eval(), spec.pop("family", "neuraflex"), **spec)
    raise ValueError(f"unknown member type {kind!r}")
