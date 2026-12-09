"""Models the runner can call. Each takes a list of chat message lists and returns one reply each.

  MLXModel   a local MLX model, greedy decoding, prompts sent in fixed-size batches
  FakeModel  a deterministic stand-in for tests: it passes a task only when the memory holds a
             note containing that family's keyword
"""
from __future__ import annotations

import re
import time

from .grade import grade

DEFAULT_MLX_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_MLX_REVISION = "50d4277"
DEFAULT_MLX_LABEL = "qwen3-4b-2507-4bit"
MODEL_SPEC_HELP = "'mlx' (Qwen3 4B, pinned), 'mlx:<hugging face path>[@revision]' or 'fake' (no model)"


def model_label(path: str, revision: str | None = None) -> str:
    """Folder-safe name for a model, used to keep each model's stored replies apart."""
    name = re.sub(r"[^a-z0-9._-]+", "-", path.rstrip("/").rsplit("/", 1)[-1].lower()).strip("-.") or "model"
    return f"{name}-{re.sub(r'[^a-z0-9]+', '', revision.lower())[:12]}" if revision else name


def parse_model_spec(spec: str) -> dict:
    """'fake', 'mlx' (the pinned default), 'mlx:<path>' or 'mlx:<path>@<revision>'."""
    if spec == "fake":
        return {"kind": "fake", "label": "fake"}
    if spec == "mlx":
        return {"kind": "mlx", "path": DEFAULT_MLX_MODEL, "revision": DEFAULT_MLX_REVISION, "label": DEFAULT_MLX_LABEL}
    if spec.startswith("mlx:") and spec[4:].strip("@"):
        path, _, revision = spec[4:].partition("@")
        if path:
            return {"kind": "mlx", "path": path, "revision": revision or None, "label": model_label(path, revision)}
    raise ValueError(f"unknown model {spec!r}; use {MODEL_SPEC_HELP}")


class MLXModel:
    def __init__(self, path: str = DEFAULT_MLX_MODEL, revision: str | None = DEFAULT_MLX_REVISION,
                 batch_size: int = 32, label: str = DEFAULT_MLX_LABEL):
        from mlx_lm import load

        self.path, self.revision, self.batch_size, self.name = path, revision, batch_size, label
        self.model, self.tokenizer = load(path, revision=revision) if revision else load(path)
        self.calls = 0
        self.seconds = 0.0

    def _ids(self, messages: list[dict]) -> list[int]:
        out = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        return list(out["input_ids"] if isinstance(out, dict) else out)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False)) if text else 0

    def _prefix_cache(self, prefix: list[int]):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(self.model)
        self.model(mx.array(prefix)[None], cache=cache)
        mx.eval([c.state for c in cache])
        return cache

    def generate(self, batch: list[list[dict]], max_tokens: int = 48) -> list[str]:
        """Greedy replies. Prompts that share a system message share one precomputed key-value cache
        for their common token prefix (checked on a sample of prompts during the build: identical
        replies to the uncached path; the check is not shipped)."""
        from mlx_lm import batch_generate

        t0 = time.time()
        replies: list[str | None] = [None] * len(batch)
        groups: dict[str, list[int]] = {}
        for i, msgs in enumerate(batch):
            groups.setdefault(msgs[0]["content"], []).append(i)
        for idx in groups.values():
            ids = [self._ids(batch[i]) for i in idx]
            cut = _common_prefix_len(ids) if len(ids) >= 4 else 0
            cut = min(cut, min(len(x) for x in ids) - 1)
            cache = self._prefix_cache(ids[0][:cut]) if cut > 0 else None
            for j in range(0, len(idx), self.batch_size):
                part = ids[j:j + self.batch_size]
                kw = {"prompt_caches": [cache] * len(part)} if cache is not None else {}
                texts = batch_generate(self.model, self.tokenizer, prompts=[x[cut:] for x in part],
                                       max_tokens=max_tokens, **kw).texts
                for k, text in enumerate(texts):
                    replies[idx[j + k]] = text
        self.calls += len(batch)
        self.seconds += time.time() - t0
        return [r or "" for r in replies]


def _common_prefix_len(seqs: list[list[int]]) -> int:
    first = seqs[0]
    n = len(first)
    for s in seqs[1:]:
        k = 0
        while k < min(n, len(s)) and first[k] == s[k]:
            k += 1
        n = k
    return n


class FakeModel:
    """Passes a task when the system prompt holds a note with the family keyword; writes rules that
    contain the keyword for families listed in `helpful`, and a useless rule otherwise. A note that
    contains 'BREAK' makes every control task fail, so the jury's harm check can be tested."""

    name = "fake"

    def __init__(self, keywords: dict[str, str], helpful: set[str], base_pass: set[str] = frozenset()):
        self.keywords, self.helpful, self.base_pass = keywords, helpful, set(base_pass)
        self.calls = 0
        self.seen_task_ids: list[str] = []
        self.task_index: dict[str, dict] = {}

    def register(self, tasks: list[dict]) -> None:
        self.task_index.update({t["prompt"]: t for t in tasks})

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _solve(self, system: str, task: dict) -> str:
        fam = task["family"]
        ans = task["grader"]["answer"]
        right = str(ans) if not isinstance(ans, dict) else __import__("json").dumps(ans)
        if "BREAK" in system and fam in ("arith", "word"):
            return "wrong"
        if fam in self.base_pass or (fam in self.keywords and self.keywords[fam] in system):
            return right
        return "wrong"

    def _write(self, user: str) -> str:
        m = re.search(r"<<<\n(.*?)\n>>>", user, flags=re.DOTALL)
        task = self.task_index.get(m.group(1)) if m else None
        fam = task["family"] if task else "?"
        if fam in self.helpful:
            return f"When the task looks like this, remember {self.keywords[fam]}."
        return "Read the task carefully."

    def generate(self, batch: list[list[dict]], max_tokens: int = 48) -> list[str]:
        out = []
        for msgs in batch:
            self.calls += 1
            system, user = msgs[0]["content"], msgs[-1]["content"]
            if "<<<" in user:
                out.append(self._write(user))
                continue
            task = self.task_index[user]
            self.seen_task_ids.append(task["id"])
            out.append(self._solve(system, task))
        return out


def passes(task: dict, reply: str) -> bool:
    return grade(task["grader"], reply)
