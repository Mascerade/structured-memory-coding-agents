"""Count the tokens of an assembled request with the served model's own tokenizer and chat template.

The served model is nvidia/Qwen3.6-35B-A3B-NVFP4 at a pinned revision (see
assignment5/starter_code/engine/engine.json). Messages are converted the way the server
does before templating (tool-call arguments JSON -> dict, mini-swe-agent's "extra" dropped).
Counts are validated against the server's usage.prompt_tokens (calls.jsonl logs both).
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

MODEL_ID = os.environ.get("FP_TOKENIZER", "nvidia/Qwen3.6-35B-A3B-NVFP4")
REVISION = os.environ.get("FP_TOKENIZER_REV", "1355db6a052410cfd62085d94b58866fd0f2c3c5")

_KEEP = ("role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content")


def api_view(messages: list[dict]) -> list[dict]:
    """Drop mini-swe-agent's bookkeeping (the 'extra' key and exit messages)."""
    return [{k: v for k, v in m.items() if k != "extra"} for m in messages if m.get("role") != "exit"]


def _template_view(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        mm = {k: m[k] for k in _KEEP if k in m and m[k] is not None}
        if mm.get("tool_calls"):
            calls = []
            for tc in mm["tool_calls"]:
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                calls.append({"id": tc.get("id"), "type": "function", "function": fn})
            mm["tool_calls"] = calls
        if mm.get("content") is None:
            mm["content"] = ""
        out.append(mm)
    return out


class TokenCounter:
    """Thread-safe: one tokenizer instance per thread (HF fast tokenizers dislike sharing)."""

    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION):
        self.model_id, self.revision = model_id, revision
        self._local = threading.local()
        self._tok()  # load once up front so errors surface early

    def _tok(self):
        tok = getattr(self._local, "tok", None)
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
            self._local.tok = tok
        return tok

    def text_tokens(self, text: str) -> int:
        return len(self._tok()(text, add_special_tokens=False)["input_ids"])

    def count(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        """Tokens of the full templated request (with the generation prompt), as the server sees it."""
        tok = self._tok()
        text = tok.apply_chat_template(_template_view(api_view(messages)), tools=tools,
                                       add_generation_prompt=True, tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def message_tokens(self, m: dict) -> int:
        """Approximate size of one message (content + reasoning + tool-call arguments)."""
        parts = [m.get("content") or "", m.get("reasoning_content") or ""]
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            a = fn.get("arguments")
            parts.append(a if isinstance(a, str) else json.dumps(a))
        if isinstance(parts[0], list):  # multimodal content blocks
            parts[0] = " ".join(str(b.get("text", "")) for b in parts[0])
        return self.text_tokens("\n".join(p for p in parts if p)) + 6


@lru_cache(maxsize=1)
def default_counter() -> TokenCounter:
    return TokenCounter()
