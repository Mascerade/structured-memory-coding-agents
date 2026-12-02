"""The treatment's project state: a fixed schema, kept outside the model context and rendered
into the request after each compaction.

Model-maintained (updated at each compaction by one call that sees the old state and the turns
being removed): requirements (from start.md, with status and evidence), decisions, open_work.
Harness-maintained (measured, never written by the model): files in /workspace with line counts,
and the last pytest result found in the transcript.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

STATUSES = ("todo", "partial", "done", "verified")

FILES_CMD = (
    "cd /workspace && find . -type f -not -path './.git/*' -not -path '*/__pycache__/*' "
    "-not -path '*.egg-info/*' -not -path './.pytest_cache/*' -not -name '*.pyc' "
    "-not -name 'start.md' | sort | head -150 | tr '\\n' '\\0' | xargs -0 -r wc -l"
)

_SUMMARY = re.compile(r"=+ (?P<body>[^=\n]*?\b(?:passed|failed|error|errors|no tests ran)\b[^=\n]*?) in [\d.]+s")
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.M)
_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped)")


@dataclass
class TestResult:
    step: int
    command: str
    summary: str
    passed: int = 0
    failed: int = 0
    errors: int = 0
    failing: list[str] = field(default_factory=list)


@dataclass
class ProjectState:
    requirements: list[dict] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    open_work: list[str] = field(default_factory=list)
    files: list[tuple[int, str]] = field(default_factory=list)   # (lines, path)  (harness)
    last_test: TestResult | None = None                           # (harness)
    updates: int = 0

    # ---- model-maintained fields ---------------------------------------------------------
    def model_json(self) -> str:
        if not self.updates:
            return "{}"
        return json.dumps({"requirements": self.requirements, "decisions": self.decisions,
                           "open_work": self.open_work}, indent=1)

    def apply_model_update(self, obj: dict, max_requirements: int) -> None:
        reqs = []
        for i, r in enumerate(obj.get("requirements") or []):
            if not isinstance(r, dict) or not r.get("text"):
                continue
            st = str(r.get("status", "todo")).lower()
            reqs.append({"id": str(r.get("id") or f"R{i + 1}")[:8],
                         "text": str(r["text"])[:200],
                         "status": st if st in STATUSES else "todo",
                         "evidence": str(r.get("evidence") or "")[:150]})
        self.requirements = reqs[:max_requirements] or self.requirements
        self.decisions = [str(d)[:250] for d in (obj.get("decisions") or [])][:15]
        self.open_work = [str(w)[:250] for w in (obj.get("open_work") or [])][:15]
        self.updates += 1

    # ---- harness-maintained fields -------------------------------------------------------
    def set_files(self, wc_output: str) -> None:
        files = []
        for ln in wc_output.splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit() and parts[1] != "total":
                files.append((int(parts[0]), parts[1].removeprefix("./")))
        self.files = files

    def set_last_test(self, messages: list[dict]) -> None:
        tr = last_test_result(messages)
        if tr is not None:
            self.last_test = tr

    # ---- rendering -----------------------------------------------------------------------
    def render(self, header: str, max_chars: int) -> str:
        out = [header]
        out.append("## Requirements from start.md (status: todo / partial / done / verified)")
        if self.requirements:
            for r in self.requirements:
                ev = f" — {r['evidence']}" if r.get("evidence") else ""
                out.append(f"- [{r['status']}] {r['id']}: {r['text']}{ev}")
        else:
            out.append("- (none recorded)")
        if self.decisions:
            out.append("\n## Decisions")
            out += [f"- {d}" for d in self.decisions]
        out.append("\n## Files in /workspace (harness: lines, path)")
        if self.files:
            out += [f"  {n:>5} {p}" for n, p in self.files[:80]]
            if len(self.files) > 80:
                out.append(f"  ... {len(self.files) - 80} more files")
        else:
            out.append("  (no files yet)")
        out.append("\n## Last test run (harness)")
        if self.last_test:
            t = self.last_test
            out.append(f"step {t.step}: `{t.command[:160]}` -> {t.summary}")
            out += [f"  FAILED {f}" for f in t.failing[:15]]
        else:
            out.append("  (no pytest run found yet)")
        if self.open_work:
            out.append("\n## Open work / next steps")
            out += [f"- {w}" for w in self.open_work]
        text = "\n".join(out)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n[... project state truncated to its size cap]"
        return text

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def last_test_result(messages: list[dict]) -> TestResult | None:
    """Most recent tool output containing a pytest summary line, with the command that made it."""
    calls: dict[str, str] = {}
    found = None
    step = 0
    for m in messages:
        if m.get("role") == "assistant":
            step += 1
            for tc in m.get("tool_calls") or []:
                try:
                    calls[tc.get("id")] = json.loads((tc.get("function") or {}).get("arguments") or "{}").get("command", "")
                except (json.JSONDecodeError, AttributeError):
                    calls[tc.get("id")] = ""
        elif m.get("role") in ("tool", "user") and m.get("content"):
            content = m["content"] if isinstance(m["content"], str) else str(m["content"])
            sums = list(_SUMMARY.finditer(content))
            if not sums:
                continue
            body = sums[-1].group("body").strip()
            counts = {k: int(n) for n, k in _COUNT.findall(body)}
            found = TestResult(step=step, command=calls.get(m.get("tool_call_id"), ""), summary=body,
                               passed=counts.get("passed", 0), failed=counts.get("failed", 0),
                               errors=counts.get("error", 0) + counts.get("errors", 0),
                               failing=_FAILED.findall(content)[:15])
    return found


def parse_json_object(text: str) -> dict | None:
    """First JSON object in a reply (tolerates ```json fences and surrounding prose)."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None
