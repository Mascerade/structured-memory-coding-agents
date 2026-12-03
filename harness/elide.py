"""Write elision for arm E (exploratory, docs/PREREG_E.md).

The agent writes files with shell heredocs (`cat > path <<'EOF' ... EOF`, `... | tee path`). At the
trigger, arm E replaces the body of each such heredoc in older assistant messages with a one-line
placeholder naming the file. The file itself is on disk; only the copy in the context goes.

Only heredocs that feed `cat` (with a redirect to a file) or `tee` are stubbed. A heredoc that feeds
an interpreter (`python - <<EOF > out.txt`) is a script, not a file write, and is left alone, as are
short bodies (under MIN_BODY_CHARS) and heredocs whose terminator cannot be found.
"""
from __future__ import annotations

import copy
import json
import re

MIN_BODY_CHARS = 300
STUB_MARK = "[omitted by the harness to save context:"
STUB = STUB_MARK + " {n} lines written to {path}; the file is on disk, read it for its current contents]"

HEREDOC_RE = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
_PATH = r"(?:\"([^\"]+)\"|'([^']+)'|([^\s'\";|&<>()]+))"
REDIRECT_RE = re.compile(r"(?<![0-9&<>])>>?\s*(?!&)" + _PATH)
TEE_RE = re.compile(r"\btee\s+(?:-a\s+)?" + _PATH)
SPLIT_RE = re.compile(r"&&|\|\||;")


def _write_target(head: str) -> str | None:
    """The file a heredoc line writes to, or None if the heredoc does not feed cat/tee into a file."""
    m = HEREDOC_RE.search(head)
    if not m:
        return None
    # the simple command (between &&, ||, ;) that holds the heredoc operator
    start = 0
    for sep in SPLIT_RE.finditer(head):
        if sep.start() < m.start():
            start = sep.end()
    end_m = SPLIT_RE.search(head, m.end())
    seg = head[start:end_m.start() if end_m else len(head)]
    pipe = seg.split("|")
    first = pipe[0].strip()
    first_word = first.split()[0] if first.split() else ""
    if first_word == "cat":
        r = REDIRECT_RE.search(first.replace(m.group(0), " "))
        if r:
            return next(g for g in r.groups() if g)
    for part in pipe:
        t = TEE_RE.search(part)
        if t:
            return next(g for g in t.groups() if g)
    return None


def stub_command(cmd: str) -> tuple[str, list[dict]]:
    """Replace long heredoc file bodies in a shell command. Returns (new command, [{path, lines, chars}])."""
    lines = cmd.split("\n")
    out: list[str] = []
    stubbed: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        m = HEREDOC_RE.search(line)
        if not m:
            continue
        delim, dash = m.group(3), m.group(1) == "-"
        # find the terminator
        j = i
        while j < len(lines) and (lines[j].lstrip("\t") if dash else lines[j]).strip() != delim:
            j += 1
        if j >= len(lines):  # unterminated: leave the rest as is
            out.extend(lines[i:])
            break
        body = lines[i:j]
        path = _write_target(line)
        chars = sum(len(b) + 1 for b in body)
        if path and chars >= MIN_BODY_CHARS:
            out.append(STUB.format(n=len(body), path=path))
            stubbed.append({"path": path, "lines": len(body), "chars": chars})
        else:
            out.extend(body)
        out.append(lines[j])  # the terminator
        i = j + 1
    return "\n".join(out), stubbed


def stub_message(m: dict) -> tuple[dict | None, list[dict]]:
    """An elided copy of an assistant message (None if nothing was stubbed), and what was stubbed."""
    if m.get("role") != "assistant" or not m.get("tool_calls"):
        return None, []
    new = None
    stubbed: list[dict] = []
    for k, tc in enumerate(m["tool_calls"]):
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        args = raw
        if isinstance(raw, str):
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                continue
        if not isinstance(args, dict) or not isinstance(args.get("command"), str):
            continue
        cmd2, s = stub_command(args["command"])
        if not s:
            continue
        if new is None:
            new = copy.deepcopy(m)
        args2 = {**args, "command": cmd2}
        new["tool_calls"][k]["function"]["arguments"] = json.dumps(args2) if isinstance(raw, str) else args2
        # mini-swe-agent keeps a parsed copy of the action in extra (not sent to the model; keep in sync)
        for act in (new.get("extra") or {}).get("actions") or []:
            if act.get("tool_call_id") == tc.get("id"):
                act["command"] = cmd2
        stubbed += s
    return new, stubbed


def is_stub_imitation(cmd: str) -> bool:
    """A new command whose heredoc body contains the placeholder (the agent copied it into a file)."""
    return STUB_MARK in cmd
