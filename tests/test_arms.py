"""Offline checks of the four context policies (fake model, fake environment, fake tokenizer).

Run: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q tests/test_arms.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))

import agents  # noqa: E402
import elide  # noqa: E402
import prompts  # noqa: E402
from minisweagent.exceptions import Submitted  # noqa: E402
from minisweagent.models.utils.actions_toolcall import format_toolcall_observation_messages  # noqa: E402
from state import ProjectState, last_test_result, parse_json_object  # noqa: E402

TRIGGER = 6_000


class FakeCounter:
    """~4 chars per token, plus a fixed per-message overhead."""

    def text_tokens(self, text: str) -> int:
        return len(text) // 4

    def message_tokens(self, m: dict) -> int:
        parts = [m.get("content") or "", m.get("reasoning_content") or ""]
        parts += [tc["function"]["arguments"] for tc in m.get("tool_calls") or []]
        return sum(len(p) for p in parts) // 4 + 6

    def count(self, messages, tools=None) -> int:
        return sum(self.message_tokens(m) for m in messages if m.get("role") != "exit") + 50


class FakeModel:
    """Each call writes a file and runs pytest; submits after `n_steps` calls."""

    def __init__(self, n_steps: int = 40, out_chars: int = 1600):
        self.config = SimpleNamespace(model_name="openai/fake", model_kwargs={})
        self.n_steps, self.out_chars, self.i = n_steps, out_chars, 0
        self.requests: list[list[dict]] = []

    def query(self, messages, **kwargs):
        self.requests.append([{k: v for k, v in m.items() if k != "extra"} for m in messages])
        self.i += 1
        cmd = ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if self.i >= self.n_steps
               else f"cat > f{self.i}.py <<'EOF'\n{'x' * self.out_chars}\nEOF\npytest -q")
        tc = {"id": f"call_{self.i}", "type": "function",
              "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
        return {"role": "assistant", "content": f"step {self.i}", "tool_calls": [tc],
                "extra": {"actions": [{"command": cmd, "tool_call_id": tc["id"]}], "cost": 0.0,
                          "response": {"usage": {"prompt_tokens": 1, "completion_tokens": 1},
                                       "choices": [{"finish_reason": "tool_calls"}]}}}

    def format_message(self, **kw):
        return kw

    def format_observation_messages(self, message, outputs, template_vars=None):
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"], outputs=outputs,
            observation_template="{{output.output}}", template_vars=template_vars)

    def get_template_vars(self, **kw):
        return {}

    def serialize(self):
        return {}


class FakeEnv:
    """Echoes the first 2000 characters of the command (so outputs are as big as the writes)."""

    def __init__(self, echo: int = 2000, pad: int = 0):
        self.files: list[str] = []
        self.echo, self.pad = echo, pad

    def execute(self, action, cwd="", *, timeout=None):
        c = action["command"]
        if c.startswith("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"):
            raise Submitted({"role": "exit", "content": "",
                             "extra": {"exit_status": "Submitted", "submission": ""}})
        if c.startswith("cd /workspace && find"):
            return {"output": "".join(f"  10 ./{f}\n" for f in self.files) + "  10 total\n",
                    "returncode": 0, "exception_info": ""}
        name = c.split()[2]
        self.files.append(name)
        n = len(self.files)
        out = (c[: self.echo] + "y" * self.pad + f"\nFAILED tests/test_a.py::test_{n}\n"
               f"========== {n} passed, 1 failed in 0.12s ==========\n")
        return {"output": out, "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kw):
        return {}

    def serialize(self):
        return {}


@pytest.fixture
def fake_completion(monkeypatch):
    calls = []

    def completion(**kw):
        calls.append(kw)
        last = kw["messages"][-1]["content"]
        if "PROJECT STATE" in last:
            text = json.dumps({"requirements": [{"id": "R1", "text": "implement f", "status": "partial",
                                                 "evidence": "f1.py"}],
                               "decisions": ["flat layout"], "open_work": ["fix test_a"]})
        else:
            text = "Wrote f1..fN; tests mostly pass."
        msg = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                               model_dump=lambda: {"usage": {"prompt_tokens": 10, "completion_tokens": 5},
                                                   "choices": [{"finish_reason": "stop"}]})

    monkeypatch.setattr(agents.litellm, "completion", completion)
    return calls


def make_agent(policy: str, model=None, tmp_path: Path | None = None, env=None, **kw):
    model = model or FakeModel()
    a = agents.ContextAgent(
        model, env or FakeEnv(), counter=FakeCounter(), system_template=prompts.SYSTEM_TEMPLATE,
        instance_template="{{task}}\n{{spec}}", step_limit=200, cost_limit=0, policy=policy,
        trigger_tokens=TRIGGER, reply_tokens=1000, tail_tokens=TRIGGER // 4, artifact_tokens=500,
        artifact_chars=4000,
        calls_log=(tmp_path / f"{policy}.calls.jsonl") if tmp_path else None,
        events_log=(tmp_path / f"{policy}.events.jsonl") if tmp_path else None, **kw)
    return a, model


def run(policy, tmp_path, n_steps=40, env=None):
    a, m = make_agent(policy, FakeModel(n_steps=n_steps), tmp_path, env=env)
    info = a.run(task="build it", spec="SPEC " * 200)
    return a, m, info


def first_trigger_index(model: FakeModel) -> int:
    c = FakeCounter()
    for i, req in enumerate(model.requests):
        if c.count(req) >= TRIGGER * 0.9:
            return i
    return len(model.requests)


def test_b1_stops_at_trigger(tmp_path, fake_completion):
    a, m, info = run("unmodified", tmp_path)
    assert info["exit_status"] == "ContextExhausted"
    assert a.reached_trigger and a.n_compactions == 0
    assert all(FakeCounter().count(r) < TRIGGER for r in m.requests)
    assert not fake_completion


def test_b2_truncates_without_artifact(tmp_path, fake_completion):
    a, m, info = run("truncate", tmp_path)
    assert info["exit_status"] == "Submitted"
    assert a.n_compactions >= 1 and a.artifact is None and not fake_completion
    events = [json.loads(x) for x in (tmp_path / "truncate.events.jsonl").read_text().splitlines()]
    comp = [e for e in events if e["event"] == "compaction"]
    assert comp and all(e["counted_after"] <= TRIGGER * 0.5 for e in comp)


@pytest.mark.parametrize("policy", ["truncate", "summary", "state", "state_summary", "elide"])
def test_views_are_well_formed(tmp_path, fake_completion, policy):
    a, m, info = run(policy, tmp_path)
    for req in m.requests:
        assert FakeCounter().count(req) < TRIGGER
        assert req[0]["role"] == "system" and req[1]["role"] == "user"
        # a tool result always follows the assistant message that called it
        for i, msg in enumerate(req):
            if msg["role"] == "tool":
                prev = [r for r in req[:i] if r["role"] == "assistant"][-1]
                assert msg["tool_call_id"] in {tc["id"] for tc in prev["tool_calls"]}


def test_summary_artifact(tmp_path, fake_completion):
    a, m, info = run("summary", tmp_path)
    assert a.n_compactions >= 1
    assert a.artifact.startswith(prompts.SUMMARY_HEADER)
    assert len(fake_completion) == a.n_compactions  # exactly one extra call per compaction
    assert fake_completion[0]["max_tokens"] == 500
    assert fake_completion[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_state_artifact_has_harness_fields(tmp_path, fake_completion):
    a, m, info = run("state", tmp_path)
    assert a.n_compactions >= 1 and len(fake_completion) == a.n_compactions
    art = a.artifact
    assert art.startswith(prompts.STATE_HEADER)
    assert "[partial] R1: implement f" in art
    assert "## Files in /workspace (harness" in art and "f1.py" in art
    assert "passed, 1 failed" in art and "FAILED tests/test_a.py" in art
    assert len(art) <= 4000 + 100


def test_state_and_summary_identical_before_first_compaction(tmp_path, fake_completion):
    _, ms, _ = run("summary", tmp_path)
    _, mt, _ = run("state", tmp_path)
    _, mts, _ = run("state_summary", tmp_path)
    _, me, _ = run("elide", tmp_path)
    _, mb, _ = run("unmodified", tmp_path)
    k = min(first_trigger_index(ms), first_trigger_index(mt), first_trigger_index(mts),
            first_trigger_index(me), len(mb.requests))
    assert k > 3
    assert ms.requests[:k] == mt.requests[:k] == mts.requests[:k] == me.requests[:k] == mb.requests[:k]


def test_state_summary_artifact_has_both(tmp_path, fake_completion):
    a, m, info = run("state_summary", tmp_path)
    assert info["exit_status"] == "Submitted" and a.n_compactions >= 1
    assert len(fake_completion) == 2 * a.n_compactions  # A's call and T's call at each compaction
    art = a.artifact
    assert art.startswith(prompts.STATE_SUMMARY_HEADER)
    assert "## Your summary of the work so far\nWrote f1..fN" in art
    assert "[partial] R1: implement f" in art and "## Files in /workspace (harness" in art
    assert art.index("Wrote f1..fN") < art.index("[partial] R1")
    events = [json.loads(x) for x in (tmp_path / "state_summary.events.jsonl").read_text().splitlines()]
    comp = [e for e in events if e["event"] == "compaction"]
    assert comp and all(e["summary_ok"] and e["state_ok"] for e in comp)
    calls = [json.loads(x) for x in (tmp_path / "state_summary.calls.jsonl").read_text().splitlines()]
    assert sum(1 for c in calls if c["kind"] == "compaction") == 2 * a.n_compactions


def test_last_test_result_and_json_parse():
    msgs = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {"arguments": json.dumps({"command": "pytest -q"})}}]},
            {"role": "tool", "tool_call_id": "a", "content": "FAILED t.py::x\n==== 3 passed, 1 failed in 1.0s ===="}]
    tr = last_test_result(msgs)
    assert tr and tr.passed == 3 and tr.failed == 1 and tr.command == "pytest -q" and tr.failing == ["t.py::x"]
    assert parse_json_object('blah ```json\n{"a": 1}\n``` x') == {"a": 1}
    assert parse_json_object("no json") is None
    st = ProjectState()
    st.apply_model_update({"requirements": [{"text": "r", "status": "weird"}]}, 10)
    assert st.requirements[0]["status"] == "todo"


def _events(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_elide_stubs_old_writes_without_a_model_call(tmp_path, fake_completion):
    a, m, info = run("elide", tmp_path, env=FakeEnv(echo=0))
    assert info["exit_status"] == "Submitted"
    ev = [e for e in _events(tmp_path / "elide.events.jsonl") if e["event"] == "elision"]
    assert ev and ev[0]["enough"] and ev[0]["writes_stubbed"] >= 3
    assert ev[0]["counted_after"] <= 0.75 * TRIGGER < ev[0]["counted_before"]
    assert a.n_elisions >= 1
    # the first trigger was handled by elision alone: no compaction call before the first summary
    comp = [e for e in _events(tmp_path / "elide.events.jsonl") if e["event"] == "compaction"]
    assert len(fake_completion) == a.n_compactions == len(comp)
    # in the request right after the first elision, old writes are stubs and the newest is intact
    k = ev[0]["step"]
    req = m.requests[k]
    asst = [r for r in req if r["role"] == "assistant"]
    cmds = [json.loads(r["tool_calls"][0]["function"]["arguments"])["command"] for r in asst]
    assert elide.STUB_MARK in cmds[0] and "x" * 1600 not in cmds[0]
    assert "x" * 1600 in cmds[-1] and elide.STUB_MARK not in cmds[-1]
    assert "lines written to f1.py" in cmds[0] and cmds[0].endswith("EOF\npytest -q")
    # the full log (trajectory) keeps every body
    full = [mm for mm in a.messages if mm.get("role") == "assistant" and mm.get("tool_calls")]
    assert all(elide.STUB_MARK not in mm["tool_calls"][0]["function"]["arguments"] for mm in full)
    assert all(FakeCounter().count(r) < TRIGGER for r in m.requests)


def test_elide_falls_back_to_summary(tmp_path, fake_completion):
    a, m, info = run("elide", tmp_path, env=FakeEnv(echo=0, pad=3000))  # outputs dominate: stubs are not enough
    ev = _events(tmp_path / "elide.events.jsonl")
    el = [e for e in ev if e["event"] == "elision"]
    assert el and not el[0]["enough"]
    assert a.n_compactions >= 1 and len(fake_completion) == a.n_compactions
    assert a.artifact.startswith(prompts.SUMMARY_HEADER)
    # the summary call saw the elided view
    first = fake_completion[0]["messages"]
    assert any(elide.STUB_MARK in json.dumps(x.get("tool_calls") or "") for x in first)


def test_stub_command_cases():
    body = "\n".join(f"line {i} " + "z" * 20 for i in range(30))
    c, s = elide.stub_command(f"mkdir -p p && cat > p/a.py <<'EOF'\n{body}\nEOF\necho done")
    assert s == [{"path": "p/a.py", "lines": 30, "chars": len(body) + 1}]
    assert c.splitlines()[0] == "mkdir -p p && cat > p/a.py <<'EOF'" and c.splitlines()[2:] == ["EOF", "echo done"]
    c, s = elide.stub_command(f"cat <<EOF | tee -a out.txt\n{body}\nEOF")
    assert s[0]["path"] == "out.txt"
    c, s = elide.stub_command(f'cat <<"PY" > "x y.py"\n{body}\nPY')  # quoted delimiter
    assert s and "PY" == c.splitlines()[-1]
    c, s = elide.stub_command(f"cat <<-EOF > t.py\n{body}\n\tEOF")  # <<- allows a tab-indented terminator
    assert s and s[0]["path"] == "t.py"
    two = f"cat > a.py <<'EOF'\n{body}\nEOF\ncat > b.py <<'EOF'\n{body}\nEOF"
    c, s = elide.stub_command(two)
    assert [x["path"] for x in s] == ["a.py", "b.py"] and len(c.splitlines()) == 6
    for keep in (f"python3 - <<'EOF' > out.txt\n{body}\nEOF",      # a script, not a file write
                 "cat > a.py <<'EOF'\nshort\nEOF",                  # too short to bother
                 f"cat > a.py <<'EOF'\n{body}\n",                   # unterminated
                 f"cat <<'EOF'\n{body}\nEOF",                       # printed, not written
                 "pytest -q 2>&1 | tail -5"):
        assert elide.stub_command(keep) == (keep, [])
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
            {"command": f"cat > a.py <<'EOF'\n{body}\nEOF"})}}],
        "extra": {"actions": [{"command": "orig", "tool_call_id": "c1"}]}}
    new, s = elide.stub_message(msg)
    assert s and elide.STUB_MARK in json.loads(new["tool_calls"][0]["function"]["arguments"])["command"]
    assert new["extra"]["actions"][0]["command"].startswith("cat > a.py")
    assert msg["extra"]["actions"][0]["command"] == "orig"  # the original is untouched
    assert elide.stub_message({"role": "tool", "content": body}) == (None, [])
