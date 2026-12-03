"""The four context policies, as one mini-swe-agent DefaultAgent subclass.

`self.messages` keeps the full log (and is what the trajectory file stores). Only the view sent
to the model differs between arms:

    view = [system, task(+spec)] + [artifact message, if any] + messages[tail_start:]

Before every agent call the view is counted with the model's tokenizer. Below the trigger, all
four arms send byte-identical requests. At counted input >= trigger_tokens:

  unmodified (B1)  the run ends (ContextExhausted), as an unmodified harness does when the
                   model's context is full; the workspace is graded as is.
  truncate   (B2)  the oldest turn groups are dropped until the view is <= truncate_to_frac *
                   trigger, like OpenHands' conversation-window condenser (counted in tokens).
                   Not NL2Repo's released config: in OpenHands 0.56, condenser=noop with
                   enable_history_truncation=true ignores the truncation request.
  summary    (A)   one extra call writes a generic free-text summary; the view keeps the most
                   recent ~tail_tokens of turns.
  state      (T)   same trigger, same tail and the same one extra call as A, but the call updates
                   a fixed-schema project state (requirements/decisions/open work), and the
                   harness adds measured fields (files, last pytest result).
  state_summary (TS; exploratory, added after the pre-registered study) both at each compaction:
                   A's summary call and T's state call, sent concurrently from the same view (so the
                   wall time is about T's); the artifact is the summary followed by the state.
  elide      (E; exploratory, docs/PREREG_E.md) at the trigger, the bodies of heredoc file writes in
                   assistant messages older than the tail are replaced by a one-line placeholder
                   naming the file (harness/elide.py; the full log keeps them). If that brings the
                   view to <= elide_to_frac * trigger, the run continues with no model call;
                   otherwise A's summary compaction follows, on the elided view.

Tool-call groups are never split: a tail always starts at an assistant (or user) message.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import litellm
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import FormatError, LimitsExceeded, TimeExceeded
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

import prompts
from elide import stub_message
from state import FILES_CMD, ProjectState, parse_json_object
from tokens import TokenCounter, api_view, default_counter

POLICIES = ("unmodified", "truncate", "summary", "state", "state_summary", "elide")


class ContextExhausted(LimitsExceeded):
    """The next request would exceed the context budget and the policy cannot shrink it."""


def _exit(status: str) -> dict:
    return {"role": "exit", "content": status, "extra": {"exit_status": status, "submission": ""}}


class ContextAgentConfig(AgentConfig):
    policy: str = "unmodified"
    trigger_tokens: int = 48_000      # compaction trigger on the counted input
    reply_tokens: int = 16_000        # max_tokens of every agent call (budget = trigger + reply)
    truncate_to_frac: float = 0.5     # B2: target size after truncation, as a fraction of trigger
    tail_tokens: int = 12_000         # A/T: recent turns kept after compaction
    artifact_tokens: int = 4_096      # A/T: max_tokens of the compaction call
    artifact_chars: int = 14_000      # T: render cap of the state (~ artifact_tokens)
    max_requirements: int = 40
    elide_to_frac: float = 0.75       # E: eliding must bring the view to <= this * trigger, else summarize
    max_compactions: int = 100
    calls_log: Path | None = None     # one JSON line per model call
    events_log: Path | None = None    # compactions, state updates, exits


class ContextAgent(DefaultAgent):
    def __init__(self, model, env, *, counter: TokenCounter | None = None, **kwargs):
        super().__init__(model, env, config_class=ContextAgentConfig, **kwargs)
        if self.config.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.config.policy!r}")
        self.counter = counter or default_counter()
        self._lock = threading.Lock()  # TS sends two compaction calls at once
        self._reset_context()

    # ---- bookkeeping ---------------------------------------------------------------------
    def _reset_context(self) -> None:
        self.tail_start = 2
        self.artifact: str | None = None
        self.state = ProjectState() if self.config.policy in ("state", "state_summary") else None
        self.n_compactions = 0
        self.n_elisions = 0
        self.elided: dict[int, dict] = {}   # E: message index -> copy with write bodies stubbed
        self._etok: dict[int, int] = {}
        self.reached_trigger = False
        self.max_counted = 0
        self.compaction_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        self._mtok: list[int] = []

    def run(self, task: str = "", **kwargs) -> dict:
        self._reset_context()
        return super().run(task, **kwargs)

    def _append_jsonl(self, path: Path | None, obj: dict) -> None:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(obj, default=str) + "\n"
            with self._lock, open(path, "a") as f:
                f.write(line)

    def _event(self, kind: str, **data) -> None:
        self._append_jsonl(self.config.events_log, {"t": time.time(), "event": kind, "step": self.n_calls,
                                                     "policy": self.config.policy, **data})

    def _msg_tokens(self, i: int) -> int:
        while len(self._mtok) <= i:
            self._mtok.append(self.counter.message_tokens(self.messages[len(self._mtok)]))
        return self._mtok[i]

    def _vmsg_tokens(self, i: int) -> int:
        """Size of message i as the view carries it (the elided copy for E)."""
        if i in self.elided:
            if i not in self._etok:
                self._etok[i] = self.counter.message_tokens(self.elided[i])
            return self._etok[i]
        return self._msg_tokens(i)

    # ---- the view --------------------------------------------------------------------------
    def _view(self, tail_start: int | None = None) -> list[dict]:
        ts = self.tail_start if tail_start is None else tail_start
        mid = [{"role": "user", "content": self.artifact}] if self.artifact else []
        return self.messages[:2] + mid + [self.elided.get(i, self.messages[i]) for i in range(ts, len(self.messages))
                                          if self.messages[i].get("role") != "exit"]

    def _count(self, view: list[dict]) -> int:
        return self.counter.count(view, tools=[BASH_TOOL])

    def _boundaries(self) -> list[int]:
        """Indices where a tail may start (never at a tool result), after the current tail start."""
        return [i for i in range(self.tail_start + 1, len(self.messages))
                if self.messages[i].get("role") in ("assistant", "user")]

    # ---- the agent call --------------------------------------------------------------------
    def query(self) -> dict:
        cfg = self.config
        if 0 < cfg.step_limit <= self.n_calls or 0 < cfg.cost_limit <= self.cost:
            raise LimitsExceeded(_exit("LimitsExceeded"))
        if 0 < cfg.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(_exit("TimeExceeded"))

        view = self._view()
        n = self._count(view)
        if n >= cfg.trigger_tokens:
            self.reached_trigger = True
            if cfg.policy == "unmodified":
                self._event("context_exhausted", counted=n)
                raise ContextExhausted(_exit("ContextExhausted"))
            view, n = self._elide(n) if cfg.policy == "elide" else self._compact(n)
        self.max_counted = max(self.max_counted, n)

        self.n_calls += 1
        t0 = time.time()
        try:
            message = self.model.query(view, max_tokens=cfg.reply_tokens)
        except FormatError as e:
            extra = e.messages[0].get("extra", {})
            self._log_call("agent", view, n, extra.get("response"), time.time() - t0, format_error=True)
            raise
        self._log_call("agent", view, n, message.get("extra", {}).get("response"), time.time() - t0)
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    def _log_call(self, kind: str, view: list[dict], counted: int, response, seconds: float,
                  **extra) -> None:
        if hasattr(response, "model_dump"):
            response = response.model_dump()
        resp = response if isinstance(response, dict) else {}
        usage = resp.get("usage") or {}
        ptd = usage.get("prompt_tokens_details") or {}
        ctd = usage.get("completion_tokens_details") or {}
        choice = (resp.get("choices") or [{}])[0]
        art = self.counter.text_tokens(self.artifact) if self.artifact else 0
        sys_t, task_t = self._msg_tokens(0), self._msg_tokens(1)
        full_est = sum(self._msg_tokens(i) for i in range(len(self.messages)))
        self._append_jsonl(self.config.calls_log, {
            "t": time.time(), "kind": kind, "step": self.n_calls, "policy": self.config.policy,
            "counted_input": counted,
            "components": {"system": sys_t, "task": task_t, "artifact": art,
                           "tail": max(counted - sys_t - task_t - art, 0)},
            "server_prompt_tokens": usage.get("prompt_tokens"),
            "server_completion_tokens": usage.get("completion_tokens"),
            "server_cached_tokens": ptd.get("cached_tokens"),
            "server_reasoning_tokens": ctd.get("reasoning_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "latency_s": round(seconds, 3),
            "full_history_tokens_est": full_est,
            "n_messages": len(self.messages), "tail_start": self.tail_start,
            "n_compactions": self.n_compactions, "n_elisions": self.n_elisions, **extra,
        })

    # ---- compaction ------------------------------------------------------------------------
    def _compact(self, n_before: int) -> tuple[list[dict], int]:
        cfg = self.config
        if self.n_compactions >= cfg.max_compactions:
            self._event("context_exhausted", counted=n_before, why="max_compactions")
            raise ContextExhausted(_exit("ContextExhausted"))
        t0 = time.time()
        old_tail = self.tail_start
        bounds = self._boundaries()
        if not bounds:
            self._event("context_exhausted", counted=n_before, why="no boundary to drop")
            raise ContextExhausted(_exit("ContextExhausted"))

        if cfg.policy == "truncate":
            new_tail = self._truncate_boundary(bounds, int(cfg.truncate_to_frac * cfg.trigger_tokens))
        else:
            new_tail = self._tail_boundary(bounds, cfg.tail_tokens)

        view_at_trigger = self._view()
        dropped_tokens = sum(self._msg_tokens(i) for i in range(old_tail, new_tail))
        artifact_info: dict = {}
        if cfg.policy in ("summary", "elide"):
            text = self._compaction_call(view_at_trigger, prompts.SUMMARY_REQUEST)
            if text:
                self.artifact = prompts.SUMMARY_HEADER + text.strip()
            artifact_info = {"summary_ok": bool(text), "summary": text}
        elif cfg.policy == "state":
            artifact_info = self._update_state(view_at_trigger, new_tail)
        elif cfg.policy == "state_summary":
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_sum = pool.submit(self._compaction_call, view_at_trigger, prompts.SUMMARY_REQUEST)
                f_state = pool.submit(self._update_state, view_at_trigger, new_tail, False)
                text, artifact_info = f_sum.result(), f_state.result()
            parts = [prompts.STATE_SUMMARY_HEADER]
            if text:
                parts.append("## Your summary of the work so far\n" + text.strip() + "\n\n")
            parts.append(self.state.render("", cfg.artifact_chars).lstrip())
            self.artifact = "".join(parts)
            artifact_info = {**artifact_info, "summary_ok": bool(text), "summary": text}

        self.tail_start = new_tail
        self.n_compactions += 1
        view, n = self._view(), self._count(self._view())
        if n >= cfg.trigger_tokens:  # the tail alone is too big: keep only the newest turn group
            self.tail_start = bounds[-1]
            view, n = self._view(), self._count(self._view())
            if n >= cfg.trigger_tokens:
                self._event("context_exhausted", counted=n, why="cannot fit after compaction")
                raise ContextExhausted(_exit("ContextExhausted"))
        self._event("compaction", n=self.n_compactions, counted_before=n_before, counted_after=n,
                    dropped_messages=self.tail_start - old_tail, dropped_tokens_est=dropped_tokens,
                    full_history_tokens_est=sum(self._msg_tokens(i) for i in range(len(self.messages))),
                    seconds=round(time.time() - t0, 2),
                    artifact_tokens=self.counter.text_tokens(self.artifact) if self.artifact else 0,
                    **artifact_info)
        return view, n

    def _elide(self, n_before: int) -> tuple[list[dict], int]:
        """E: stub old write bodies (no model call); summarize as A only if that is not enough."""
        cfg = self.config
        t0 = time.time()
        bounds = self._boundaries()
        keep_from = self._tail_boundary(bounds, cfg.tail_tokens) if bounds else len(self.messages)
        stubbed: list[dict] = []
        for i in range(self.tail_start, keep_from):
            if i in self.elided:
                continue
            new, s = stub_message(self.messages[i])
            if new is not None:
                self.elided[i] = new
                stubbed += s
        view = self._view()
        n = self._count(view)
        enough = bool(stubbed) and n <= cfg.elide_to_frac * cfg.trigger_tokens
        if stubbed:
            self.n_elisions += 1
        self._event("elision", n=self.n_elisions, counted_before=n_before, counted_after=n,
                    writes_stubbed=len(stubbed), chars_removed=sum(x["chars"] for x in stubbed),
                    paths=[x["path"] for x in stubbed], enough=enough, kept_from=keep_from,
                    seconds=round(time.time() - t0, 2))
        if enough:
            return view, n
        return self._compact(n)

    def _tail_boundary(self, bounds: list[int], tail_tokens: int) -> int:
        """Earliest boundary whose tail fits in tail_tokens (at least the newest turn group)."""
        best = bounds[-1]
        total = sum(self._vmsg_tokens(i) for i in range(bounds[-1], len(self.messages)))
        for b in reversed(bounds[:-1]):
            total += sum(self._vmsg_tokens(i) for i in range(b, self._next_bound(bounds, b)))
            if total > tail_tokens:
                break
            best = b
        return best

    @staticmethod
    def _next_bound(bounds: list[int], b: int) -> int:
        j = bounds.index(b)
        return bounds[j + 1]

    def _truncate_boundary(self, bounds: list[int], target: int) -> int:
        """Smallest boundary such that [system, task] + messages[b:] counts <= target."""
        head = self._count(self.messages[:2])
        for b in bounds:  # cheap estimate first, then confirm with an exact count
            est = head + sum(self._msg_tokens(i) for i in range(b, len(self.messages)))
            if est <= target and self._count(self._view(tail_start=b)) <= target:
                return b
        return bounds[-1]

    def _compaction_call(self, view: list[dict], instruction: str) -> str | None:
        """One extra model call (no thinking, output capped at artifact_tokens). Same for A and T (TS makes both)."""
        msgs = api_view(view) + [{"role": "user", "content": instruction}]
        kwargs = dict(self.model.config.model_kwargs)
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        extra_body["chat_template_kwargs"] = {**(extra_body.get("chat_template_kwargs") or {}),
                                              "enable_thinking": False}
        counted = self.counter.count(msgs, tools=[BASH_TOOL])
        for attempt in range(3):
            t0 = time.time()
            try:
                resp = litellm.completion(model=self.model.config.model_name, messages=msgs,
                                          tools=[BASH_TOOL], tool_choice="none",
                                          max_tokens=self.config.artifact_tokens,
                                          extra_body=extra_body, **kwargs)
                dt = time.time() - t0
                self._log_call("compaction", msgs, counted, resp, dt)
                u = resp.usage
                with self._lock:
                    self.compaction_usage["calls"] += 1
                    self.compaction_usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                    self.compaction_usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
                    self.compaction_usage["seconds"] += dt
                msg = resp.choices[0].message
                text = msg.content or ""
                if not text and msg.tool_calls:  # the model answered through the tool anyway
                    try:
                        text = json.loads(msg.tool_calls[0].function.arguments).get("command", "")
                    except Exception:  # noqa: BLE001
                        text = ""
                return text
            except Exception as e:  # noqa: BLE001
                self._event("compaction_call_error", attempt=attempt, error=f"{type(e).__name__}: {e}"[:500])
                time.sleep(5 * (attempt + 1))
        return None

    def _update_state(self, view_at_trigger: list[dict], new_tail: int, render: bool = True) -> dict:
        cfg = self.config
        st = self.state
        before = st.model_json()
        req = prompts.STATE_REQUEST.format(state_json=before, max_requirements=cfg.max_requirements)
        text = self._compaction_call(view_at_trigger, req)
        obj = parse_json_object(text or "")
        if obj is None and text is not None:
            text2 = self._compaction_call(
                view_at_trigger, req + "\n\nYour previous reply was not a valid JSON object. "
                                       "Reply with the JSON object only.")
            obj = parse_json_object(text2 or "")
        if obj is not None:
            st.apply_model_update(obj, cfg.max_requirements)
        # Harness-maintained fields: measured, not written by the model.
        try:
            out = self.env.execute({"command": FILES_CMD})
            st.set_files(out.get("output", ""))
        except Exception as e:  # noqa: BLE001 (e.g. Submitted can't happen here; be defensive)
            self._event("state_files_error", error=str(e)[:300])
        st.set_last_test(self.messages)
        if render:
            self.artifact = st.render(prompts.STATE_HEADER, cfg.artifact_chars)
        return {"state_ok": obj is not None, "state_before": before, "state_after": st.model_json(),
                "files": len(st.files),
                "last_test": st.last_test.summary if st.last_test else None}

    # ---- trajectory ------------------------------------------------------------------------
    def serialize(self, *extra_dicts) -> dict:
        ctx = {"info": {"context": {
            "policy": self.config.policy, "n_compactions": self.n_compactions,
            "n_elisions": self.n_elisions, "elided_messages": sorted(self.elided),
            "reached_trigger": self.reached_trigger, "max_counted_input": self.max_counted,
            "tail_start": self.tail_start, "artifact": self.artifact,
            "state": self.state.to_dict() if self.state else None,
            "compaction_usage": self.compaction_usage,
        }}}
        return super().serialize(ctx, *extra_dicts)
