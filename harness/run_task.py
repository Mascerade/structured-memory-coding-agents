"""One experimental run: sandbox container -> mini-swe-agent with one context policy -> official grade.

  .venv/bin/python harness/run_task.py --task jsonlines --arm T --budget 64k --rep 1 \
      --out results/calib/jsonlines__T__64k__r1

Writes into --out:
  traj.json          mini-swe-agent trajectory (full message log + context info)
  calls.jsonl        one line per model call (counted tokens by component, server usage, latency)
  events.jsonl       compactions, state updates, exits
  workspace.tar.gz   the final /workspace
  grade.json         official grader output
  result.json        the row used by the analysis
The model endpoint comes from FP_API_BASE (default http://172.17.0.1:30000/v1, the laptop relay
on the box's Docker bridge) and FP_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

import prompts  # noqa: E402
from grade import grade, task_spec  # noqa: E402

ARMS = {"B1": "unmodified", "B2": "truncate", "A": "summary", "T": "state",
        "TS": "state_summary", "E": "elide"}  # TS, E: exploratory arms added after the pre-registered study
BUDGETS = {  # total per-call budget = trigger (input) + reply allowance
    "64k": {"trigger_tokens": 48_000, "reply_tokens": 16_000},
    "128k": {"trigger_tokens": 96_000, "reply_tokens": 32_000},
}
RUN_DEFAULTS = {
    "step_limit": 150,
    "wall_time_limit_seconds": 60 * 60,
    "command_timeout": 180,
    "max_consecutive_format_errors": 10,
}
TAIL_FRAC = 0.25        # A/T keep the newest ~25% of the trigger as raw turns
TRUNCATE_FRAC = 0.50    # B2 truncates to 50% of the trigger
ARTIFACT_TOKENS = 4096  # A/T compaction-call output cap (same for both)
SERVED_MODEL = os.environ.get("FP_MODEL", "openai/cs2680-model")


def sandbox_tag(task: str) -> str:
    return f"fp-sandbox/{task.lower()}:1"


def tier_of(task: str) -> str:
    import csv
    for row in csv.DictReader(open(HERE.parent / "docs" / "task_catalog.csv")):
        if row["task"] == task:
            return row["tier"]
    return ""


def copy_workspace(env, dest_tar: Path) -> None:
    """Tar /workspace inside the container and copy it out (mini-swe-agent programbench pattern)."""
    env.execute({"command": "tar -czf /tmp/_ws.tar.gz -C /workspace ."}, timeout=300)
    subprocess.run(["docker", "cp", f"{env.container_id}:/tmp/_ws.tar.gz", str(dest_tar)],
                   check=True, capture_output=True, text=True, timeout=300)


def sum_calls(calls_path: Path) -> dict:
    agg = {"agent_calls": 0, "compaction_calls": 0, "input_tokens": 0, "output_tokens": 0,
           "cached_tokens": 0, "reasoning_tokens": 0, "max_counted_input": 0,
           "max_full_history_est": 0, "format_errors": 0, "model_seconds": 0.0}
    if not calls_path.exists():
        return agg
    for ln in calls_path.read_text().splitlines():
        c = json.loads(ln)
        agg["agent_calls" if c["kind"] == "agent" else "compaction_calls"] += 1
        agg["input_tokens"] += c.get("server_prompt_tokens") or 0
        agg["output_tokens"] += c.get("server_completion_tokens") or 0
        agg["cached_tokens"] += c.get("server_cached_tokens") or 0
        agg["reasoning_tokens"] += c.get("server_reasoning_tokens") or 0
        agg["model_seconds"] += c.get("latency_s") or 0
        agg["format_errors"] += 1 if c.get("format_error") else 0
        if c["kind"] == "agent":
            agg["max_counted_input"] = max(agg["max_counted_input"], c["counted_input"])
            agg["max_full_history_est"] = max(agg["max_full_history_est"], c["full_history_tokens_est"])
    agg["model_seconds"] = round(agg["model_seconds"], 1)
    return agg


def run(task: str, arm: str, budget: str, rep: int, out: Path, limits: dict) -> dict:
    import warnings

    import litellm
    litellm.suppress_debug_info = True
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    from agents import ContextAgent

    out.mkdir(parents=True, exist_ok=True)
    for f in ("calls.jsonl", "events.jsonl"):
        (out / f).unlink(missing_ok=True)
    spec = task_spec(task)
    b = BUDGETS[budget]
    run_id = out.name
    t_start = time.time()
    result = {"run_id": run_id, "task": task, "tier": tier_of(task), "arm": arm,
              "policy": ARMS[arm], "budget": budget, "rep": rep, **b, "limits": limits,
              "started": t_start}
    env = agent = None
    try:
        env = DockerEnvironment(
            image=sandbox_tag(task), cwd="/workspace", timeout=limits["command_timeout"],
            container_timeout="3h", pull_timeout=300,
            run_args=["--rm", "--network", "none", "--cpus", "2", "--memory", "6g"],
            env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off",
                 "TQDM_DISABLE": "1", "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
            f.write(spec["spec"])
        subprocess.run(["docker", "cp", f.name, f"{env.container_id}:/workspace/start.md"],
                       check=True, capture_output=True, timeout=60)
        os.unlink(f.name)

        model = LitellmModel(
            model_name=SERVED_MODEL,
            model_kwargs={"api_base": os.environ.get("FP_API_BASE", "http://172.17.0.1:30000/v1"),
                          "api_key": os.environ.get("FP_API_KEY", "none"), "timeout": 900},
            cost_tracking="ignore_errors",
            observation_template=prompts.OBSERVATION_TEMPLATE,
            format_error_template=prompts.FORMAT_ERROR_TEMPLATE)
        trigger = b["trigger_tokens"]
        agent = ContextAgent(
            model, env,
            system_template=prompts.SYSTEM_TEMPLATE, instance_template=prompts.INSTANCE_TEMPLATE,
            step_limit=limits["step_limit"], wall_time_limit_seconds=limits["wall_time_limit_seconds"],
            cost_limit=0, max_consecutive_format_errors=limits["max_consecutive_format_errors"],
            output_path=out / "traj.json", policy=ARMS[arm],
            trigger_tokens=trigger, reply_tokens=b["reply_tokens"],
            truncate_to_frac=TRUNCATE_FRAC, tail_tokens=int(TAIL_FRAC * trigger),
            artifact_tokens=ARTIFACT_TOKENS, calls_log=out / "calls.jsonl",
            events_log=out / "events.jsonl")
        info = agent.run(task=prompts.NL2REPO_INSTRUCTION, spec=spec["spec"])
        result["exit_status"] = info.get("exit_status")
    except Exception as e:  # noqa: BLE001 - infrastructure failure; recorded for the rerun rule
        result["exit_status"] = f"error:{type(e).__name__}"
        result["error"] = f"{e}\n{traceback.format_exc()}"[-3000:]
    finally:
        result["agent_seconds"] = round(time.time() - t_start, 1)
        if agent is not None:
            result.update(n_compactions=agent.n_compactions, n_elisions=agent.n_elisions,
                          reached_trigger=agent.reached_trigger,
                          compaction_usage=agent.compaction_usage, steps=agent.n_calls)
        if env is not None and env.container_id:
            try:
                copy_workspace(env, out / "workspace.tar.gz")
            except Exception as e:  # noqa: BLE001
                result["copy_error"] = str(e)[:500]
            env.cleanup()

    result.update(sum_calls(out / "calls.jsonl"))
    # Grade the final workspace with the official grader.
    if (out / "workspace.tar.gz").exists():
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "workspace"
            ws.mkdir()
            with tarfile.open(out / "workspace.tar.gz") as tf:
                tf.extractall(ws, filter="data")
            result["workspace_files"] = sum(1 for p in ws.rglob("*") if p.is_file())
            g = grade(task, ws, gid=run_id.replace("_", "-").lower()[:60])
        (out / "grade.json").write_text(json.dumps(g, indent=2))
        cmds = g.get("commands") or []
        pip = [c for c in cmds if c["command"].lstrip().startswith("pip install")]
        result.update(grade_status=g.get("status"), passed=g.get("passed", 0),
                      declared_tests=spec["tests"], frac=g.get("frac", 0.0),
                      full_pass=bool(g.get("status") == "success" and g.get("frac", 0) >= 1.0),
                      install_ok=(all(c["exit_code"] == 0 for c in pip) if pip else None),
                      grade_seconds=g.get("grade_seconds"))
    else:
        result.update(grade_status="no_workspace", passed=0, declared_tests=spec["tests"],
                      frac=0.0, full_pass=False, install_ok=None)
    result["wall_seconds"] = round(time.time() - t_start, 1)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--budget", default="64k", choices=list(BUDGETS))
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step-limit", type=int, default=RUN_DEFAULTS["step_limit"])
    ap.add_argument("--wall-time", type=int, default=RUN_DEFAULTS["wall_time_limit_seconds"])
    args = ap.parse_args()
    limits = dict(RUN_DEFAULTS, step_limit=args.step_limit, wall_time_limit_seconds=args.wall_time)
    r = run(args.task, args.arm, args.budget, args.rep, args.out, limits)
    print(json.dumps({k: r.get(k) for k in ("run_id", "exit_status", "steps", "n_compactions",
                                            "passed", "declared_tests", "frac", "wall_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
