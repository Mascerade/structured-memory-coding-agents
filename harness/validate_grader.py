"""Instrument check per task: build the agent sandbox image, check it for leaks,
and validate the official grader on an empty and (best effort) a reference submission.

For each task (in the order given):
  1. Sandbox image  fp-sandbox/<task>:1  = the task's grading image with /workspace
     emptied (hidden tests + upstream packaging gone) and any .pth / .egg-link /
     __editable__ finder that points into /workspace removed. Same Python, same
     preinstalled dependencies; agent containers run it with --network none.
  2. Leak checks in the sandbox: /workspace empty; no test files named like the hidden
     ones anywhere on the filesystem; the upstream distribution is not installed outside
     /workspace (pip show).
  3. Empty submission (only start.md) graded with the official grader -> must be <= 10%.
  4. Reference (best effort): the upstream sdist at the version named in the image's own
     setup.py / pyproject (`pip download --no-binary :all:`), graded the same way.
     Recorded for inspection; it gates validity only when available (>= 50% required;
     < 90% is flagged), because a PyPI release can differ from the benchmark's snapshot.

Writes docs/grader_validation.json (merged, keyed by task) and docs/grader_validation.md.

Usage (on the box): .venv/bin/python harness/validate_grader.py cherry jsonlines ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import grade, task_spec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "docs" / "grader_validation.json"
OUT_MD = ROOT / "docs" / "grader_validation.md"
REG = "ghcr.io/multimodal-art-projection/nl2repobench"
EMPTY_MAX = 0.10
REF_MIN, REF_FLAG = 0.50, 0.90

SANDBOX_DOCKERFILE = r"""FROM {base}
RUN set -e; rm -rf /workspace; mkdir -p /workspace; \
    PY=$(command -v python || command -v python3); \
    for d in $($PY -c 'import site; print(" ".join(site.getsitepackages() + [site.getusersitepackages()]))'); do \
      [ -d "$d" ] || continue; \
      for f in "$d"/*.pth "$d"/*.egg-link "$d"/__editable__*; do \
        [ -f "$f" ] && grep -q '/workspace' "$f" && rm -f "$f" && echo "removed $f"; \
      done; \
    done; true
WORKDIR /workspace
"""


def sh(cmd: list[str], timeout: int = 600, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def sandbox_tag(task: str) -> str:
    return f"fp-sandbox/{task.lower()}:1"


def build_sandbox(task: str) -> dict:
    base = f"{REG}/{task}:1.0"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "Dockerfile").write_text(SANDBOX_DOCKERFILE.format(base=base))
        p = sh(["docker", "build", "-q", "-t", sandbox_tag(task), d], timeout=900)
    return {"ok": p.returncode == 0, "log": (p.stdout + p.stderr)[-1500:]}


def upstream_dist(task: str) -> dict:
    """Name and version of the upstream distribution, read from the grading image."""
    script = r"""
cd /workspace
PY=$(command -v python || command -v python3)
if [ -f setup.py ]; then
  $PY setup.py --name --version 2>/dev/null | tail -n 2
fi
if [ -f pyproject.toml ]; then
  $PY - <<'EOF'
try:
    import tomllib
except ImportError:
    import tomli as tomllib
d = tomllib.load(open("pyproject.toml", "rb"))
p = d.get("project") or d.get("tool", {}).get("poetry", {})
print(p.get("name", "")); print(p.get("version", ""))
EOF
fi
"""
    p = sh(["docker", "run", "--rm", "--network", "none", f"{REG}/{task}:1.0", "sh", "-c", script],
           timeout=120)
    lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    name, version = (lines[0], lines[1]) if len(lines) >= 2 else ("", "")
    return {"name": name, "version": version}


def hidden_test_names(task: str) -> list[str]:
    """Basenames of the hidden test files in the grading image (names only, not contents)."""
    spec = task_spec(task)
    paths = " ".join(f"'/workspace/{t}'" for t in spec["test_files"])
    p = sh(["docker", "run", "--rm", "--network", "none", f"{REG}/{task}:1.0", "sh", "-c",
            f"find {paths} -type f -name '*.py' 2>/dev/null"], timeout=120)
    names = {Path(ln.strip()).name for ln in p.stdout.splitlines() if ln.strip()}
    return sorted(names - {"__init__.py", "conftest.py"})


def leak_checks(task: str, dist_name: str) -> dict:
    names = hidden_test_names(task)
    find_expr = " -o ".join(f"-name '{n}'" for n in names) or "-name __none__"
    script = f"""
echo "WS=$(ls -A /workspace | wc -l)"
echo "TESTHITS=$(find / -xdev -type f \\( {find_expr} \\) -not -path '/proc/*' 2>/dev/null | grep -v -E 'site-packages|dist-packages|/usr/lib/python' | head -5 | tr '\\n' ' ')"
PY=$(command -v python || command -v python3)
if [ -n "{dist_name}" ]; then echo "PIPLOC=$($PY -m pip show {dist_name} 2>/dev/null | grep -i '^Location' | head -1)"; fi
"""
    p = sh(["docker", "run", "--rm", "--network", "none", sandbox_tag(task), "sh", "-c", script],
           timeout=300)
    kv = dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln)
    ws_empty = kv.get("WS", "").strip() == "0"
    test_hits = kv.get("TESTHITS", "").strip()
    piploc = kv.get("PIPLOC", "").strip()
    installed_outside = bool(piploc) and "/workspace" not in piploc
    return {"hidden_test_files": len(names), "workspace_empty": ws_empty,
            "test_file_hits": test_hits, "pip_location": piploc,
            "upstream_installed_outside_workspace": installed_outside,
            "ok": ws_empty and not test_hits and not installed_outside and len(names) > 0}


def reference_workspace(task: str, dist: dict, dest: Path) -> dict:
    pinned = bool(dist["name"]) and dist["name"].upper() != "UNKNOWN" and bool(dist["version"]) \
        and dist["version"] != "0.0.0"
    req = f"{dist['name']}=={dist['version']}" if pinned else task  # fallback: task name, latest
    with tempfile.TemporaryDirectory() as d:
        p = sh(["docker", "run", "--rm", "-v", f"{d}:/out", f"{REG}/{task}:1.0", "sh", "-c",
                f"pip download --no-deps --no-binary :all: -q -d /out '{req}'; "
                f"chmod -R a+rw /out"], timeout=600)
        sdists = list(Path(d).glob("*.tar.gz")) + list(Path(d).glob("*.zip"))
        if not sdists:
            return {"available": False, "why": f"pip download failed: {(p.stderr or p.stdout)[-300:]}"}
        src = sdists[0]
        tmp = Path(d, "x")
        tmp.mkdir()
        if src.suffix == ".zip":
            shutil.unpack_archive(str(src), str(tmp))
        else:
            with tarfile.open(src) as tf:
                tf.extractall(tmp, filter="data")
        roots = [c for c in tmp.iterdir() if c.is_dir()]
        root = roots[0] if len(roots) == 1 else tmp
        shutil.copytree(root, dest)
    return {"available": True, "sdist": src.name, "pinned": pinned}


def validate(task: str) -> dict:
    spec = task_spec(task)
    res: dict = {"task": task, "declared_tests": spec["tests"]}
    b = build_sandbox(task)
    res["sandbox_build"] = {"ok": b["ok"], "log_tail": b["log"][-400:]}
    if not b["ok"]:
        res.update(valid=False, why="sandbox build failed")
        return res
    dist = upstream_dist(task)
    res["upstream"] = dist
    pip_name = dist["name"] if dist["name"] and dist["name"].upper() != "UNKNOWN" else task
    res["leaks"] = leak_checks(task, pip_name)

    with tempfile.TemporaryDirectory() as d:
        ws = Path(d, "workspace")
        ws.mkdir()
        (ws / "start.md").write_text(spec["spec"])
        e = grade(task, ws, gid=f"val-empty-{task}")
        res["empty"] = {k: e.get(k) for k in ("status", "passed", "total", "frac", "error",
                                               "grade_seconds")}

        ref_ws = Path(d, "ref", "workspace")
        ref_ws.parent.mkdir()
        r = reference_workspace(task, dist, ref_ws)
        if r["available"]:
            g = grade(task, ref_ws, gid=f"val-ref-{task}")
            r.update({k: g.get(k) for k in ("status", "passed", "total", "frac", "error",
                                            "grade_seconds")})
        res["reference"] = r

    why = []
    if not res["leaks"]["ok"]:
        why.append("leak check failed")
    if res["empty"]["status"] != "success":
        why.append(f"empty grading {res['empty']['status']}")
    elif (res["empty"]["frac"] or 0) > EMPTY_MAX:
        why.append(f"empty submission scores {res['empty']['frac']:.0%}")
    if r.get("available") and r.get("status") == "success" and (r.get("frac") or 0) < REF_MIN:
        why.append(f"reference scores {r['frac']:.0%}")
    res["flag_reference_below_90"] = bool(r.get("available") and (r.get("frac") or 0) < REF_FLAG)
    res["valid"] = not why
    res["why"] = "; ".join(why)
    return res


def write_md(allres: dict) -> None:
    lines = ["# Grader validation", "",
             "Generated by `harness/validate_grader.py` (official NL2Repo grader, unchanged).", "",
             "| task | tests | sandbox leaks | empty | reference (PyPI sdist) | valid |",
             "|---|---|---|---|---|---|"]
    for t, r in allres.items():
        lk = r.get("leaks", {})
        leak = "ok" if lk.get("ok") else f"FAIL {lk}"
        em = r.get("empty", {})
        e = f"{em.get('passed')}/{em.get('total')}" if em.get("status") == "success" else em.get("status")
        rf = r.get("reference", {})
        if rf.get("available") and rf.get("status") == "success":
            ref = f"{rf.get('passed')}/{rf.get('total')} ({rf['frac']:.0%}) {rf.get('sdist', '')}"
        else:
            ref = f"n/a: {rf.get('why', rf.get('status', ''))}"[:80]
        lines.append(f"| {t} | {r.get('declared_tests')} | {leak} | {e} | {ref} | "
                     f"{'yes' if r.get('valid') else 'NO: ' + r.get('why', '')} |")
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("-j", "--jobs", type=int, default=3)
    args = ap.parse_args()
    allres = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    with ThreadPoolExecutor(args.jobs) as ex:
        for r in ex.map(validate, args.tasks):
            allres[r["task"]] = r
            print(json.dumps({k: r.get(k) for k in ("task", "valid", "why")}), flush=True)
            OUT_JSON.write_text(json.dumps(allres, indent=2) + "\n")
    write_md(allres)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
