"""Build docs/task_catalog.csv: one row per NL2Repo-Bench task.

Columns: task, tier, tests (declared), spec_bytes, spec_tokens_est, test_commands,
test_files, image_mb (compressed, from the GHCR manifest), python (from the image
config env), arch.

Reads only the pinned checkout in third_party/NL2RepoBench and the public GHCR
registry API (anonymous pull token); pulls no images.

Usage: python3 harness/task_catalog.py [--no-registry]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party" / "NL2RepoBench"
OUT = ROOT / "docs" / "task_catalog.csv"
REPO = "multimodal-art-projection/nl2repobench"
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


def _get(url: str, token: str | None = None, accept: str | None = None) -> bytes:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if accept:
        req.add_header("Accept", accept)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def registry_info(task: str) -> dict:
    """Compressed size (MB), python version and arch of <task>:1.0 on GHCR."""
    name = task.lower()  # GHCR repository names are lowercase
    try:
        tok = json.loads(_get(f"https://ghcr.io/token?scope=repository:{REPO}/{name}:pull"))["token"]
        man = json.loads(_get(f"https://ghcr.io/v2/{REPO}/{name}/manifests/1.0", tok, ACCEPT))
        if "manifests" in man:  # index: pick linux/amd64
            ent = next(m for m in man["manifests"]
                       if m.get("platform", {}).get("architecture") == "amd64")
            man = json.loads(_get(f"https://ghcr.io/v2/{REPO}/{name}/manifests/{ent['digest']}",
                                  tok, ACCEPT))
        size = sum(layer["size"] for layer in man["layers"])
        cfg = json.loads(_get(f"https://ghcr.io/v2/{REPO}/{name}/blobs/{man['config']['digest']}", tok))
        env = dict(e.split("=", 1) for e in cfg.get("config", {}).get("Env", []) if "=" in e)
        return {"image_mb": round(size / 1e6), "python": env.get("PYTHON_VERSION", ""),
                "arch": cfg.get("architecture", "")}
    except Exception as e:  # noqa: BLE001 - record and continue
        return {"image_mb": "", "python": "", "arch": f"ERR {type(e).__name__}: {e}"[:80]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-registry", action="store_true")
    args = ap.parse_args()

    tiers = {}
    with open(BENCH / "test_files" / "task_difficulty.csv", newline="") as f:
        for row in csv.DictReader(f):
            tiers[row["task-name"].strip().lower()] = row["Level"].strip()

    rows = []
    for d in sorted(p for p in (BENCH / "test_files").iterdir() if p.is_dir()):
        spec = d / "start.md"
        rows.append({
            "task": d.name,
            "tier": tiers.get(d.name.lower(), ""),
            "tests": int((d / "test_case_count.txt").read_text().strip()),
            "spec_bytes": spec.stat().st_size,
            "spec_tokens_est": spec.stat().st_size // 4,
            "test_commands": json.dumps(json.loads((d / "test_commands.json").read_text())),
            "test_files": json.dumps(json.loads((d / "test_files.json").read_text())),
        })

    if not args.no_registry:
        with ThreadPoolExecutor(8) as ex:
            for row, info in zip(rows, ex.map(lambda r: registry_info(r["task"]), rows)):
                row.update(info)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    missing = [r["task"] for r in rows if not r["tier"]]
    print(f"{len(rows)} tasks -> {OUT}; no tier: {missing}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
