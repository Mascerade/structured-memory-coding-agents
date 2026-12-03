#!/bin/bash
# Assemble the public repository (structured-memory-coding-agents) in a staging folder.
#   tools/export_public.sh <dest_dir>
# Copies code, docs, raw per-run results (small files), per-phase trajectory archives, figures, the
# poster PDF and the demo page. Leaves out course material (project-info/), the blog draft (published
# on the course blog), internal status notes, local venvs and the third-party checkout.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:?usage: tools/export_public.sh <dest_dir>}"
mkdir -p "$DEST"

rsync -a --delete \
  --exclude '.venv/' --exclude 'third_party/' --exclude '__pycache__/' --exclude '.DS_Store' \
  --exclude 'project-info/' --exclude 'blog/' --exclude 'figs_calib/' --exclude 'docs/STATUS.md' --exclude 'docs/PLAN.md' --exclude 'docs/AI_USE_NOTES.md' \
  --exclude 'research_notes/' --exclude 'reports/' \
  --exclude 'poster/*.aux' --exclude 'poster/*.log' --exclude 'poster/*.fls' --exclude 'poster/*.fdb_latexmk' \
  --exclude 'poster/*.out' --exclude 'results/**/traj.json' --exclude 'results/**/run.log' \
  --exclude 'results/**/workspace.tar.gz' --exclude 'results/*.out' --exclude 'results/smoke/*.log' \
  --exclude 'results/.frozen_commit' --exclude '.git/' --exclude '.gitignore' \
  "$SRC/" "$DEST/"

# Trajectories: one compressed archive per phase (the full message logs behind every run).
# mini-swe-agent writes the model config, including the API key, into traj.json: redact every
# "api_key" value before archiving, then refuse if any key field survives.
mkdir -p "$DEST/results/trajectories"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
python3 - "$SRC/results" "$TMP" <<'PY'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
def scrub(o):
    if isinstance(o, dict):
        return {k: ("REDACTED" if k in ("api_key", "api-key", "authorization") else scrub(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(x) for x in o]
    return o
n = 0
for f in src.glob("*/*/traj.json"):
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scrub(json.loads(f.read_text())), indent=1))
    n += 1
print(f"redacted {n} trajectories")
PY
if grep -rl '"api_key": "[^R]' "$TMP" >/dev/null 2>&1; then echo "REFUSING: unredacted api_key in trajectories" >&2; exit 1; fi
for phase in calib main boundary ts e calib_e smoke; do
  if ls "$TMP/$phase"/*/traj.json >/dev/null 2>&1; then
    tar -C "$TMP" -cJf "$DEST/results/trajectories/$phase.tar.xz" $(cd "$TMP" && ls -d "$phase"/*/traj.json)
  fi
done

touch "$DEST/.nojekyll"   # GitHub Pages serves files as-is (the demo page)
cat > "$DEST/.gitignore" <<'EOF'
.venv/
third_party/
__pycache__/
*.pyc
.DS_Store
EOF

# Safety: nothing that looks like a key or a private path to a key file.
if grep -rIl -E "sk-[A-Za-z0-9]{20,}|hyi-[A-Za-z0-9]{10,}|BEGIN (RSA|OPENSSH) PRIVATE KEY" "$DEST" >/dev/null 2>&1; then
  echo "REFUSING: something that looks like a secret is in the export:" >&2
  grep -rIl -E "sk-[A-Za-z0-9]{20,}|hyi-[A-Za-z0-9]{10,}|BEGIN (RSA|OPENSSH) PRIVATE KEY" "$DEST" >&2
  exit 1
fi
du -sh "$DEST"; find "$DEST" -type f | wc -l
