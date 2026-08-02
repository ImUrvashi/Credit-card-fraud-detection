#!/usr/bin/env bash
# Copy dashboard files into deploy_artifacts/ after running ./run.sh.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f "results/model_comparison.csv" ]; then
  echo "No results/model_comparison.csv found — run ./run.sh first (full local pipeline)."
  exit 1
fi

source .venv/bin/activate
python3 -m src.prepare_deploy_artifacts
python3 scripts/prepare_deploy_dir.py

echo
echo "==> deploy_artifacts/ is ready. Review it, then:"
echo "      git add deploy_artifacts/ && git commit -m 'Update deploy artifacts' && git push"
