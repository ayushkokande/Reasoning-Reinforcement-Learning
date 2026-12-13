#!/bin/bash
# Assemble a self-contained Hugging Face Space in build/space/:
# the dashboard, its exported data, and the reward code the checker tab imports.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f dashboard/data/results.json ] || { echo "run scripts/export_dashboard.py first" >&2; exit 1; }
rm -rf build/space
mkdir -p build/space/reasoning_rl
cp -R dashboard/app.py dashboard/README.md dashboard/findings.md dashboard/requirements.txt dashboard/.streamlit dashboard/data build/space/
cp reasoning_rl/__init__.py reasoning_rl/rewards.py reasoning_rl/math_grader.py build/space/reasoning_rl/
find build/space -name '.DS_Store' -delete
du -sh build/space
