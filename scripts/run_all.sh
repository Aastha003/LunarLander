#!/usr/bin/env bash
# Runs every experiment (E1-E4 + SB3 reference) two at a time, then E5 robustness and the analysis.
# Usage: bash scripts/run_all.sh [n_parallel]
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
P=${1:-2}
cat scripts/jobs.txt | xargs -P "$P" -I{} bash -c 'name=$(echo "{}" | tr " " "_" | tr -d "-" | cut -c1-120); {} > "logs/$name.log" 2>&1; echo "finished: {}"'
python3 robustness.py --episodes 50
python3 analysis.py
