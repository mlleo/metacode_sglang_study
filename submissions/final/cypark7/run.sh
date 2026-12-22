#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$repo_root"

out="${1:-results/final/mixed-repro}"
if [[ -e "$out" ]]; then
  echo "Choose a new output directory: $out" >&2
  exit 1
fi

python3 final_projects/run.py mixed \
  --config-file submissions/final/cypark7/my_configs.json \
  --configs baseline,mixed_512 \
  --profiles standard,stress \
  --seeds 22,33,44 \
  --order paired \
  --out "$out"

python3 final_projects/analyze.py "$out" \
  --chat-itl-ms 20 --chat-gap-ms 200 \
  --csv "$out/summary.csv" \
  --plot "$out/summary.png"
