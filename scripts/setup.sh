#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--check" ]]; then
  command -v python3 >/dev/null
  command -v uv >/dev/null
  [[ -f pyproject.toml ]]
  [[ -d src/slipstream ]]
  printf '%s\n' 'Setup checks passed.'
  exit 0
fi

if [[ ! -d .venv ]]; then
  uv venv --python python3.12 .venv
fi
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest
printf '%s\n' 'Run predictions with: .venv/bin/python predict_race.py <year> <round>'
