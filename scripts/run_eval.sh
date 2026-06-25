#!/usr/bin/env bash
# Full evaluation pipeline: promptfoo (3 models x 52 tests) + RAGAS.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
: "${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"

mkdir -p results

echo "==> [1/3] promptfoo eval (52 test cases x 3 providers)"
npx promptfoo@latest eval -c promptfooconfig.yaml --output results/promptfoo_results.json

echo "==> [2/3] RAGAS eval (Claude as judge)"
python ragas_eval/run_ragas.py --out results/ragas_results.csv

echo "==> [3/3] Export summary"
python scripts/export_results.py

echo "Done. Launch the dashboard with: streamlit run dashboard/app.py"
