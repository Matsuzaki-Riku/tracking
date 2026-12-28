#!/usr/bin/env bash
set -euo pipefail

# Standalone end-to-end runner for the self-contained `3by1/` package.
# Usage:
#   ./run_all_3by1.sh               # reuse existing checkpoints if present
#   ./run_all_3by1.sh --retrain     # retrain all 4 SSL models from scratch
#   PYTHON=/path/to/python ./run_all_3by1.sh --retrain

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
  elif [[ -x "$SCRIPT_DIR/../.venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/../.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

echo "[1/3] Building/verifying 3x1_Trips dataset..."
"$PYTHON" "$SCRIPT_DIR/01_build_3x1_dataset.py"

echo "[2/3] Training/loading 3x1_Trips SSL models and running analysis..."
"$PYTHON" -u "$SCRIPT_DIR/02_train_and_analyze_3x1.py" "$@"

echo "[3/3] Generating 4 figures..."
"$PYTHON" "$SCRIPT_DIR/03_plot_3x1_figures.py"

echo "Done! Outputs are in $SCRIPT_DIR/{results,figures}"
