#!/bin/bash
set -e

# Detect python binary
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "ERROR: no python binary found. Activate your venv first." >&2
    exit 1
fi

# Activate venv if present (checks common locations)
for VENV_PATH in ./venv ../venv ./.venv ../.venv; do
    if [ -f "$VENV_PATH/bin/activate" ]; then
        source "$VENV_PATH/bin/activate"
        PYTHON=python
        # Also set PYTHONPATH as a fallback for externally-managed envs
        SITE_PACKAGES=$(find "$VENV_PATH/lib" -maxdepth 2 -name "site-packages" 2>/dev/null | head -1)
        if [ -n "$SITE_PACKAGES" ]; then
            export PYTHONPATH="$SITE_PACKAGES:$PYTHONPATH"
        fi
        echo "Activated venv at $VENV_PATH (site-packages: $SITE_PACKAGES)"
        break
    fi
done

echo "Using: $($PYTHON --version) at $(which $PYTHON)"

$PYTHON -m training.train_baseline
$PYTHON -m training.train_concept_predictor
$PYTHON -m training.train_cbm --mode joint
$PYTHON -m training.train_cbm --mode independent
$PYTHON -m training.train_hybrid --dropout 0.0
$PYTHON -m training.run_dropout_sweep
$PYTHON -m evaluation.run_interventions
$PYTHON -m scripts.generate_report_data
pytest tests/ -v

echo ""
echo "All steps complete."
