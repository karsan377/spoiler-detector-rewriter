#!/usr/bin/env bash
# Shared setup for Nautilus jobs, run from the repo root inside the container.
# Installs the package, downloads the dataset, and rebuilds data/processed and
# data/eval_sets. Everything is seeded, so the splits match a laptop run exactly.
set -euo pipefail

nvidia-smi -L || echo "no GPU visible"
pip install -q -e ".[data,gpu]"
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/build_eval_sets.py
