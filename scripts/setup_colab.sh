#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Select a GPU runtime (A100 recommended) before continuing.")
major, minor = torch.cuda.get_device_capability()
name = torch.cuda.get_device_name(0)
print(f"Using {name}; compute capability {major}.{minor}; torch {torch.__version__}; CUDA {torch.version.cuda}")
if major < 8:
    print("Warning: GPU compute capability < 8.0; BF16 acceleration requires Ampere or newer.")
PY

python -m pip install -r requirements-colab.txt
python -m pip install -e . --no-deps
python -m amis_rewire.train --help >/dev/null
echo "Environment ready."
