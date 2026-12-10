#!/bin/bash
# One-off setup on the Snellius login node (no GPU needed), from the repository root:
#     bash part4/snellius/setup.sh
# 1. a separate venv for the basal engine v3.0.3 (basal-engine on PyPI) (it pins its own transformers; the course venv stays as it is)
# 2. downloads the basal models once into $HF_HOME, so the GPU jobs do not wait on downloads
# 3. builds part 4's evaluation sets (part4/data, checked against part 3's stored labels) if they were not rsync'ed
set -euo pipefail
BASAL_VENV="${BASAL_VENV:-$HOME/envs/basal}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# uv's own Python, not the system one: Triton (--mode fast, basal-omni-pico's kernels, LoRA training) compiles a C
# launcher against Python.h at first start, and Snellius has no headers for /usr/bin/python3.12 (python3.12-devel)
if [ ! -x "$BASAL_VENV/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 --python-preference only-managed "$BASAL_VENV"
  else python3 -m venv "$BASAL_VENV"; fi
fi
PY="$BASAL_VENV/bin/python"
"$PY" -c "import os, sysconfig; raise SystemExit(not os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')))" || {
  echo "ERROR: $BASAL_VENV uses a Python without its C headers (Python.h), which Triton needs."
  echo "Remove it and run this script again: rm -rf $BASAL_VENV && bash part4/snellius/setup.sh"
  exit 1; }
# docs/INSTALL.md of v3.0.3: torch 2.11 for CUDA 12.8 first, then the engine. From 3.0 the package is basal-engine
# (import and commands stay `basal`); the PyPI project called "basal" is someone else's, never install it.
# finetune: peft for basal-finetune; flash-linear-attention: basal-omni-pico's Gated DeltaNet layers in --mode fast
if command -v uv >/dev/null; then PIP=(uv pip install --python "$PY"); else
  "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip --upgrade
  "$PY" -m pip install --quiet --upgrade pip; PIP=("$PY" -m pip install); fi
"${PIP[@]}" "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
"${PIP[@]}" "basal-engine[finetune]==3.0.3" "flash-linear-attention==0.5.2" \
    datasets pandas pyarrow scikit-learn scipy matplotlib
command -v gcc >/dev/null || echo "WARNING: no gcc on this node; --mode fast needs a C compiler (module load GCC)"
"$PY" -c "import basal, torch, transformers; print('basal', basal.__file__, '| torch', torch.__version__, '| transformers', transformers.__version__)"
"$PY" - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Remek/basal-omni-pico", "Remek/basal-3.0-mini", "Remek/basal-3.0-max", "Remek/basal-2.0-mini"]:
    snapshot_download(m)
    print("ok", m, flush=True)
PY
test -f part4/data/devtest.parquet || "$PY" -m part4.data
mkdir -p part4/results/slurm
echo "setup done"
