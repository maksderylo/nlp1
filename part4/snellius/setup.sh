#!/bin/bash
# One-off setup on the Snellius login node (no GPU needed), from the repository root:
#     bash part4/snellius/setup.sh
# 1. a separate venv for the basal engine v3.0.3 (it pins its own transformers; the course venv stays as it is)
# 2. downloads the basal models once into $HF_HOME, so the GPU jobs do not wait on downloads
# 3. builds part 4's evaluation sets (part4/data, checked against part 3's stored labels) if they were not rsync'ed
set -euo pipefail
BASAL_VENV="${BASAL_VENV:-$HOME/envs/basal}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [ ! -x "$BASAL_VENV/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 "$BASAL_VENV"; else python3 -m venv "$BASAL_VENV"; fi
fi
PY="$BASAL_VENV/bin/python"
"$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip --upgrade
# torch built for CUDA 12.8 (A100 and H100 drivers on Snellius support it), then the engine and our analysis libraries
"$PY" -m pip install --quiet "torch>=2.11" --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install --quiet "basal @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.3.tar.gz" \
    datasets pandas pyarrow scikit-learn scipy matplotlib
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
