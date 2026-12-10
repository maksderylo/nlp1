#!/bin/bash
# One-off setup on the Snellius login node (no GPU needed), from the repository root:
#     bash part3/snellius/setup.sh
# 1. installs the Hugging Face libraries part 3 needs into the course venv (the course requirements.txt has none)
# 2. downloads every model once into $HF_HOME, so the GPU jobs do not wait on downloads
# 3. checks that the prepared data (rsync'ed from a Mac, or built here) and our project 2 repository are in place
set -euo pipefail
source "${VENV:-$HOME/envs/nlp1-2026}/bin/activate"
export NLP_PRIOR_REPO="${NLP_PRIOR_REPO:-$HOME/nlp_project2}"
# python -m pip: a bare `pip` can belong to another Python (e.g. ~/.local or a module) and install outside the venv
python -m pip --version >/dev/null 2>&1 || python -m ensurepip --upgrade
python -m pip install --quiet "transformers>=4.56" peft accelerate sentencepiece sacremoses protobuf
python -c "import transformers, peft; print('transformers', transformers.__version__, '| peft', peft.__version__)"
python - <<'PY'
from huggingface_hub import snapshot_download
models = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
          "Qwen/Qwen2.5-7B-Instruct", "Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en",
          "cross-encoder/nli-deberta-v3-base"]
skip = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*", "rust_model*",
        "*.gguf", "coreml/*"]
for m in models:
    snapshot_download(m, ignore_patterns=skip)
    print("ok", m, flush=True)
PY
test -f part3/data/train.parquet || python -m part3.prepare
test -d "$NLP_PRIOR_REPO/part2" || { echo "project 2 repository not found at $NLP_PRIOR_REPO"; exit 1; }
python -c "from part3 import prior; print('projects 1/2 from', prior.prior_repo()); prior.load('part2.nli'); print('ok')"
mkdir -p part3/results/slurm
echo "setup done"
