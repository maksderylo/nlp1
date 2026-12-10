# Sourced by every part 3 job: environment, caches, logging. Jobs are submitted from the repository root (~/nlp_3).
set -euo pipefail
source "${VENV:-$HOME/envs/nlp1-2026}/bin/activate"
export NLP_PRIOR_REPO="${NLP_PRIOR_REPO:-$HOME/nlp_project2}"   # our projects 1/2 (code, final models, embeddings)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname) at $(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
git -C "$PWD" log -1 --format='code: %h %s' || true
