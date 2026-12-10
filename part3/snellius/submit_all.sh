#!/bin/bash
# Submit every part 3 job with the right dependencies, from the repository root (after setup.sh):
#     bash part3/snellius/submit_all.sh
# prompting (3 GPUs) | paraphrase (1 GPU) | LoRA sweep (4 GPUs) -> LoRA final (5 GPUs) -> extra evaluation (1 GPU)
# Expected cost: ~6-7 A100 hours (~800-900 SBU at 128 SBU per GPU hour); Slurm bills the time jobs actually run.
set -euo pipefail
mkdir -p part3/results/slurm
prompt=$(sbatch --parsable part3/snellius/prompting.job)
para=$(sbatch --parsable part3/snellius/paraphrase.job)
sweep=$(sbatch --parsable part3/snellius/lora_sweep.job)
# afterany: one failed run (e.g. out of memory) must not block the rest; every script uses what is there
final=$(sbatch --parsable --dependency=afterany:${sweep} part3/snellius/lora_final.job)
extra=$(sbatch --parsable --dependency=afterany:${prompt}:${para}:${final} part3/snellius/eval_extra.job)
echo "prompting ${prompt} | paraphrase ${para} | lora sweep ${sweep} -> lora final ${final} -> extra eval ${extra}"
echo "progress: squeue -u \$USER ; tail -f part3/results/slurm/*.out"
