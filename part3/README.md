# Part 3: LLMs as NLI classifiers (MultiNLI)

The write-up, all results and plots are in [`project.ipynb`](project.ipynb). This file is how to reproduce them.

## Code

| file | what it does |
|---|---|
| `prior.py` | imports our projects 1/2 from the project 2 repository ([nlp_project2](https://github.com/Felix-Bergmann-Code/nlp_project2)) instead of copying them |
| `prepare.py` | builds every evaluation set (same folds and dev splits as projects 1/2) and exports project 1/2 predictions |
| `prompts.py` | framings, instructions, option orders, demonstrations, answer parsing |
| `llm.py` | model loading, constrained scoring (one forward pass, label probabilities), generation |
| `run_prompting.py` | 0-shot / few-shot / decoding experiments, selection on the tuning set, final evaluation |
| `finetune.py` | LoRA (and one full fine-tuning) sweep, final 5-fold runs |
| `paraphrase.py` | back-translation and LLM paraphrases of devtest, checked by an independent NLI model |
| `prior_eval.py` | our project 1/2 models on the new sets (inference only) |
| `analysis.py` | metrics, Bayesian / bootstrap comparisons, calibration, selective prediction, plots |
| `snellius/` | job scripts |

The course's `utils/` and `*.sh` files in this folder are the tutorial's and are not used by our code.

## Running it

Nothing trains on a laptop. On the laptop (data only, ~1 minute), with the project 2 repository at
`../project 2/nlp_project2` or `$NLP_PRIOR_REPO`:

```bash
python -m part3.prepare --export-prior
```

Copy the repository, including the prepared data (git-ignored), to Snellius:

```bash
rsync -av --exclude '__pycache__' --exclude '.git' ./ <user>@snellius.surf.nl:~/nlp_3/
```

On Snellius, from `~/nlp_3` (our project 2 repository with its trained models must be at `~/nlp_project2`):

```bash
bash part3/snellius/setup.sh         # login node: libraries + model downloads, once
bash part3/snellius/submit_all.sh    # all jobs, with dependencies
squeue -u $USER                      # progress; logs in part3/results/slurm/
```

| job | GPUs | expected A100 time |
|---|---|---|
| `prompting.job` (3 models) | 3 in parallel | ~2.5 h in total |
| `paraphrase.job` | 1 | ~0.5 h |
| `lora_sweep.job` (16 runs) | 4 in parallel | ~1 h in total |
| `lora_final.job` (5 folds, after the sweep) | 5 in parallel | ~1.5 h in total |
| `eval_extra.job` (after all others) | 1 | ~0.5 h |

We budgeted 6–7 A100 hours ≈ **800–900 SBU** (128 SBU per A100 hour; Slurm bills the time actually used, not the
`--time` limit). The actual run needed far less: about 2 A100 hours of measured run time (~250 SBU, plus model
loading and job start-up; the notebook's compute appendix has the breakdown). Every script skips finished results,
so a job that hits its time limit can be resubmitted as is.

`setup.sh` installs with `python -m pip`: the course venv on Snellius has no pip of its own, so a bare `pip` installs
into another Python and the jobs then fail with `No module named 'transformers'`.

Bring the results back (small: predictions, logs, metadata; the LoRA adapters stay on Snellius) and run the notebook:

```bash
rsync -av --exclude 'adapter' <user>@snellius.surf.nl:~/nlp_3/part3/results/ part3/results/
```
