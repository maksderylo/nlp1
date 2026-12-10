# Part 4: does a decision model beat our NLI systems?

basal (Kinas, 2026; [github.com/rkinas/basal](https://github.com/rkinas/basal)) is an open *decision model*: it reads a
state and a typed question and returns a calibrated probability for every allowed answer in one forward pass, without
generating text (the same idea as Jev, TypeSafe AI, 2026). Our part 3 scorer did this by hand with a prompted Qwen. Here
we run basal on exactly the pairs of projects 1-3 and compare it with every earlier system using part 3's own metrics
and tests.

## Code

| file | what it does |
|---|---|
| `data.py` | rebuilds part 3's evaluation sets without the project 2 repository and checks each one against the gold labels part 3 stored (same sizes, same labels in the same order) |
| `run_basal.py` | sends every pair to a basal server: state `{premise, hypothesis}`, one `choice` question per instruction wording (part 3's minimal / definitions / MNLI-guidelines), option keys hidden; writes part 3's results format |
| `compare.py` | basal next to projects 1-3: accuracy on every set, Bayesian correlated t-test on the 5 cv folds (ROPE +-1 point), paired bootstrap on test, ECE, selective prediction, option-order sensitivity |
| `finetune_data.py` | the LoRA training pairs per fold, drawn as part 3 drew them |
| `snellius/` | `setup.sh` (login node, once), `basal.job` (zero-shot, one model per array task) and `finetune.job` (LoRA per fold, `SMOKE=1` for a 10-minute check) |

## Protocol

1. The instruction wording is chosen on part 3's tuning set (1,500 training pairs), as part 3 chose its prompts.
2. The chosen wording is run on cv0-4, devtest, test, dev mismatched, SNLI, HANS and the two distractors.
3. The option-order probe asks the chosen wording in all 6 orders of (entailment, neutral, contradiction).
4. Probabilities are basal's calibrated ones (the shipped `CALIBRATION.json`, a temperature per question type).

basal is used zero-shot: it never sees MNLI training pairs from us. Its own training data are not published, so it may
have seen MNLI, SNLI or HANS.

## Running it

Laptop (RTX A1000, 4 GB): basal-2.0-mini (1.5B) and basal-omni-pico (0.8B) fit, in eager mode (for pico, swap the
model and `--name basal-omni-pico`, then `compare --name basal-2.0-mini basal-omni-pico`):

```bash
uv venv --python 3.14 part4/.venv
uv pip install --python part4/.venv/bin/python "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python part4/.venv/bin/python "basal @ https://github.com/rkinas/basal/archive/refs/tags/v2.8.1.tar.gz" \
    datasets pandas pyarrow scikit-learn scipy matplotlib baycomp tabulate
part4/.venv/bin/python -m part4.data                     # ~1 min, checks the sets against part 3
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True part4/.venv/bin/basal-serve --model Remek/basal-2.0-mini \
    --mode eager --device cuda --max-batch 4 --deterministic --port 8000
part4/.venv/bin/python -m part4.run_basal --name basal-2.0-mini --sets tune               # choose the wording
part4/.venv/bin/python -m part4.run_basal --name basal-2.0-mini --sets all --variants <chosen>
part4/.venv/bin/python -m part4.run_basal --name basal-2.0-mini --sets devtest --orders   # 6 option orders of the chosen wording
part4/.venv/bin/python -m part4.compare --name basal-2.0-mini
```

`--mode fast` (CUDA graphs) runs out of memory on 4 GB: the 3.2 GB of weights leave no room for its key/value buffers.
About 5 pairs per second with three questions each, 12 with one (pico: 6 and 15).

The engine is not exactly invariant to how many questions share a request: the chosen wording asked alone (the base
order of the option-order run) gives 75.5% on devtest, asked next to the two other wordings 75.3%. Compare systems
on runs made the same way.

Snellius (A100 / H100), after `rsync` of `part4/` (without `.venv`, `data/cache`, `results`, `logs`):

```bash
bash part4/snellius/setup.sh            # login node, once: engine v3.0.3 venv, model downloads
sbatch --array=0 --time=00:30:00 --export=ALL,SMOKE=1 part4/snellius/finetune.job   # does LoRA on pico run at all?
sbatch part4/snellius/basal.job         # zero-shot basal-3.0-mini and 3.0-max; finished pairs are kept, so resubmit on timeout
sbatch part4/snellius/finetune.job      # LoRA on basal-omni-pico, 5 folds; BASE=basal-2.0-mini / basal-3.0-mini for others
```

then bring `part4/results/` back and run
`python -m part4.compare --name basal-2.0-mini basal-omni-pico basal-3.0-mini basal-3.0-max --finetuned basal-omni-pico-lora`.
basal-3.0 models need engine 3.0 (`--llama-graph on`); the laptop's engine 2.8.1 serves the 2.0 models only.

## Which comparisons are fair

| basal model | params | backbone | runs on | compare with (part 3) |
|---|---|---|---|---|
| basal-omni-pico | 0.8B | Qwen3.5-0.8B | laptop, Snellius | Qwen2.5-0.5B 0-shot (same family, similar size) |
| basal-2.0-mini | 1.5B | Bielik-1.5B | laptop (eager), Snellius | Qwen2.5-1.5B 0-shot (same size) |
| basal-3.0-mini | 4.5B | Bielik-4.5B | Snellius | none of our size: does scale reach fine-tuning? |
| basal-3.0-max | 11B | Bielik-11B | Snellius | as above |
| basal-omni-pico + LoRA | 0.8B | Qwen3.5-0.8B | Snellius | Qwen2.5-0.5B + LoRA (83.5% cv): same folds, ~50k pairs, 1 epoch |
| basal-2.0-mini + LoRA | 1.5B | Bielik-1.5B | Snellius | Qwen2.5-1.5B + LoRA (87.7%), as above |

Zero-shot rows answer "does decision-model training beat a general instruct model read out by our own scorer";
the LoRA row answers "given the same MNLI data, is a decision model a better starting point". Differences that remain:
the backbone family (Bielik vs Qwen), basal's unpublished training data (MNLI, SNLI or HANS may be in it), and for the
LoRA row the adapter placement (basal-finetune: every linear layer; part 3: attention only) and the training sample
(55,556 pairs from part 3's pool with its seed, ~50k of them trained on; part 3 drew exactly 50,000).
