"""
LoRA fine-tuning of an instruction-tuned LM for MNLI (Snellius: part3/snellius/lora_sweep.job, lora_final.job).

    python -m part3.finetune --list                    # the runs of the sweep
    python -m part3.finetune --sweep 0                 # one sweep run (index), trained on fold 0, scored on "tune"
    python -m part3.finetune --final --fold 3          # the selected configuration on fold 3, scored on all eval sets

The model learns to answer the 0-shot multiple-choice prompt (prompts.PromptConfig defaults: definitions + letters).
LoRA (Hu et al., 2022) freezes the pretrained weights W and learns a low-rank update W + (alpha/r) * B A, with
B (d x r) and A (r x k) for the chosen projection matrices. With r = 8 on the attention projections of Qwen2.5-0.5B,
that is ~1.1M trainable parameters instead of 494M: the optimizer state (2 numbers per trainable parameter for Adam)
and the gradients shrink accordingly, while the frozen weights stay in bf16.

Differences to the tutorial's utils/fine_tuning.py (SFTTrainer on the whole chat text):
- the loss is on the answer token only (loss="answer"): the model should learn the decision, not to reproduce
  premises; the tutorial's whole-sequence loss is one sweep run (loss="sequence") so we can compare both
- a plain PyTorch loop: we measure time, throughput and peak GPU memory of every run ourselves
- the LoRA weights are kept in float32 and the forward pass runs under bf16 autocast (stable small updates)
- evaluation uses the same scorer as prompting (part3.llm.score), so the fine-tuned and prompted models are
  compared with exactly the same decision rule

Training data: pairs of the fold's training part, never a premise of the "tune" set; the sweep samples from fold 0.
Results: part3/results/lora/<run>/ (log, meta.json, training curve, predictions per eval set; the adapter itself
is git-ignored).
"""
import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import torch

from . import llm, prepare
from .prompts import PromptConfig, messages
from .run_prompting import Runner, accuracy

OUT = prepare.RESULTS_DIR / "lora"
SWEEP_EVAL = ["tune"]
CURVE_PAIRS = 500  # tuning pairs scored during training (learning curve)


@dataclass(frozen=True)
class LoraRun:
    model: str = "qwen2.5-0.5b"
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: str = "attention"  # "attention" (q, k, v, o), "qv" (the LoRA paper), "all" (attention + MLP)
    learning_rate: float = 2e-4
    num_train: int = 20_000
    epochs: int = 1
    batch_size: int = 16
    loss: str = "answer"  # "answer" or "sequence" (the tutorial: every token of the chat)
    full_finetune: bool = False
    seed: int = 0
    warmup_share: float = 0.05
    max_len: int = 384  # longer prompts (0.1% of MNLI premises) lose their start

    @property
    def name(self):
        """e.g. qwen2.5-0.5b_r8-attention_lr0.0002_n20000_answer"""
        adapter = "full-ft" if self.full_finetune else f"r{self.r}-{self.targets}"
        name = f"{self.model}_{adapter}_lr{self.learning_rate:g}_n{self.num_train}_{self.loss}"
        default = LoraRun()
        for field in ["alpha", "dropout", "epochs", "batch_size", "seed"]:
            value = getattr(self, field)
            if field == "alpha" and value == 2 * self.r:
                continue
            if value != getattr(default, field):
                name += f"_{field.replace('_', '')}{value:g}"
        return name


TARGETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "qv": ["q_proj", "v_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}

BASE = LoraRun()
# the sweep: the default, then one change at a time (fold 0, scored on the tuning set)
SWEEP = [
    BASE,
    *[replace(BASE, r=r, alpha=2 * r) for r in (1, 4, 32)],
    *[replace(BASE, targets=t) for t in ("qv", "all")],
    *[replace(BASE, learning_rate=lr) for lr in (5e-5, 1e-3)],
    replace(BASE, loss="sequence"),
    *[replace(BASE, num_train=n) for n in (1_000, 5_000, 50_000, 100_000)],  # learning curve
    replace(BASE, full_finetune=True, learning_rate=2e-5),  # all 494M parameters: what LoRA saves
    replace(BASE, model="smollm2-360m"),
    replace(BASE, model="qwen2.5-1.5b"),
]
# runs among which the final configuration is chosen (same model and data size, only the LoRA/optimisation settings)
SELECTABLE = [run for run in SWEEP if run.model == BASE.model and run.num_train == BASE.num_train and not run.full_finetune]
FINAL_NUM_TRAIN = 50_000
PROMPT = PromptConfig()  # mc framing, "definitions" instruction, options in E/N/C order, 0-shot


def training_pairs(fold, num_train, seed):
    """num_train pairs from the training part of the fold, never a premise of the tuning set"""
    pool = pd.read_parquet(prepare.DATA_DIR / "train.parquet")
    pool = pool[(pool["fold"] != fold) & ~pool["tune_premise"]]
    return pool.sample(n=min(num_train, len(pool)), random_state=seed).reset_index(drop=True)


def encode(tokenizer, frame, loss, max_len):
    """input ids and labels (-100 = no loss) for each pair: the prompt, then the answer letter and end of turn"""
    answers = PROMPT.answers()
    end = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() else tokenizer.eos_token_id
    examples = []
    for premise, hypothesis, label in zip(frame["premise"], frame["hypothesis"], frame["label"]):
        prompt = llm.chat_ids(tokenizer, messages(PROMPT, premise, hypothesis))[-(max_len - 2):]
        answer = tokenizer.encode(answers[label], add_special_tokens=False)[:1] + [end]
        ids = prompt + answer
        if loss == "answer":
            labels = [-100] * len(prompt) + answer
        else:
            labels = list(ids)
        examples.append((ids, labels))
    return examples


def collate(examples, pad_id, device):
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), mask.to(device), labels.to(device)


def build_model(run, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = llm.MODELS[run.model]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # LoRA: frozen bf16 base. Full fine-tuning: float32 master weights (Adam updates in bf16 lose small steps)
    dtype = torch.float32 if run.full_finetune or device != "cuda" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **llm.dtype_kwargs(dtype))
    if not run.full_finetune:
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(r=run.r, lora_alpha=run.alpha, lora_dropout=run.dropout, target_modules=TARGETS[run.targets],
                            bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return tokenizer, model.to(device)


def evaluate_curve(model, tokenizer, frame, device):
    prompts = [llm.chat_ids(tokenizer, messages(PROMPT, p, h)) for p, h in zip(frame["premise"], frame["hypothesis"])]
    answer_ids = llm.check_answers(tokenizer, PROMPT.answers())
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        scored = llm.score(model, tokenizer, prompts, answer_ids, device, prefixes=llm.prefix_ids(tokenizer, "mc"))
    model.train()
    return (float((scored["logprobs"].argmax(1) == frame["label"].to_numpy()).mean()),
            float(scored["direct_mass"].mean()))


def train(run, fold, device, out_dir, dry_run=False):
    torch.manual_seed(run.seed)
    rng = np.random.default_rng(run.seed)
    tokenizer, model = build_model(run, device)
    total_params, trainable_params = llm.count_parameters(model)
    data = training_pairs(fold, run.num_train, run.seed)
    examples = encode(tokenizer, data, run.loss, run.max_len)
    curve_frame = prepare.load_eval("tune").iloc[:CURVE_PAIRS]

    steps_per_epoch = math.ceil(len(examples) / run.batch_size)
    total_steps = steps_per_epoch * run.epochs
    warmup = max(1, int(run.warmup_share * total_steps))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=run.learning_rate,
                                  weight_decay=0.0 if not run.full_finetune else 0.01)
    # linear warm-up, then linear decay to 0
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    curve_at = {int(total_steps * q) for q in (0.25, 0.5, 0.75)}
    log, curve = [], []
    acc0, mass0 = evaluate_curve(model, tokenizer, curve_frame, device)
    curve.append(dict(step=0, pairs_seen=0, tune_accuracy=acc0, direct_mass=mass0))
    print(f"{run.name} fold {fold}: {len(examples):,} pairs, {trainable_params:,} of {total_params:,} parameters "
          f"trainable, {total_steps} steps; before training: tune[:{CURVE_PAIRS}] accuracy {acc0:.4f}", flush=True)
    if dry_run:  # forward pass and loss of one batch, no backward pass or update (for checking the code locally)
        ids, mask, labels = collate(examples[:2], tokenizer.pad_token_id, device)
        with torch.no_grad():
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        print(f"dry run: loss of one batch {loss.item():.4f}")
        return None

    model.train()
    step, running = 0, []
    with llm.Meter(device) as meter:
        for epoch in range(run.epochs):
            order = rng.permutation(len(examples))
            for start in range(0, len(order), run.batch_size):
                ids, mask, labels = collate([examples[i] for i in order[start:start + run.batch_size]],
                                            tokenizer.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                running.append(loss.item())
                if step % 50 == 0 or step == total_steps:
                    log.append(dict(step=step, epoch=epoch, loss=float(np.mean(running)), lr=schedule.get_last_lr()[0]))
                    running = []
                if step % 200 == 0:
                    print(f"  step {step}/{total_steps} loss {log[-1]['loss']:.4f}", flush=True)
                if step in curve_at:
                    acc, mass = evaluate_curve(model, tokenizer, curve_frame, device)
                    curve.append(dict(step=step, pairs_seen=step * run.batch_size, tune_accuracy=acc, direct_mass=mass))
                    print(f"  step {step}: tune[:{CURVE_PAIRS}] accuracy {acc:.4f}", flush=True)
    acc, mass = evaluate_curve(model, tokenizer, curve_frame, device)
    curve.append(dict(step=step, pairs_seen=min(step * run.batch_size, len(examples) * run.epochs), tune_accuracy=acc,
                      direct_mass=mass))
    train_tokens = int(sum(len(ids) for ids, _ in examples)) * run.epochs
    meta = dict(run=asdict(run), name=run.name, fold=fold, num_train=len(examples), total_parameters=total_params,
                trainable_parameters=trainable_params, steps=total_steps, train_seconds=meter.seconds,
                train_peak_memory_gb=meter.peak_memory_gb, train_tokens=train_tokens,
                pairs_per_second=len(examples) * run.epochs / meter.seconds, prompt=PROMPT.to_dict(),
                environment=llm.environment())
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out_dir / "loss.csv", index=False)
    pd.DataFrame(curve).to_csv(out_dir / "curve.csv", index=False)
    llm.write_json(out_dir / "meta.json", meta)
    if not run.full_finetune:
        model.save_pretrained(out_dir / "adapter")
        tokenizer.save_pretrained(out_dir / "adapter")
    print(f"{run.name} fold {fold}: trained in {meter.seconds / 60:.1f} min, peak memory "
          f"{meter.peak_memory_gb or 0:.1f} GB, final tune[:{CURVE_PAIRS}] accuracy {acc:.4f}", flush=True)
    return tokenizer, model


class TrainedRunner(Runner):
    """the prompting runner around an already trained model (no reload)"""

    def __init__(self, model_name, tokenizer, model, device, out):
        self.model_name, self.tokenizer, self.model, self.device = model_name, tokenizer, model, device
        self.pool = pd.read_parquet(prepare.DATA_DIR / "train.parquet")
        self.out, self.run_prefix = out, ""

    def run_dir(self, config, decoding=None):
        return self.out


def evaluate(run, fold, tokenizer, model, device, out_dir, sets):
    model.eval()
    if device == "cuda":
        model.to(torch.bfloat16)  # inference in bf16, like the prompted models
    runner = TrainedRunner(run.model, tokenizer, model, device, out_dir)
    return {s: runner.run(PROMPT, s) for s in sets}


def load_trained(out_dir, run, device):
    tokenizer, model = llm.load_model(run.model, device, adapter=out_dir / "adapter")
    return tokenizer, model


def run_one(run, fold, sets, device, out_dir, dry_run=False):
    if dry_run:
        run = replace(run, num_train=8)
    done = (out_dir / "meta.json").exists()
    if done and all((out_dir / f"{s}.parquet").exists() for s in sets):
        print(f"{out_dir.name}: done")
        return
    if done and not run.full_finetune:
        tokenizer, model = load_trained(out_dir, run, device)
    else:
        trained = train(run, fold, device, out_dir, dry_run=dry_run)
        if trained is None:
            return
        tokenizer, model = trained
    scores = evaluate(run, fold, tokenizer, model, device, out_dir, sets)
    print(f"{out_dir.name}: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()), flush=True)


def select_final():
    """the selectable sweep run with the best tuning accuracy; written to results/lora/selected.json"""
    scores = {}
    for run in SELECTABLE:
        path = OUT / "sweep" / run.name / "tune.parquet"
        if path.exists():
            scores[run] = accuracy(pd.read_parquet(path), "tune")
        else:
            print(f"warning: sweep run {run.name} has no tuning result, it is not a candidate", flush=True)
    if not scores:
        raise FileNotFoundError("no sweep run has a tuning result: run the sweep first")
    chosen = max(scores, key=lambda r: scores[r])
    final = replace(chosen, num_train=FINAL_NUM_TRAIN)
    llm.write_json(OUT / "selected.json", {"selected": asdict(chosen), "final": asdict(final), "name": final.name,
                                           "tune accuracy": {r.name: s for r, s in scores.items()}})
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--sweep", type=int, nargs="*", help="indices of SWEEP (default: all)")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--fold", type=int, nargs="*", default=None)
    parser.add_argument("--sets", nargs="*", default=None, help="evaluation sets (final runs: default all)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true", help="build model + data, one forward pass, no training")
    args = parser.parse_args()
    device = args.device or llm.default_device()

    if args.list:
        for i, run in enumerate(SWEEP):
            print(f"{i:2d}  {run.name}")
        return
    if args.final:
        selected = OUT / "selected.json"
        final = (LoraRun(**json.loads(selected.read_text())["final"]) if selected.exists() else select_final())
        sets = args.sets or list(prepare.EVAL_SETS)
        for fold in (args.fold if args.fold is not None else range(prepare.NUM_FOLDS)):
            fold_sets = [s for s in sets if not s.startswith("cv") or s == f"cv{fold}"]
            run_one(final, fold, fold_sets, device, OUT / "final" / final.name / f"fold-{fold}", args.dry_run)
        return
    indices = args.sweep if args.sweep else range(len(SWEEP))
    for i in indices:
        run = SWEEP[i]
        run_one(run, 0, args.sets or SWEEP_EVAL + ["cv0"], device, OUT / "sweep" / run.name, args.dry_run)


if __name__ == "__main__":
    main()
