"""
Language models as NLI classifiers: loading, scoring and generation.

Scoring (what we use by default) is a constrained form of greedy decoding: one forward pass per prompt, then we read
the log-probability of each label's answer token at the position where the answer starts. The prediction is the
label with the highest probability, so there are no invalid answers, and we keep the full label distribution
(for calibration, selective prediction and paired comparisons). We also store `label_mass`: the probability the model
puts on *any* of the three answers. It shows how well the model understood the output format; the tutorial's
generate-and-parse needs retries exactly when this is low.

Generation (the tutorial's approach) is also available, greedy or sampled, to measure what free decoding and the
sampling parameters change.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

MODELS = {
    # the tutorial's model; the main model of part 3
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    # a different family of a similar size (360M parameters, trained by Hugging Face on open data)
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    # the same family, 3x larger: what scale alone buys
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    # only used as a paraphraser (part3.paraphrase)
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype_kwargs(dtype):
    """from_pretrained's dtype argument: `dtype` since transformers 4.56, `torch_dtype` before"""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_model(name, device=None, dtype=None, adapter=None):
    """tokenizer and model (eval mode). bf16 on GPUs. adapter: folder of a LoRA adapter saved by part3.finetune"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or default_device()
    model_id = MODELS.get(name, name)
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **dtype_kwargs(dtype))
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device).eval()
    return tokenizer, model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def chat_ids(tokenizer, messages):
    """token ids of a chat, ending where the assistant's answer begins"""
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def answer_token_ids(tokenizer, answer):
    """
    The token ids that start the answer. The answer follows the assistant header directly, so the plain spelling
    is what the model should produce; we also accept the spelling with a leading space, and lower/capitalised
    versions for word answers ("Yes" / "yes"). Only the first token of each spelling counts.
    """
    spellings = {answer, " " + answer, answer.lower(), " " + answer.lower(), answer.capitalize(), " " + answer.capitalize()}
    ids = set()
    for s in spellings:
        tokens = tokenizer.encode(s, add_special_tokens=False)
        if tokens:
            ids.add(tokens[0])
    if len(answer) == 1:
        # option letters: some vocabularies have "(A" as one token (Qwen writes "(A) entailment"); count it only if
        # the token itself contains the letter (otherwise "(" is shared by all options, see prefix_ids)
        for s in ("(" + answer, " (" + answer):
            first = tokenizer.encode(s, add_special_tokens=False)[0]
            if answer in tokenizer.decode([first]):
                ids.add(first)
    return sorted(ids)


def check_answers(tokenizer, answers):
    """the three answers must start with different tokens, otherwise scoring cannot tell them apart"""
    token_sets = [set(answer_token_ids(tokenizer, a)) for a in answers]
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = token_sets[i] & token_sets[j]
            if overlap:
                raise ValueError(f"answers {answers[i]!r} and {answers[j]!r} share first tokens "
                                 f"{tokenizer.convert_ids_to_tokens(sorted(overlap))}")
    return [sorted(s) for s in token_sets]


def _batches(lengths, token_budget, max_batch):
    """indices sorted by length, cut into batches of at most token_budget (padded) tokens"""
    order = np.argsort(lengths)[::-1]
    batch = []
    for i in order:
        longest = lengths[batch[0]] if batch else lengths[i]
        if batch and (len(batch) + 1) * longest > token_budget or len(batch) >= max_batch:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def _left_pad(sequences, pad_id, device):
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, s in enumerate(sequences):
        ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, width - len(s):] = 1
    return ids.to(device), mask.to(device)


class Meter:
    """wall time, tokens and peak GPU memory of a block"""

    def __init__(self, device):
        self.device = device

    def __enter__(self):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
            self.peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
        else:
            self.peak_memory_gb = None
        self.seconds = time.time() - self.start


def _next_token_logprobs(model, sequences, pad_id, device):
    ids, mask = _left_pad(sequences, pad_id, device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=1).logits[:, -1]
    return torch.log_softmax(logits.float(), dim=-1)


PREFIX_MIN_PROB = 1e-3


def prefix_ids(tokenizer, framing):
    """
    Tokens a model may write *before* the answer: for multiple choice, Qwen writes "(A) entailment", so the first
    token is "(" and the letter comes second. We then also score the letter after "(" (see score).
    """
    if framing != "mc":
        return None
    return sorted({tokenizer.encode(s, add_special_tokens=False)[0] for s in ("(", " (")})


@torch.inference_mode()
def score(model, tokenizer, prompts, answer_ids, device, prefixes=None, token_budget=32_768, max_batch=256):
    """
    prompts: list of token id lists (each ends where the answer starts)
    answer_ids: per label, the list of token ids that start its answer (answer_token_ids)
    prefixes: token ids that may come before the answer (prefix_ids). The answer can then start directly or after
        the most likely prefix: p(label) = p(answer) + p(prefix) * p(answer | prefix), one extra forward pass.
    returns a dict: logprobs (n x 3, normalised over the labels), label_mass (n,: probability of writing one of the
    three answers, directly or after the prefix), direct_mass (n,: directly), top token id (n,), stats

    Left padding with position ids from the attention mask, so every prompt is scored exactly as if alone, and only
    the last position goes through the output layer (logits_to_keep=1): a 150k-word vocabulary for every position
    would not fit in memory for long few-shot prompts.
    """
    lengths = np.array([len(p) for p in prompts])
    out = np.zeros((len(prompts), 3), dtype=np.float32)
    mass = np.zeros(len(prompts), dtype=np.float32)
    direct = np.zeros(len(prompts), dtype=np.float32)
    top = np.zeros(len(prompts), dtype=np.int64)
    pad_id = tokenizer.pad_token_id
    second_passes = 0
    with Meter(device) as meter:
        for batch in _batches(lengths + (1 if prefixes else 0), token_budget, max_batch):
            logprobs = _next_token_logprobs(model, [prompts[i] for i in batch], pad_id, device)
            per_label = torch.stack([torch.logsumexp(logprobs[:, ids_], dim=-1) for ids_ in answer_ids], dim=-1)
            direct[batch] = per_label.exp().sum(-1).cpu().numpy()
            if prefixes:
                best_prefix = torch.tensor(prefixes, device=logprobs.device)[logprobs[:, prefixes].argmax(-1)]
                prefix_lp = logprobs.gather(1, best_prefix[:, None])[:, 0]
                # second pass only where the prefix is not negligible (fine-tuned / few-shot models answer directly)
                rows = torch.nonzero(prefix_lp > math.log(PREFIX_MIN_PROB)).flatten().tolist()
                if rows:
                    extended = [prompts[batch[r]] + [int(best_prefix[r])] for r in rows]
                    after = _next_token_logprobs(model, extended, pad_id, device)
                    after_label = torch.stack([torch.logsumexp(after[:, ids_], dim=-1) for ids_ in answer_ids], dim=-1)
                    per_label[rows] = torch.logaddexp(per_label[rows], prefix_lp[rows, None] + after_label)
                second_passes += len(rows)
            out[batch] = torch.log_softmax(per_label, dim=-1).cpu().numpy()
            mass[batch] = per_label.exp().sum(-1).cpu().numpy()
            top[batch] = logprobs.argmax(-1).cpu().numpy()
    stats = dict(seconds=meter.seconds, peak_memory_gb=meter.peak_memory_gb, prompts=len(prompts),
                 prompt_tokens=int(lengths.sum()), mean_prompt_tokens=float(lengths.mean()) if len(lengths) else 0.0,
                 second_passes=second_passes)
    return dict(logprobs=out, label_mass=mass, direct_mass=direct, top=top, stats=stats)


@torch.inference_mode()
def generate(model, tokenizer, prompts, device, max_new_tokens=8, do_sample=False, temperature=1.0, top_p=1.0,
             seed=0, token_budget=32_768, max_batch=128):
    """free generation (greedy or sampled), returns (generated strings, stats)"""
    from transformers import set_seed
    set_seed(seed)
    lengths = np.array([len(p) for p in prompts])
    texts = [None] * len(prompts)
    kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    if do_sample:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
    else:
        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    new_tokens = 0
    with Meter(device) as meter:
        for batch in _batches(lengths + max_new_tokens, token_budget, max_batch):
            ids, mask = _left_pad([prompts[i] for i in batch], tokenizer.pad_token_id, device)
            output = model.generate(input_ids=ids, attention_mask=mask, **kwargs)[:, ids.shape[1]:]
            new_tokens += int((output != tokenizer.pad_token_id).sum())
            for i, text in zip(batch, tokenizer.batch_decode(output, skip_special_tokens=True)):
                texts[i] = text
    stats = dict(seconds=meter.seconds, peak_memory_gb=meter.peak_memory_gb, prompts=len(prompts),
                 prompt_tokens=int(lengths.sum()), generated_tokens=new_tokens)
    return texts, stats


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def environment():
    import platform
    import transformers
    env = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    try:
        import peft
        env["peft"] = peft.__version__
    except ImportError:
        pass
    return env
