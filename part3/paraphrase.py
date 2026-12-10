"""
Paraphrases of devtest for the robustness-to-paraphrase test (Snellius: part3/snellius/paraphrase.job).

    python -m part3.paraphrase                                  # both methods, both sides
    python -m part3.paraphrase --methods backtranslation --sides hypothesis

For NLI a paraphrase must keep the *relation* between premise and hypothesis, which is stricter than "similar meaning":
dropping a negation or a quantifier ("some" -> "all") changes the gold label. So we paraphrase one side at a time
(the other stays as annotated) with two methods of different kinds, and check every paraphrase:

- backtranslation: English -> German -> English with MarianMT (Helsinki-NLP/opus-mt), the pivoting approach of
  the tutorial (Mallinson et al., 2017). Conservative: few changes, but rarely changes the meaning.
- llm: Qwen2.5-7B-Instruct asked to rewrite the sentence with different words and structure while keeping every
  piece of information. More diverse, more risk of drift.
- dipper (optional, --methods dipper): the tutorial's DIPPER (T5-XXL, 11B). Needs ~45 GB of downloads; only if the
  course's shared Hugging Face cache is reachable (HF_HOME).

Quality check: an independent NLI model (cross-encoder/nli-deberta-v3-base, not one of ours) scores whether the
original entails the paraphrase *and* the paraphrase entails the original (mutual entailment = same meaning); we also
measure how much the wording changed (part3.analysis). The notebook reports robustness on all paraphrases and on the
verified ones only.

Outputs: part3/results/paraphrases/<method>.parquet (texts + quality, committed) and the evaluation sets
part3/data/eval/devtest_para_<method>_<side>.parquet (devtest with one side replaced).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from . import llm, prepare

OUT = prepare.RESULTS_DIR / "paraphrases"
CHECKER = "cross-encoder/nli-deberta-v3-base"
LLM_PARAPHRASER = "qwen2.5-7b"
LLM_INSTRUCTION = (
    "Paraphrase the sentence below. Keep its meaning exactly: do not add, remove or change any information, and keep "
    "every negation, number and quantifier. Use different words and a different sentence structure where you can. "
    "Reply with the paraphrase only.\n\nSentence: {text}"
)


def texts_to_paraphrase(sides):
    devtest = prepare.load_eval("devtest")
    return {side: sorted(set(devtest[side])) for side in sides}


@torch.inference_mode()
def backtranslate(texts, device, batch_size=64, num_beams=4):
    from transformers import MarianMTModel, MarianTokenizer

    def translate(sentences, model_id):
        tokenizer = MarianTokenizer.from_pretrained(model_id)
        model = MarianMTModel.from_pretrained(model_id).to(device).eval()
        out = []
        order = np.argsort([len(s) for s in sentences])
        result = [None] * len(sentences)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = tokenizer([sentences[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                              max_length=512).to(device)
            generated = model.generate(**batch, num_beams=num_beams, max_new_tokens=512)
            for i, text in zip(idx, tokenizer.batch_decode(generated, skip_special_tokens=True)):
                result[i] = text
        return result

    german = translate(texts, "Helsinki-NLP/opus-mt-en-de")
    return translate(german, "Helsinki-NLP/opus-mt-de-en"), german


def llm_paraphrase(texts, device, tokenizer=None, model=None):
    if model is None:
        tokenizer, model = llm.load_model(LLM_PARAPHRASER, device)
    prompts = [llm.chat_ids(tokenizer, [{"role": "user", "content": LLM_INSTRUCTION.format(text=t)}]) for t in texts]
    longest = max(len(tokenizer.encode(t)) for t in texts)
    outputs, _ = llm.generate(model, tokenizer, prompts, device, max_new_tokens=min(2 * longest + 16, 384),
                              token_budget=65_536)
    return [o.strip().strip('"').strip() for o in outputs]


@torch.inference_mode()
def dipper(texts, device, batch_size=16, lex=40, order=20):
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
    model = T5ForConditionalGeneration.from_pretrained("kalpeshk2011/dipper-paraphraser-xxl", torch_dtype=torch.bfloat16)
    model.to(device).eval()
    result = []
    for start in range(0, len(texts), batch_size):
        inputs = [f"lexical = {100 - lex}, order = {100 - order} <sent> {t} </sent>" for t in texts[start:start + batch_size]]
        batch = tokenizer(inputs, return_tensors="pt", padding=True).to(device)
        generated = model.generate(**batch, do_sample=True, top_p=0.75, max_new_tokens=256)
        result += tokenizer.batch_decode(generated, skip_special_tokens=True)
    return result


@torch.inference_mode()
def mutual_entailment(originals, paraphrases, device, batch_size=128):
    """P(entailment) in both directions from an independent cross-encoder NLI model"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CHECKER)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKER).to(device).eval()
    entail = [i for i, name in model.config.id2label.items() if name.lower().startswith("entail")][0]

    def probability(a, b):
        out = []
        for start in range(0, len(a), batch_size):
            batch = tokenizer(a[start:start + batch_size], b[start:start + batch_size], return_tensors="pt",
                              padding=True, truncation=True, max_length=512).to(device)
            out.append(torch.softmax(model(**batch).logits.float(), -1)[:, entail].cpu().numpy())
        return np.concatenate(out)

    return probability(originals, paraphrases), probability(paraphrases, originals)


def build_eval_sets(method, table):
    """devtest with the premise or the hypothesis replaced by its paraphrase"""
    devtest = prepare.load_eval("devtest")
    names = []
    for side in table["side"].unique():
        part = table[table["side"] == side].set_index("text")
        frame = devtest.copy()
        frame[f"original_{side}"] = frame[side]
        frame[side] = part.loc[frame[side], "paraphrase"].to_numpy()
        frame["entail_forward"] = part.loc[frame[f"original_{side}"], "entail_forward"].to_numpy()
        frame["entail_backward"] = part.loc[frame[f"original_{side}"], "entail_backward"].to_numpy()
        name = f"devtest_para_{method}_{side}"
        frame.to_parquet(prepare.EVAL_DIR / f"{name}.parquet")
        names.append(name)
        print(f"{name}: {len(frame):,} pairs, {(frame[side] != frame[f'original_{side}']).mean():.1%} changed")
    return names


def run(methods, sides, device):
    OUT.mkdir(parents=True, exist_ok=True)
    texts = texts_to_paraphrase(sides)
    for method in methods:
        path = OUT / f"{method}.parquet"
        if path.exists():
            build_eval_sets(method, pd.read_parquet(path))
            continue
        rows = []
        with llm.Meter(device) as meter:
            for side, items in texts.items():
                pivot = None
                if method == "backtranslation":
                    paraphrases, pivot = backtranslate(items, device)
                elif method == "llm":
                    paraphrases = llm_paraphrase(items, device)
                elif method == "dipper":
                    paraphrases = dipper(items, device)
                else:
                    raise ValueError(method)
                # an empty output keeps the original sentence (counted as unchanged)
                paraphrases = [p if p else t for p, t in zip(paraphrases, items)]
                rows.append(pd.DataFrame({"side": side, "text": items, "paraphrase": paraphrases,
                                          **({"pivot": pivot} if pivot is not None else {})}))
        table = pd.concat(rows, ignore_index=True)
        forward, backward = mutual_entailment(list(table["text"]), list(table["paraphrase"]), device)
        table["entail_forward"], table["entail_backward"] = forward, backward
        table["seconds"] = meter.seconds
        table.to_parquet(path)
        print(f"{method}: {len(table):,} paraphrases in {meter.seconds / 60:.1f} min, mutual entailment > 0.5 for "
              f"{(np.minimum(forward, backward) > 0.5).mean():.1%}", flush=True)
        build_eval_sets(method, table)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="*", default=["backtranslation", "llm"])
    parser.add_argument("--sides", nargs="*", default=["hypothesis", "premise"])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run(args.methods, args.sides, args.device or llm.default_device())


if __name__ == "__main__":
    main()
