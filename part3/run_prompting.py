"""
0-shot and few-shot prompting experiments (Snellius: part3/snellius/prompting.job). From the repository root:

    python -m part3.run_prompting --model qwen2.5-0.5b            # all stages for one model
    python -m part3.run_prompting --model qwen2.5-0.5b --stage framing
    python -m part3.run_prompting --model qwen2.5-0.5b --extra-sets devtest_para_backtranslation_hypothesis

Stages (each choice is made on the tuning set only, never on a set we report):
  framing   3 framings x 4 instructions, 0-shot                         -> best 0-shot prompt
  order     the 6 orders of the options for the best 0-shot prompt      (main model only)
  fewshot   k = 1, 2, 4 demonstrations per class, 3 selection seeds, shuffled/grouped order, chat/system format
                                                                         -> best few-shot prompt
  decoding  free generation instead of scoring: greedy and sampled (temperature, top-p, 3 seeds), and
            chain-of-thought on 500 tuning pairs                        (main model; CoT also for qwen2.5-1.5b)
  final     the selected 0-shot and few-shot prompts on every evaluation set (part3.prepare.EVAL_SETS); for the main
            model also the 4 instructions of the best framing (instruction sensitivity under shift, prompt ensemble)

Results: part3/results/prompting/<model>/<run>/<set>.parquet (one row per pair) and <set>.json (time, memory, ...).
A finished (run, set) is skipped, so a job that hits its time limit can be resubmitted.
"""
import argparse
import itertools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import llm, prepare
from .prompts import CONTENT_FREE, INSTRUCTIONS, PromptConfig, messages, parse_answer, select_demonstrations

OUT = prepare.RESULTS_DIR / "prompting"
MAIN_MODEL = "qwen2.5-0.5b"
FRAMINGS = ["mc", "words", "yesno"]
COT_MODELS = {"qwen2.5-0.5b", "qwen2.5-1.5b"}
COT_PAIRS = 500

COT_SUFFIX = (" First explain your reasoning step by step in at most three sentences, then finish with a line "
              "'Answer: X' where X is your answer.")


@dataclass(frozen=True)
class Decoding:
    """how the answer is produced: scored (default) or generated"""
    mode: str = "score"  # "score" | "generate"
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int = 0
    cot: bool = False
    max_new_tokens: int = 8

    @property
    def name(self):
        if self.mode == "score":
            return ""
        if self.cot:
            return "__cot-greedy"
        if not self.do_sample:
            return "__gen-greedy"
        return f"__gen-T{self.temperature:g}-p{self.top_p:g}-seed{self.seed}"


class Runner:
    def __init__(self, model_name, device=None, adapter=None, out=None, run_prefix=""):
        self.model_name = model_name
        self.device = device or llm.default_device()
        self.tokenizer, self.model = llm.load_model(model_name, self.device, adapter=adapter)
        self.pool = pd.read_parquet(prepare.DATA_DIR / "train.parquet")
        self.out = out or OUT / model_name
        self.run_prefix = run_prefix

    def run_dir(self, config, decoding=Decoding()):
        return self.out / f"{self.run_prefix}{config.name}{decoding.name}"

    def run(self, config, set_name, decoding=Decoding(), limit=None):
        """one prompt configuration on one evaluation set; returns its accuracy (from disk if already done)"""
        path = self.run_dir(config, decoding) / f"{set_name}.parquet"
        if path.exists():
            return accuracy(pd.read_parquet(path), set_name)
        frame = prepare.load_eval(set_name)
        if limit:
            frame = frame.iloc[:limit]
        demos = select_demonstrations(self.pool, config)
        system_suffix = COT_SUFFIX if decoding.cot else ""
        prompts = [llm.chat_ids(self.tokenizer, self._messages(config, p, h, demos, system_suffix))
                   for p, h in zip(frame["premise"], frame["hypothesis"])]
        meta = dict(model=self.model_name, model_id=llm.MODELS.get(self.model_name, self.model_name),
                    set=set_name, prompt=config.to_dict(), prompt_name=config.name, decoding=decoding.__dict__,
                    example_prompt=self.tokenizer.decode(prompts[0]), environment=llm.environment())
        if decoding.mode == "score":
            answer_ids = llm.check_answers(self.tokenizer, config.answers())
            prefixes = llm.prefix_ids(self.tokenizer, config.framing)
            scored = llm.score(self.model, self.tokenizer, prompts, answer_ids, self.device, prefixes=prefixes)
            stats = scored["stats"]
            results = prepare.results_frame(frame, scored["logprobs"], label_mass=scored["label_mass"],
                                            direct_mass=scored["direct_mass"],
                                            top_token=self.tokenizer.convert_ids_to_tokens(scored["top"].tolist()))
            # contextual calibration (Zhao et al., 2021): the label distribution for content-free inputs
            cf_prompts = [llm.chat_ids(self.tokenizer, self._messages(config, p, h, demos)) for p, h in CONTENT_FREE]
            cf = llm.score(self.model, self.tokenizer, cf_prompts, answer_ids, self.device, prefixes=prefixes)
            meta["content_free_logprobs"] = cf["logprobs"].tolist()
            meta["answer_tokens"] = [self.tokenizer.convert_ids_to_tokens(ids) for ids in answer_ids]
        else:
            texts, stats = llm.generate(self.model, self.tokenizer, prompts, self.device,
                                        max_new_tokens=decoding.max_new_tokens, do_sample=decoding.do_sample,
                                        temperature=decoding.temperature, top_p=decoding.top_p, seed=decoding.seed)
            preds = np.array([parse_answer(t, config) for t in texts])
            onehot = np.full((len(preds), 3), np.log(1e-6), dtype=np.float32)
            onehot[preds >= 0, preds[preds >= 0]] = 0.0
            onehot[preds < 0] = np.log(1 / 3)
            results = prepare.results_frame(frame, onehot, pred=preds, generated=texts)
        meta.update(stats=stats, accuracy=accuracy(results, set_name))
        path.parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(path)
        llm.write_json(path.with_suffix(".json"), meta)
        print(f"{self.model_name} | {path.parent.name} | {set_name}: accuracy {meta['accuracy']:.4f} | "
              f"{stats['seconds']:.0f}s | {stats['prompts'] / max(stats['seconds'], 1e-9):.0f} prompts/s", flush=True)
        return meta["accuracy"]

    @staticmethod
    def _messages(config, premise, hypothesis, demos, system_suffix=""):
        msgs = messages(config, premise, hypothesis, demos)
        if system_suffix:
            msgs[0] = dict(msgs[0], content=msgs[0]["content"] + system_suffix)
        return msgs


def accuracy(results, set_name):
    """accuracy; HANS is 2-way (entailment vs not); generated answers that cannot be parsed count as wrong"""
    if "pred" in results:
        pred = results["pred"].to_numpy()
    else:
        pred = results[[f"lp_{l}" for l in prepare.LABELS]].to_numpy().argmax(1)
    gold = results["label"].to_numpy()
    if set_name.startswith("hans"):
        return float(((pred == 0) == (gold == 0)).mean())
    return float((pred == gold).mean())


def best(scores):
    """the config with the highest tuning accuracy (ties: the first, i.e. the simpler one)"""
    return max(scores, key=lambda c: scores[c])


def selection_path(model_name):
    return OUT / model_name / "selected.json"


def load_selection(model_name):
    data = json.loads(selection_path(model_name).read_text())
    return {k: PromptConfig(**{**v, "order": tuple(v["order"])}) for k, v in data["configs"].items()}


def stage_framing(r):
    scores = {}
    for framing, instruction in itertools.product(FRAMINGS, INSTRUCTIONS):
        config = PromptConfig(framing=framing, instruction=instruction)
        scores[config] = r.run(config, "tune")
    return best(scores), scores


def stage_order(r, zero_shot):
    return {c: r.run(c, "tune") for c in (zero_shot.with_(order=o) for o in itertools.permutations(range(3)))}


def stage_fewshot(r, zero_shot, main):
    scores = {}
    orders = ["shuffled", "grouped"] if main else ["shuffled"]
    for k, seed, demo_order in itertools.product([1, 2, 4], range(3), orders):
        config = zero_shot.with_(k=k, demo_seed=seed, demo_order=demo_order, demo_format="chat")
        scores[config] = r.run(config, "tune")
    if main:
        for k, seed in itertools.product([1, 2, 4], range(3)):
            config = zero_shot.with_(k=k, demo_seed=seed, demo_order="shuffled", demo_format="system")
            scores[config] = r.run(config, "tune")
    return best(scores), scores


def stage_decoding(r, zero_shot, few_shot, main):
    if main:
        r.run(zero_shot, "tune", Decoding(mode="generate"))
        for temperature, seed in itertools.product([0.3, 0.7, 1.0, 1.5], range(3)):
            r.run(zero_shot, "tune", Decoding(mode="generate", do_sample=True, temperature=temperature, seed=seed))
        for top_p, seed in itertools.product([0.9, 0.5], range(3)):
            r.run(zero_shot, "tune", Decoding(mode="generate", do_sample=True, temperature=1.0, top_p=top_p, seed=seed))
        r.run(few_shot, "tune", Decoding(mode="generate"))
        for seed in range(3):
            r.run(few_shot, "tune", Decoding(mode="generate", do_sample=True, temperature=1.0, seed=seed))
    if r.model_name in COT_MODELS:
        cot = zero_shot if zero_shot.framing == "mc" else zero_shot.with_(framing="mc")
        r.run(cot, "tune", Decoding(mode="generate", cot=True, max_new_tokens=200), limit=COT_PAIRS)
        r.run(cot, "tune", limit=None)  # the same prompt scored, to compare on the same pairs


def stage_final(r, selection, main, sets):
    configs = [selection["zero_shot"], selection["few_shot"]]
    if main:
        configs += [selection["zero_shot"].with_(instruction=i) for i in INSTRUCTIONS]
    for config, set_name in itertools.product(dict.fromkeys(configs), sets):
        r.run(config, set_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MAIN_MODEL, choices=[m for m in llm.MODELS if m != "qwen2.5-7b"])
    parser.add_argument("--stage", nargs="*", default=["framing", "order", "fewshot", "decoding", "final"])
    parser.add_argument("--extra-sets", nargs="*", default=[],
                        help="only run the selected prompts on these sets (e.g. the paraphrase sets)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    r = Runner(args.model, args.device)
    main_model = args.model == MAIN_MODEL
    if args.extra_sets:
        selection = load_selection(args.model)
        stage_final(r, selection, main_model, args.extra_sets)
        return

    if "framing" in args.stage or not selection_path(args.model).exists():
        zero_shot, framing_scores = stage_framing(r)
    else:
        zero_shot = load_selection(args.model)["zero_shot"]
    if "order" in args.stage and main_model:
        stage_order(r, zero_shot)
    if "fewshot" in args.stage or not selection_path(args.model).exists():
        few_shot, few_scores = stage_fewshot(r, zero_shot, main_model)
        llm.write_json(selection_path(args.model), {
            "model": args.model, "selected on": "tune",
            "configs": {"zero_shot": zero_shot.to_dict(), "few_shot": few_shot.to_dict()},
            "names": {"zero_shot": zero_shot.name, "few_shot": few_shot.name},
            "tune accuracy": {"zero_shot": r.run(zero_shot, "tune"), "few_shot": r.run(few_shot, "tune")},
        })
    selection = load_selection(args.model)
    print(f"selected: 0-shot {selection['zero_shot'].name}, few-shot {selection['few_shot'].name}", flush=True)
    if "decoding" in args.stage:
        stage_decoding(r, selection["zero_shot"], selection["few_shot"], main_model)
    if "final" in args.stage:
        stage_final(r, selection, main_model, list(prepare.EVAL_SETS))


if __name__ == "__main__":
    main()
