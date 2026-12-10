"""
NLI as prompting: how a premise-hypothesis pair becomes chat messages, and which answer tokens stand for which label.

A prompt configuration has five parts, each one a question of the project:

- framing: what the model answers with
    "mc"     multiple choice: options (A) (B) (C), the model answers with a letter (the tutorial's format)
    "words"  the label name itself: entailment / neutral / contradiction
    "yesno"  NLI as a question about the hypothesis: Yes / Maybe / No (the format of T0 / FLAN prompts for MNLI)
- instruction: the wording of the task (INSTRUCTIONS below)
- order: in which order the three options are listed (and so which letter means which label in "mc")
- demonstrations: k examples per class from the training data, their selection seed, their order, and whether they
  are written into the system prompt (as in the tutorial) or given as earlier chat turns
- decoding: scored (we read the next-token distribution and compare the answer tokens: constrained, one forward pass)
  or generated (the model writes freely, we parse its answer; greedy or sampled). See part3.llm.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

LABELS = ["entailment", "neutral", "contradiction"]

# the answer of every framing, per label (index = label id)
ANSWERS = {
    "mc": None,  # letters, depending on the option order
    "words": ["entailment", "neutral", "contradiction"],
    "yesno": ["Yes", "Maybe", "No"],
}
LETTERS = ["A", "B", "C"]

# Each instruction is written once per framing; {options} is replaced by the options in the chosen order.
INSTRUCTIONS = {
    # the shortest reasonable task description
    "minimal": {
        "mc": "Decide how the hypothesis relates to the premise. Options: {options}. Answer with the letter only.",
        "words": "Decide how the hypothesis relates to the premise. Options: {options}. Answer with one word only.",
        "yesno": "Does the premise imply the hypothesis? Answer {options} only.",
    },
    # with a definition of every label
    "definitions": {
        "mc": ("You are an expert in natural language inference. Given a premise and a hypothesis, decide whether "
               "the hypothesis is entailed by the premise (it must be true if the premise is true), contradicts it "
               "(it cannot be true if the premise is true), or is neutral (it might or might not be true). "
               "Options: {options}. Answer with the letter only."),
        "words": ("You are an expert in natural language inference. Given a premise and a hypothesis, decide whether "
                  "the hypothesis is entailed by the premise (it must be true if the premise is true), contradicts it "
                  "(it cannot be true if the premise is true), or is neutral (it might or might not be true). "
                  "Options: {options}. Answer with one word only."),
        "yesno": ("You are an expert in natural language inference. Read the premise and decide whether the hypothesis "
                  "follows from it: Yes if it must be true given the premise, No if it cannot be true given the "
                  "premise, Maybe if it might or might not be true. Answer {options} only."),
    },
    # the wording of the MNLI crowdworker guidelines (Williams et al., 2018): definitely / might be / definitely not
    "guidelines": {
        "mc": ("Read the premise, a short text about a situation or event. Is the hypothesis {options}? "
               "Assume the premise is true. Answer with the letter only."),
        "words": ("Read the premise, a short text about a situation or event. Assume the premise is true. "
                  "If the hypothesis is definitely true, answer entailment; if it might be true, answer neutral; "
                  "if it is definitely false, answer contradiction. Options: {options}. Answer with one word only."),
        "yesno": ("Read the premise, a short text about a situation or event, and assume it is true. Is the hypothesis "
                  "definitely true (Yes), definitely false (No), or might it be true (Maybe)? Answer {options} only."),
    },
    # the style of the tutorial's prompt
    "tutorial": {
        "mc": ("You are a bot that predicts the relation between a premise and a hypothesis. The options are: "
               "{options}. Just respond with the letter of the relation (A/B/C)."),
        "words": ("You are a bot that predicts the relation between a premise and a hypothesis. The options are: "
                  "{options}. Just respond with the name of the relation."),
        "yesno": ("You are a bot that predicts whether a hypothesis follows from a premise. The options are: "
                  "{options}. Just respond with one of them."),
    },
}

# how each label is described in a multiple-choice option list (per instruction, for "guidelines" the MNLI wording)
OPTION_TEXT = {
    "guidelines": ["definitely true", "might be true", "definitely false"],
    "default": LABELS,
}


@dataclass(frozen=True)
class PromptConfig:
    framing: str = "mc"
    instruction: str = "definitions"
    order: tuple = (0, 1, 2)  # labels in the order they are listed
    k: int = 0  # demonstrations per class
    demo_seed: int = 0
    demo_order: str = "shuffled"  # "shuffled" or "grouped" (all entailment, then neutral, then contradiction)
    demo_format: str = "chat"  # "chat" (earlier user/assistant turns) or "system" (text in the system prompt, tutorial)

    @property
    def name(self):
        parts = [self.framing, self.instruction]
        if tuple(self.order) != (0, 1, 2):
            parts.append("order-" + "".join("ENC"[i] for i in self.order))
        if self.k:
            parts.append(f"{self.k}shot-seed{self.demo_seed}-{self.demo_order}-{self.demo_format}")
        else:
            parts.append("0shot")
        return "_".join(parts)

    def to_dict(self):
        d = asdict(self)
        d["order"] = list(self.order)
        return d

    def with_(self, **changes):
        return replace(self, **changes)

    def answers(self):
        """answer string per label id"""
        if self.framing == "mc":
            answers = [None] * 3
            for position, label in enumerate(self.order):
                answers[label] = LETTERS[position]
            return answers
        return ANSWERS[self.framing]

    def system_prompt(self):
        answers = self.answers()
        if self.framing == "mc":
            texts = OPTION_TEXT.get(self.instruction, OPTION_TEXT["default"])
            options = " ".join(f"({answers[label]}) {texts[label]}" for label in self.order)
        elif self.framing == "words":
            options = ", ".join(answers[label] for label in self.order)
        else:
            names = [answers[label] for label in self.order]
            options = f"{names[0]}, {names[1]} or {names[2]}"
        return INSTRUCTIONS[self.instruction][self.framing].format(options=options)


def user_turn(premise, hypothesis):
    return f"Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:"


def select_demonstrations(pool, config):
    """k pairs per class from the demonstration pool (part3/data/train.parquet, demo_ok), in the configured order"""
    if config.k == 0:
        return []
    rng = np.random.default_rng(config.demo_seed)
    candidates = pool[pool["demo_ok"]] if "demo_ok" in pool else pool
    chosen = []
    for label in range(3):
        rows = candidates.index[candidates["label"] == label].to_numpy()
        chosen.append(candidates.loc[rng.choice(rows, size=config.k, replace=False)])
    if config.demo_order == "grouped":
        demos = pd.concat(chosen)
    elif config.demo_order == "shuffled":
        demos = pd.concat(chosen)
        demos = demos.iloc[rng.permutation(len(demos))]
    else:
        raise ValueError(config.demo_order)
    return list(zip(demos["premise"], demos["hypothesis"], demos["label"]))


def messages(config, premise, hypothesis, demonstrations=()):
    """the chat messages for one pair (apply the tokenizer's chat template with add_generation_prompt=True)"""
    answers = config.answers()
    system = config.system_prompt()
    turns = []
    if demonstrations and config.demo_format == "system":
        examples = "\n\n".join(f"{user_turn(p, h)} {answers[l]}" for p, h, l in demonstrations)
        system = f"{system}\n\nHere are some examples:\n\n{examples}"
    elif demonstrations:
        for p, h, l in demonstrations:
            turns += [{"role": "user", "content": user_turn(p, h)}, {"role": "assistant", "content": answers[l]}]
    return [{"role": "system", "content": system}, *turns, {"role": "user", "content": user_turn(premise, hypothesis)}]


# content-free inputs for contextual calibration (Zhao et al., 2021): the label bias of a prompt without any content
CONTENT_FREE = [("N/A", "N/A"), ("", ""), ("[MASK]", "[MASK]")]


# ---------------------------------------------------------------------------------------------------------------------
# Free generation: parse the label out of whatever the model wrote
# ---------------------------------------------------------------------------------------------------------------------

def parse_answer(text, config):
    """
    The label id the generated text commits to, or -1. Unlike the tutorial's parse_generated_string (which returns
    A as soon as the text contains a capital A anywhere), we look for the answer as a separate word, and with
    chain-of-thought for the last 'Answer: X'.
    """
    import re
    answers = config.answers()
    text = text.strip()
    tail = re.split(r"[Aa]nswer\s*(?:is)?\s*:?", text)[-1] if re.search(r"[Aa]nswer", text) else text
    for candidate in (tail, text):
        found = []
        for label, answer in enumerate(answers):
            pattern = (rf"(?<![A-Za-z])\(?{answer}\)?(?![A-Za-z])" if config.framing == "mc"
                       else rf"\b{re.escape(answer)}\b")
            m = re.search(pattern, candidate, flags=0 if config.framing == "mc" else re.IGNORECASE)
            if m:
                found.append((m.start(), label))
        if found:
            return min(found)[1]
    # no option letter / answer word: accept the label name itself ("neutral", "entailed", "contradicts")
    for candidate in (tail, text):
        found = [(m.start(), label) for label, stem in enumerate(["entail", "neutral", "contradict"])
                 for m in [re.search(stem, candidate, flags=re.IGNORECASE)] if m]
        if found:
            return min(found)[1]
    return -1
