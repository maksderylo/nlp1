"""
Score our evaluation sets with a basal decision model (Kinas, 2026; github.com/rkinas/basal) served by basal-serve.

basal reads a state and a typed question and returns a calibrated probability for every allowed answer in one forward
pass. We send each pair as the state {"premise", "hypothesis"} and ask one `choice` question per prompt variant (all
variants in one request: they share the state's forward pass). Option keys are hidden, as the shipped calibration was
fitted ("option_keys": "hide"), so the model sees only the option descriptions.

    # a server first (local GPU or a Snellius node), e.g.
    basal-serve --model Remek/basal-2.0-mini --mode fast-nocompile --deterministic --port 8000
    python -m part4.run_basal --name basal-2.0-mini --sets tune devtest          # choose a variant on tune
    python -m part4.run_basal --name basal-2.0-mini --sets all                   # everything
    python -m part4.run_basal --name basal-2.0-mini --sets devtest --orders      # + the 6 option orders (after tune)

Output, per variant, in part 3's results format (one row per pair: id, label, lp_entailment, lp_neutral,
lp_contradiction), so part3.analysis and our comparisons read basal like any other system:
    part4/results/<name>/<variant>/<set>.parquet      and   part4/results/<name>/raw/<set>.jsonl (resumable)
    with --orders: part4/results/<name>/orders/<question>/<set>.parquet
"""
import argparse
import asyncio
import itertools
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from . import data

RESULTS_DIR = data.PART4_DIR / "results"
LABELS = data.LABELS
LP = [f"lp_{label}" for label in LABELS]

# The three instruction wordings of part 3 (part3/prompts.py), as basal choice questions: minimal, with a definition
# of every label, and the MNLI crowdworker wording (Williams et al., 2018: definitely / might be / definitely false).
VARIANTS = {
    "minimal": {
        "instructions": "Decide how the hypothesis relates to the premise.",
        "criteria": {"entailment": "entailment", "neutral": "neutral", "contradiction": "contradiction"},
    },
    "definitions": {
        "instructions": ("Natural language inference: given the premise and the hypothesis, decide whether the "
                         "hypothesis is entailed by the premise, contradicts it, or is neutral."),
        "criteria": {"entailment": "entailment: the hypothesis must be true if the premise is true",
                     "neutral": "neutral: the hypothesis might or might not be true if the premise is true",
                     "contradiction": "contradiction: the hypothesis cannot be true if the premise is true"},
    },
    "guidelines": {
        "instructions": ("Read the premise, a short text about a situation or event, and assume it is true. "
                         "Is the hypothesis definitely true, might it be true, or is it definitely false?"),
        "criteria": {"entailment": "the hypothesis is definitely true",
                     "neutral": "the hypothesis might be true",
                     "contradiction": "the hypothesis is definitely false"},
    },
}
ORDERS = list(itertools.permutations(range(3)))  # (0, 1, 2) = E, N, C as listed above


def order_name(order):
    return "".join("ENC"[i] for i in order)


def questions(variants, orders=False, order_variant="guidelines"):
    """one choice question per variant; with orders, the chosen variant once more in each of the 5 other orders"""
    qs = {}
    for name in variants:
        v = VARIANTS[name]
        qs[name] = {"type": "choice", "instructions": v["instructions"], "criteria": dict(v["criteria"]),
                    "option_keys": "hide"}
    if orders:
        v = VARIANTS[order_variant]
        keys = list(v["criteria"])
        for order in ORDERS[1:]:
            criteria = {keys[i]: v["criteria"][keys[i]] for i in order}
            qs[f"{order_variant}_order-{order_name(order)}"] = {
                "type": "choice", "instructions": v["instructions"], "criteria": criteria, "option_keys": "hide"}
    return qs


def request(row, qs):
    return {"state": {"premise": row.premise, "hypothesis": row.hypothesis}, "questions": qs, "lang": "en"}


async def _run(frame, qs, raw_path, url, concurrency):
    """send every pair not yet in raw_path; answers are appended as they arrive (any order), keyed by id"""
    done = set()
    if raw_path.exists():
        with open(raw_path) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [row for row in frame.itertuples(index=False) if row.id not in done]
    if not todo:
        return 0, 0.0
    queue = asyncio.Queue()
    for row in todo:
        queue.put_nowait(row)
    start, sent = time.time(), 0
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(raw_path, "a")

    async def worker(client):
        nonlocal sent
        while not queue.empty():
            row = queue.get_nowait()
            for attempt in range(5):
                try:
                    r = await client.post(url, json=request(row, qs), timeout=300)
                    r.raise_for_status()
                    body = r.json()
                    break
                except (httpx.HTTPError, ValueError):
                    if attempt == 4:
                        raise
                    await asyncio.sleep(2 ** attempt)
            out.write(json.dumps({"id": int(row.id), "answers": body["answers"], "usage": body.get("usage")}) + "\n")
            sent += 1
            if sent % 500 == 0:
                out.flush()
                rate = sent / (time.time() - start)
                print(f"  {sent}/{len(todo)}  {rate:.1f} pairs/s  ~{(len(todo) - sent) / rate / 60:.1f} min left",
                      flush=True)

    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    out.close()
    return sent, time.time() - start


def to_parquet(frame, raw_path, out_dir, set_name):
    """raw answers -> one part 3 results file per question (calibrated probabilities as log-probabilities)"""
    answers = {}
    with open(raw_path) as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                answers[item["id"]] = item["answers"]
    missing = set(frame["id"]) - set(answers)
    assert not missing, f"{len(missing)} pairs without an answer in {raw_path}"
    written = []
    for q in answers[frame["id"].iloc[0]]:
        p = np.array([[answers[i][q]["probabilities"][label] for label in LABELS] for i in frame["id"]], dtype=float)
        p = np.clip(p, 1e-12, None)
        p /= p.sum(1, keepdims=True)
        res = pd.DataFrame({"id": frame["id"].to_numpy(), "label": frame["label"].to_numpy()})
        res[LP] = np.log(p)
        path = out_dir / q / f"{set_name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        res.to_parquet(path)
        written.append(q)
    return written


def accuracy(frame, out_dir, q, name):
    res = pd.read_parquet(out_dir / q / f"{name}.parquet")
    pred = res[LP].to_numpy().argmax(1)
    gold = res["label"].to_numpy()
    if name.startswith("hans"):
        return float(((pred == 0) == (gold == 0)).mean())
    return float((pred == gold).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="results folder, e.g. basal-2.0-mini")
    ap.add_argument("--sets", nargs="+", default=["tune"], help=f"'all' or any of {data.SETS}")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--orders", action="store_true",
                    help="the variant chosen on tune (or --order-variant) in all 6 option orders")
    ap.add_argument("--order-variant", default=None, choices=list(VARIANTS),
                    help="default: the variant with the best tune accuracy in summary.json")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/systemone")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N pairs only (a smoke test)")
    args = ap.parse_args()

    sets = data.SETS if args.sets == ["all"] else args.sets
    out_dir = RESULTS_DIR / args.name
    model = httpx.get(args.url.replace("/v1/systemone", "/v1/models"), timeout=30).json()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "server.json").write_text(json.dumps(model, indent=2))
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if args.orders:
        tune = {q: a for q, a in summary.get("tune", {}).items() if q in VARIANTS}
        order_variant = args.order_variant or (max(tune, key=tune.get) if tune else args.variants[0])
        print("option orders of:", order_variant)
        qs = questions([order_variant], orders=True, order_variant=order_variant)
    else:
        qs = questions(args.variants)
    (out_dir / ("questions-orders.json" if args.orders else "questions.json")).write_text(json.dumps(qs, indent=2))

    for name in sets:
        frame = data.load(name)
        if args.limit:
            frame = frame.head(args.limit)
        suffix = "" if not args.limit else f"-first{args.limit}"
        suffix += "-orders" if args.orders else ""
        raw_path = out_dir / "raw" / f"{name}{suffix}.jsonl"
        print(f"{name}: {len(frame)} pairs, {len(qs)} questions each", flush=True)
        sent, seconds = asyncio.run(_run(frame, qs, raw_path, args.url, args.concurrency))
        target = out_dir / "orders" if args.orders else out_dir
        written = to_parquet(frame, raw_path, target, name) if not args.limit else []
        if args.limit:
            print(f"  smoke test: {sent} pairs in {seconds:.0f} s")
            continue
        key = name + ("-orders" if args.orders else "")
        summary.setdefault(key, {})
        for q in written:
            summary[key][q] = accuracy(frame, target, q, name)
        if sent:
            summary[key]["_seconds_per_1k_pairs"] = 1000 * seconds / sent
        print("  accuracy:", {q: round(a, 4) for q, a in summary[key].items() if not q.startswith("_")}, flush=True)
        summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
