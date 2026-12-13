"""Compare direct answers and two equal-title-budget search policies on dev only."""

import argparse
import datetime
import json
import subprocess
import time
from collections import Counter
from contextlib import closing

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize
from krillion.tools import WikiToolBox
from krillion.wiki_goals import GOALS, INITIAL, FOLLOWUP, explore, search
from scripts.dev_control import DEFAULT_MODEL, extract_first_guess, load_dev, summarize


def score(rows, sheets):
    matchers = {k: SheetMatcher(s) for k, s in sheets.items()}
    groups = {goal: {m: {} for m in ("direct", "fixed", "adaptive")} for goal in GOALS}
    actions = {g: {} for g in GOALS}
    for row in rows:
        key, goal, mode = row["key"], row["goal"], row["mode"]
        guess = extract_first_guess(row["response"])
        match = matchers[key].lookup(guess, mode="semi_strict")
        points = match[2] if match else 0
        row.update(guess=guess, points=points)
        groups[goal][mode][key] = {
            "valid@1": int(bool(match)), "deepcut+@1": int(points >= 85),
            "gem@1": int(points == 100), "points": points,
            "from_titles": int(normalize(guess) in {normalize(t) for t in row["titles"]}),
        }
        if mode == "adaptive":
            actions[goal][key] = row["action"]
    metrics = {}
    for goal, arms in groups.items():
        metrics[goal] = {m: summarize(values) for m, values in arms.items()}
        for ref in ("direct", "fixed"):
            metrics[goal][f"adaptive_minus_{ref}"] = summarize(arms["adaptive"], arms[ref])
        metrics[goal]["actions"] = dict(Counter(actions[goal].values()))
    changed = sum(len({v[key] for v in actions.values()}) > 1 for key in sheets)
    return metrics, changed


def generator(model_name, seed):
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    mx.random.seed(seed)
    model, tokenizer = load(model_name)

    def generate(chats, max_tokens):
        ids = [tokenizer.apply_chat_template(c, add_generation_prompt=True, enable_thinking=False)
               for c in chats]
        return batch_generate(model, tokenizer, ids, max_tokens=max_tokens,
                              prefill_batch_size=8, completion_batch_size=24).texts

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--limit", type=int, choices=range(1, 85))
    parser.add_argument("--fetch", action="store_true", help="Cache missing public topic pages before inference")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Invalid run name")
    results = ROOT / "results"
    path = results / f"{args.name}.summary.json"
    trace = results / f"{args.name}.jsonl"
    if path.exists() or trace.exists():
        parser.error("Choose a fresh run name")

    keys, prompts, sheets = load_dev(args.limit, args.seed)
    topics = json.loads((ROOT / "configs/wiki_dev_topics.json").read_text())
    with closing(WikiToolBox(offline_only=not args.fetch, min_interval=0.65)) as wiki:
        cases = {k: (p, search(wiki, topics[k], k, args.seed)) for k, p in zip(keys, prompts, strict=True)}
    generate = generator(args.model, args.seed)
    started = time.monotonic()
    rows = []
    with trace.open("x") as out:
        for offset in range(0, len(keys), 8):
            batch = explore({k: cases[k] for k in keys[offset:offset+8]}, generate)
            for row in batch:
                out.write(json.dumps(row) + "\n")
            out.flush()
            rows.extend(batch)
            print(f"{len(rows)//9}/{len(keys)} prompts, {time.monotonic()-started:.1f}s", flush=True)
    elapsed = time.monotonic() - started
    metrics, changed = score(rows, sheets)
    run = dict(name=args.name, base_model=args.model, seed=args.seed, split="dev", prompts=len(keys),
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               initial=INITIAL, followup=FOLLOWUP, temperature=0, match_mode="semi_strict",
               action_changed_across_goals=changed, generation_seconds=round(elapsed, 2), metrics=metrics)
    with path.open("x") as out:
        json.dump(run, out, indent=2)
    with (results / "LEDGER.jsonl").open("a") as out:
        out.write(json.dumps(run) + "\n")
    for g, m in metrics.items():
        print(g, m["actions"], {arm: {k: round(v[0], 4) for k, v in m[arm].items()}
                               for arm in ("direct", "fixed", "adaptive")})


if __name__ == "__main__":
    main()
