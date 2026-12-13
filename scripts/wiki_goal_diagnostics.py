"""Audit cached title coverage and compare search choices with initial titles withheld."""

import argparse
from collections import Counter
from contextlib import closing
import json

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize
from krillion.tools import WikiToolBox
from krillion.wiki_goals import ACTIONS, GOALS, chat, search
from scripts.dev_control import extract_first_guess, load_dev
from scripts.eval_wiki_goals import generator


def coverage(matcher, titles):
    """Exact normalized title matches are diagnostic. They do not choose the answer."""
    best = max((hit[2] for t in titles if (hit := matcher.lookup(t, mode="strict"))), default=0)
    return Counter(valid=int(best > 0), deepcut=int(best >= 85), gem=int(best == 100))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.replace("_", "").isalnum():
        parser.error("Invalid run name")
    root = ROOT / "results"
    output = root / f"{args.run}.diagnostics.json"
    if output.exists():
        parser.error("Already analyzed")
    run = json.loads((root / f"{args.run}.summary.json").read_text())
    if run["split"] != "dev" or run["prompts"] != 84:
        parser.error("Expected full dev run")
    keys, prompts, sheets = load_dev(None, run["seed"])
    topics = json.loads((ROOT / "configs/wiki_dev_topics.json").read_text())
    with (root / f"{args.run}.jsonl").open() as stream:
        rows = {(r["key"], r["goal"], r["mode"]): r for r in map(json.loads, stream)}

    generate = generator(run["base_model"], run["seed"])
    choices = {}
    for offset in range(0, len(keys), 8):
        tasks = [(i, g) for i in range(offset, min(offset + 8, len(keys))) for g in GOALS]
        plans = generate([chat(prompts[i], g, plan=True) for i, g in tasks], 2)
        for (i, goal), plan in zip(tasks, plans, strict=True):
            action = plan.strip().upper()[:1]
            choices[keys[i], goal] = action if action in ACTIONS else "fixed"

    availability = {name: Counter() for name in ("pool", "initial", "fixed", "union_of_actions")}
    stats = {g: Counter() for g in GOALS}
    changed = 0
    with closing(WikiToolBox(offline_only=True)) as wiki:
        for key in keys:
            state = search(wiki, topics[key], key, run["seed"])
            matcher = SheetMatcher(sheets[key])
            fixed = state.initial + state.followup("fixed")
            union = state.initial + tuple(t for a in ACTIONS for t in state.followup(a))
            for name, titles in (("pool", state.initial + state.remaining), ("initial", state.initial),
                                 ("fixed", fixed), ("union_of_actions", union)):
                availability[name].update(coverage(matcher, titles))
            answers = set()
            for goal in GOALS:
                counts = stats[goal]
                adaptive = rows[key, goal, "adaptive"]
                control = rows[key, goal, "fixed"]
                action = adaptive["action"]
                followup = state.followup(action)
                if tuple(adaptive["titles"]) != state.initial + followup or tuple(control["titles"]) != fixed:
                    raise ValueError("Cache does not reproduce the evaluated titles")
                counts.update(coverage(matcher, adaptive["titles"]))
                blind = choices[key, goal]
                counts["blind_" + blind] += 1
                counts["action_changed"] += action != blind
                counts["both_parsed"] += "fixed" not in (action, blind)
                counts["parsed_changed"] += action != blind and "fixed" not in (action, blind)
                guess, other = [extract_first_guess(r["response"]) for r in (adaptive, control)]
                answers.add(normalize(guess))
                counts["different_answer_vs_fixed"] += normalize(guess) != normalize(other)
                counts["different_title_set_vs_fixed"] += set(adaptive["titles"]) != set(fixed)
                counts["matched_followup"] += normalize(guess) in set(map(normalize, followup))
                points, base = [hit[2] if (hit := matcher.lookup(t, mode="semi_strict")) else 0
                                for t in (guess, other)]
                counts["deepcut_gained"] += points >= 85 > base
                counts["deepcut_lost"] += base >= 85 > points
            changed += len(answers) > 1
    diag = dict(run=args.run, prompts=len(keys), title_availability=availability,
                adaptive=stats, answer_changed_across_goals=changed)
    with output.open("x") as out:
        json.dump(diag, out, indent=2)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
