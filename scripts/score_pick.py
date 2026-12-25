"""Compare the Pick arm with the Direct arm from saved dev outputs, and apply gate 4 of agents/plans/pick-best-answer.md.

  python scripts/score_pick.py --pick pick8_pick_dev84 --direct pick8_direct_dev84 --name pick8_compare_dev84

Reads results/NAME.outputs.jsonl (dev_control.py --save-raw). Dev only.
"""

import argparse
import json

import numpy as np

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize
from krillion.prompts import PICK_CANDIDATES, parse_pick
from scripts.dev_control import load_dev, summarize
from scripts.pick_best import distinct

RETRIES = 5
COVERAGE_POINTS = 0.10  # enough coverage: candidates hold a Deep Cut this much more often than Direct submits one
VALID_DROP = 0.02


def score_text(text, matcher):
    candidates, submitted = parse_pick(text)
    points = lambda answer: (matcher.lookup(answer, mode="semi_strict") or (None, None, 0))[2]
    tries = [points(a) for a in distinct(submitted)[:RETRIES]]
    pool = [points(a) for a in distinct(candidates)[:PICK_CANDIDATES]]
    listed = {normalize(a) or a for a in candidates}
    first = tries[0] if tries else 0
    return {
        "valid@1": first > 0, "deepcut+@1": first >= 85, "gem@1": first == 100, "points@1": first,
        "retry_points": next((p for p in tries if p), 0), "submitted": bool(tries), "listed": len(pool),
        "coverage": any(p >= 85 for p in pool),
        "random_deepcut+": np.mean([p >= 85 for p in pool]) if pool else 0,
        "random_valid": np.mean([p > 0 for p in pool]) if pool else 0,
        "pick_was_listed": bool(submitted) and (normalize(submitted[0]) or submitted[0]) in listed,
    }


def score_run(outputs, sheets):
    rows = {}
    for o in outputs:
        matcher = SheetMatcher(sheets[o["key"]])
        scored = [score_text(t, matcher) for t in o["texts"]]
        rows[o["key"]] = {f: float(np.mean([s[f] for s in scored])) for f in scored[0]}
    return rows


def paired(rows, field, against, other=None):
    return summarize({k: {"d": r[field]} for k, r in rows.items()},
                     {k: {"d": r[other or field]} for k, r in against.items()})["d"]


def verdict(delta, room, choosing):
    """Gate 4, and if it fails, whether the plan's condition for the Check arm is met."""
    if delta["deepcut+@1"][1] > 0 and delta["valid@1"][0] >= -VALID_DROP:
        return "pass"
    if room[0] >= COVERAGE_POINTS and choosing[1] <= 0:
        return "fail: enough coverage, choosing no better than random; train the Check arm"
    return "fail: stop and report"


def compare(pick, direct):
    fields = ("valid@1", "deepcut+@1", "gem@1", "points@1", "retry_points")
    delta = {f: paired(pick, f, direct) for f in fields}
    room = paired(pick, "coverage", direct, "deepcut+@1")
    choosing = paired(pick, "deepcut+@1", pick, "random_deepcut+")
    covered = sum(r["coverage"] for r in pick.values())
    return {
        "prompts": len(pick), "pick": summarize(pick), "direct": summarize({k: {f: r[f] for f in fields}
                                                                           for k, r in direct.items()}),
        "pick_minus_direct": delta, "coverage_minus_direct_deepcut": room, "pick_minus_random_deepcut": choosing,
        "pick_minus_random_valid": paired(pick, "valid@1", pick, "random_valid"),
        "pick_accuracy": sum(r["deepcut+@1"] for r in pick.values()) / covered if covered else None,
        "random_pick_accuracy": sum(r["random_deepcut+"] for r in pick.values()) / covered if covered else None,
        "gate_4": verdict(delta, room, choosing),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--direct", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out = ROOT / "results" / f"{args.name}.summary.json"
    if out.exists():
        ap.error("Choose a fresh name")
    _, _, sheets = load_dev(None, 0)
    runs = []
    for name in (args.pick, args.direct):
        lines = (ROOT / "results" / f"{name}.outputs.jsonl").read_text().splitlines()
        runs.append(score_run([json.loads(line) for line in lines], sheets))
    result = {"pick_run": args.pick, "direct_run": args.direct} | compare(*runs)
    out.write_text(json.dumps(result | {"by_prompt": {"pick": runs[0], "direct": runs[1]}}, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
