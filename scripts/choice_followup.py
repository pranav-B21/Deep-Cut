"""Two follow-ups to choice_signals.py (CPU only; writes aggregates only).

coverage: share of prompts with an accepted answer, and with a Deep Cut or better, among the first k distinct candidates
          read from a prompt's pooled lists in random list order.
rule:     the fixed choosing rules applied to the candidate lists a trained pick adapter wrote on dev, compared with
          the adapter's own choice from the same lists. Frequency comes from the prompt's other generations.
"""

import argparse
import json
import random
import re
from collections import Counter

import numpy as np

from krillion.data import ROOT, load_sheets
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
from krillion.tools import phrase_zipf
from scripts.choice_signals import DEEP_CUT, ci, group_key, read_prompt

KS = [1, 3, 5, 8, 12, 16, 24]


def coverage(prompts, rnd, rng, shuffles=50):
    any_ok, high = [], []
    for p in prompts:
        rows = []
        for _ in range(shuffles):
            seen = list(dict.fromkeys(k for x in rnd.sample(p["lists"], len(p["lists"])) for k in x))
            s = [p["score"][k] for k in seen]
            rows.append([[max(s[:k], default=0) > 0, max(s[:k], default=0) >= DEEP_CUT] for k in KS + [len(s)]])
        m = np.mean(rows, 0)
        any_ok.append(m[:, 0])
        high.append(m[:, 1])
    names = [str(k) for k in KS] + ["all"]
    return {"prompts": len(prompts), "median_distinct": float(np.median([len(p["score"]) for p in prompts])),
            "accepted": {n: ci(np.array(any_ok)[:, i], rng) for i, n in enumerate(names)},
            "deepcut+": {n: ci(np.array(high)[:, i], rng) for i, n in enumerate(names)}}


def parse_draw(text):
    m = re.search(r"Candidates:(.*)", text)
    raw = [c.strip() for c in m.group(1).split("|")] if m else []
    c = re.search(r"Checks:(.*)", text)
    checks = [x.strip() for x in c.group(1).split("|")] if c else []
    final = parse_final_list(text)
    out = {}
    for t in raw:
        out.setdefault(group_key(t), t)
    out.pop("", None)
    return out, (group_key(final[0]) if final else ""), list(zip(raw, checks))


def rule(draws_path, rng):
    sheets, dev = load_sheets(), set(json.loads((ROOT / "data/dev.json").read_text())["dev"])
    names = ["own choice", "most frequent", "lowest zipf, seen >=25%", "random", "perfect chooser"]
    per, checks = {n: [] for n in names}, Counter()
    for line in open(draws_path):
        row = json.loads(line)
        if row["key"] not in dev:
            raise SystemExit("draws hold prompts outside dev")
        match = SheetMatcher(sheets[row["key"]].answers)
        big = match.sheet_size >= 1000

        def score(t):
            hit = match.lookup(t, mode="semi_strict")
            return hit[2] if hit else 0
        draws = [parse_draw(t) for t in row["texts"]]
        count = Counter(k for c, _, _ in draws for k in c)
        res = {n: [] for n in names}
        for cands, pick, labels in draws:
            if pick not in cands:  # compare choices only where the adapter really chose from its own list
                continue
            s = {k: score(t) for k, t in cands.items()}
            share = {k: (count[k] - 1) / (len(draws) - 1) for k in cands}
            zipf = {k: phrase_zipf(t) for k, t in cands.items()}
            picks = {"own choice": pick, "most frequent": max(cands, key=share.get),
                     "lowest zipf, seen >=25%": max(cands, key=lambda k: (share[k] >= .25,
                                                                         -zipf[k] if share[k] >= .25 else share[k])),
                     "perfect chooser": max(cands, key=s.get)}
            for n, k in picks.items():
                res[n].append((s[k] > 0, s[k] >= DEEP_CUT, s[k]))
            res["random"].append(np.mean([(x > 0, x >= DEEP_CUT, x) for x in s.values()], 0))
            for t, lab in labels:
                x = score(t)
                truth = "deepcut+" if x >= DEEP_CUT else "lower" if x else "missing"
                checks[f"{lab} -> {truth}"] += 1
                if big:
                    checks[f"[sheet >=1000] {lab} -> {truth}"] += 1
        if res["own choice"]:
            for n in names:
                per[n].append(np.mean(res[n], 0))
    per = {n: np.array(v, float) for n, v in per.items()}
    cols = ["valid@1", "deepcut+@1", "points@1"]
    return {"prompts": len(per["own choice"]),
            "scores": {n: {c: ci(v[:, j], rng) for j, c in enumerate(cols)} for n, v in per.items()},
            "vs_own_choice": {n: {c: ci(v[:, j] - per["own choice"][:, j], rng) for j, c in enumerate(cols)}
                              for n, v in per.items() if n != "own choice"},
            "check_labels": {k: n for k, n in checks.most_common() if n >= 5}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool")
    ap.add_argument("--trained-on", help="JSONL the sampled adapter was trained on")
    ap.add_argument("--draws", nargs="*", default=[], help="draws.jsonl files from a pick adapter on dev")
    args = ap.parse_args()
    out_path = ROOT / "results" / f"{args.name}.summary.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; use a new --name")
    rng, rnd, report = np.random.default_rng(0), random.Random(0), {}
    if args.pool:
        seen = [m["content"] for line in open(args.trained_on) for m in json.loads(line)["messages"] if m["role"] == "user"]
        prompts = [read_prompt(json.loads(line)) for line in open(args.pool)]
        unseen = [p for p in prompts if not any(p["prompt"] in s for s in seen)]
        report["coverage"] = {"all": coverage(prompts, rnd, rng), "unseen": coverage(unseen, rnd, rng),
                              "unseen_big": coverage([p for p in unseen if p["size"] >= 1000], rnd, rng)}
    for path in args.draws:
        report[path.rsplit("/", 1)[-1].replace(".draws.jsonl", "")] = rule(path, rng)
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
