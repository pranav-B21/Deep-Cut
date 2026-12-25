"""Build matched Direct and Pick training data from lists the model wrote for prompts it never trained on.

  python scripts/prepare_pick.py folds --pool POOL --output DIR   # split dev-train in two, with rft_dc_first data per half
  python scripts/prepare_pick.py build --folds DIR --pool-a A --pool-b B --output DIR2

`folds` keeps prompts with overlapping sheets in the same half, so a half's model hasn't seen a near-copy of the other
half's prompts. Pool A is sampled by the model trained on half A, for the prompts of half B, and the reverse for pool B.

`build` turns one sampled list into one example per arm with the same submission. Direct submits it; Pick first writes
the whole list, right and wrong answers alike, in shuffled order. Dev-train prompts only. Output stays local (data/sft/).
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from krillion.data import ROOT
from krillion.match import normalize
from krillion.prompts import PICK_CANDIDATES, list_messages, messages
from krillion.tools import phrase_zipf
from scripts import prepare_rft_dc_first as dc
from scripts.choice_signals import group_key
from scripts.sample_pool import load_train

DEEP_CUT = 85
BIG_SHEET = 1000  # a miss on a smaller sheet is unknown, not wrong (GOAL.md)
MAX_SUBMIT = 5
EARLY_MONTHS = ("07", "08")  # small sheets where "Deep Cut" covers 40-60% of answers; one list per prompt, as in rft_dc_first


# ---------------------------------------------------------------- folds

def overlap_groups(answers, max_overlap=0.5):
    """Groups of prompts linked by sheets that share at least max_overlap of the smaller one."""
    parent = {k: k for k in answers}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    holders = defaultdict(list)
    for k, sheet in answers.items():
        for a in sheet:
            holders[a].append(k)
    shared = Counter()
    for keys in holders.values():
        keys.sort()
        shared.update((x, y) for i, x in enumerate(keys) for y in keys[i + 1:])
    for (x, y), n in shared.items():
        if n >= max_overlap * min(len(answers[x]), len(answers[y])):
            parent[find(x)] = find(y)
    groups = defaultdict(list)
    for k in answers:
        groups[find(k)].append(k)
    return sorted(sorted(g) for g in groups.values())


def split_folds(groups, seed):
    """Halves of about equal size. Largest groups first, each to the smaller half."""
    order = list(groups)
    random.Random(seed).shuffle(order)
    folds = {"a": [], "b": []}
    for group in sorted(order, key=len, reverse=True):
        min(folds.values(), key=len).extend(group)
    total = sum(map(len, folds.values()))
    if min(map(len, folds.values())) < 0.45 * total:
        raise SystemExit(f"halves are uneven ({len(folds['a'])}/{len(folds['b'])}): the largest group is too big to split")
    return {name: sorted(keys) for name, keys in folds.items()}


def make_folds(args):
    keys, _, sheets = load_train()
    groups = overlap_groups({k: {normalize(a) for a in sheets[k]} for k in keys})
    folds = split_folds(groups, args.seed)
    rows = {r["key"]: r for r in dc.read_pool(args.pool)}
    if not set(rows) <= set(keys):
        raise SystemExit("pool holds prompts outside dev-train")
    recipe = argparse.Namespace(seed=args.seed, monitor=12, max_lists_per_prompt=2, early_months_max=1, tie_margin=1,
                                include_no_dc=True, control=None)
    args.output.mkdir(parents=True)
    stats = {"groups": len(groups), "largest_group": max(map(len, groups))}
    for name, fold in folds.items():
        train, valid, info, _ = dc.build([rows[k] for k in fold if k in rows], recipe)
        write_rows(args.output / f"fold_{name}", train, valid)
        (args.output / f"keys_{name}.json").write_text(json.dumps(fold))
        stats[name] = {"prompts": len(fold), "train_lists": len(train), "valid_lists": len(valid),
                       "led_by_dc": info["prompts_led_by_dc_plus"]}
    (args.output / "folds.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------- examples

def read_lists(row):
    """Each sampled list as distinct candidates: text, group (for repetition) and score (0 = not on the sheet)."""
    lists = []
    for comp in row["completions"]:
        out, seen = [], set()
        for a in comp["answers"]:
            group, hit = group_key(a["text"]), a["semi_strict"]
            same = {group} | ({"sheet:" + hit["answer"]} if hit else set())
            if not group or same & seen:
                continue
            seen |= same
            out.append({"text": a["text"], "group": group, "score": hit["score"] if hit else 0})
        lists.append(out[:PICK_CANDIDATES])
    return lists


def choose(cands, count, min_count):
    """(pick, fallbacks) among the accepted candidates of one list, or None if nothing was accepted.

    Pick: best tier, then the rarest word among answers seen in at least min_count lists, else the most repeated.
    Fallbacks: most repeated first (agents/ideas/choice-signals.md).
    """
    accepted = [c for c in cands if c["score"]]
    if not accepted:
        return None
    best = max(c["score"] for c in accepted)
    top = [c for c in accepted if c["score"] == best]
    known = [c for c in top if count[c["group"]] >= min_count]
    if known:
        pick = min(known, key=lambda c: (phrase_zipf(c["text"]), -count[c["group"]], c["group"]))
    else:
        pick = min(top, key=lambda c: (-count[c["group"]], c["group"]))
    rest = sorted((c for c in accepted if c is not pick), key=lambda c: (-count[c["group"]], c["group"]))
    return pick, rest[:MAX_SUBMIT - 1]


def prompt_examples(row, seed, max_lists=3, min_candidates=5, min_count=4):
    """Up to max_lists examples with different picks. Lists that hold a Deep Cut go first, otherwise random order."""
    rng = random.Random(f"{seed}:{row['key']}")
    lists = read_lists(row)
    count = Counter(c["group"] for cands in lists for c in cands)
    if row["key"][5:7] in EARLY_MONTHS:
        max_lists = 1
    usable = [cands for cands in lists if len(cands) >= min_candidates]
    rng.shuffle(usable)
    usable.sort(key=lambda cands: max(c["score"] for c in cands) < DEEP_CUT)
    out, picked = [], set()
    for cands in usable:
        chosen = choose(cands, count, min_count)
        if chosen is None or chosen[0]["group"] in picked:
            continue
        picked.add(chosen[0]["group"])
        shown = rng.sample(cands, len(cands))
        out.append({"key": row["key"], "prompt": row["prompt"], "sheet_size": row["sheet_size"], "candidates": shown,
                    "submit": [chosen[0], *chosen[1]]})
        if len(out) == max_lists:
            break
    return out


def block(tag, items):
    return "\n".join([f"<{tag}>", *(f"- {c['text'].strip()}" for c in items), f"</{tag}>"])


def to_rows(example):
    """The Direct and Pick training rows of one example. Their submissions are identical text."""
    submission = block("answer", example["submit"])
    direct = list_messages(example["prompt"], MAX_SUBMIT) + [{"role": "assistant", "content": submission}]
    pick = messages(example["prompt"], "pick", block("think", example["candidates"]) + "\n" + submission)
    return {"messages": direct}, {"messages": pick}


def describe(examples):
    wrong = [sum(not c["score"] for c in e["candidates"]) for e in examples]
    big = [w for w, e in zip(wrong, examples) if e["sheet_size"] >= BIG_SHEET]
    places = Counter(e["candidates"].index(e["submit"][0]) + 1 for e in examples)
    return {
        "examples": len(examples), "prompts": len({e["key"] for e in examples}),
        "pick_score": dict(sorted(Counter(e["submit"][0]["score"] for e in examples).items())),
        "with_off_sheet_candidate": sum(w > 0 for w in wrong),
        "big_sheet_examples": len(big), "big_sheet_with_off_sheet_candidate": sum(w > 0 for w in big),
        "off_sheet_share": round(sum(wrong) / max(1, sum(len(e["candidates"]) for e in examples)), 3),
        "list_sizes": dict(sorted(Counter(len(e["candidates"]) for e in examples).items())),
        "submitted": dict(sorted(Counter(len(e["submit"]) for e in examples).items())),
        "pick_position": dict(sorted(places.items())),
    }


def write_rows(folder, train, valid):
    folder.mkdir(parents=True)
    for name, rows in (("train", train), ("valid", valid)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_unseen(folds, pool_a, pool_b):
    """Rows of both pools, checked to be about prompts that the sampling model's half doesn't contain."""
    rows = []
    for path, trained, other in ((pool_a, "a", "b"), (pool_b, "b", "a")):
        pool = dc.read_pool(path)
        allowed = set(json.loads((folds / f"keys_{other}.json").read_text()))
        if not {r["key"] for r in pool} <= allowed:
            raise SystemExit(f"{path} holds prompts outside half {other}")
        if any(not (r["adapter"] or "").endswith(f"fold_{trained}") for r in pool):
            raise SystemExit(f"{path} wasn't sampled by the fold_{trained} adapter")
        if any(r["max_guesses"] != PICK_CANDIDATES for r in pool):
            raise SystemExit(f"{path} wasn't sampled with lists of {PICK_CANDIDATES}")
        rows += pool
    return sorted(rows, key=lambda r: r["key"])


def build(args):
    rows = read_unseen(args.folds, args.pool_a, args.pool_b)
    by_prompt = [e for e in (prompt_examples(r, args.seed) for r in rows) if e]
    random.Random(args.seed).shuffle(by_prompt)
    valid = [e for group in by_prompt[:args.monitor] for e in group]
    train = [e for group in by_prompt[args.monitor:] for e in group]
    random.Random(args.seed + 1).shuffle(train)
    if not train or not valid:
        raise SystemExit("too few examples")
    for arm, name in enumerate(("direct", "pick")):
        write_rows(args.output / name, [to_rows(e)[arm] for e in train], [to_rows(e)[arm] for e in valid])
    lists = [cands for r in rows for cands in read_lists(r)]
    stats = {
        "pool_prompts": len(rows), "prompts_without_example": len(rows) - len(by_prompt),
        "pool_first_accepted": round(sum(bool(x and x[0]["score"]) for x in lists) / len(lists), 3),
        "pool_list_with_dc": round(sum(any(c["score"] >= DEEP_CUT for c in x) for x in lists) / len(lists), 3),
        # One pass over the data at batch size 8, to the nearest 50; both arms use it (agents/ideas/pick-from-list.md).
        "iters": max(50, 50 * round(len(train) / 8 / 50)),
        "train": describe(train), "valid": describe(valid),
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    f = sub.add_parser("folds")
    f.add_argument("--pool", type=Path, default=ROOT / "data/sft/pools/rft_clean657_it100_train657.jsonl",
                   help="the pool rft_dc_first was built from")
    f.set_defaults(run=make_folds)
    b = sub.add_parser("build")
    b.add_argument("--folds", type=Path, required=True, help="output of the folds step")
    b.add_argument("--pool-a", type=Path, required=True, help="sampled by fold_a, on half b")
    b.add_argument("--pool-b", type=Path, required=True, help="sampled by fold_b, on half a")
    b.add_argument("--monitor", type=int, default=24, help="prompts held out to monitor the loss")
    b.set_defaults(run=build)
    for p in (f, b):
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.output.exists():
        ap.error(f"output already exists: {args.output}")
    args.run(args)


if __name__ == "__main__":
    main()
