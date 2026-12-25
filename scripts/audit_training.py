"""Audit historical list supervision and isolate development-safe training rows."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from krillion.data import ROOT, RAW
from krillion.match import normalize
from krillion.prompts import parse_final_list


def audit(rows, source, split):
    parts = {key: name for name, group in split.items() for key in group}
    if len(parts) != sum(map(len, split.values())):
        raise ValueError("Overlapping partition")
    by_prompt, gems = defaultdict(set), defaultdict(set)
    for line in rows:
        row = json.loads(line)
        key = f"{row['game_id']}#{row['round']}"
        if row["mode"] == "daily" and key in parts:
            by_prompt[row["prompt"]].add(key)
            if row["tier"] == "krillion":
                gems[key].add(normalize(row["answer"]))
    counts, clean = Counter(), []
    for line in source:
        _, question, reply = json.loads(line)["messages"]
        ids = by_prompt[question["content"]]
        if len(ids) != 1:
            counts["ambiguous_or_missing"] += 1
            continue
        key, = ids
        counts[parts[key]] += 1
        if parts[key] == "train":
            clean.append(line)
        for i, guess in enumerate(parse_final_list(reply["content"])):
            counts["answers"] += 1
            hit = normalize(guess) in gems[key]
            counts["gem_matches"] += int(hit)
            counts["first_gem_matches"] += int(i == 0 and hit)
            counts["clean_first_gem_matches"] += int(i == 0 and hit and parts[key] == "train")
    return dict(counts), clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    split = json.loads((ROOT / "data/dev.json").read_text())
    with gzip.open(RAW, "rt") as rows, args.source.open() as source:
        counts, clean = audit(rows, source, split)
    print(counts)
    if args.export:
        if not clean or counts.get("ambiguous_or_missing"):
            raise ValueError("Review training prompt mapping before export")
        dest = ROOT / "data/sft/q7b4_dev_clean"
        dest.mkdir(parents=True, exist_ok=False)
        with (dest / "train.jsonl").open("x") as stream:
            stream.writelines(clean)


if __name__ == "__main__":
    main()
