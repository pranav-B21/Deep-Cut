"""Build the locked M0 development keys from the frozen train partition only."""

import gzip
import json
from collections import defaultdict

from krillion.data import RAW, ROOT, load_splits
from krillion.match import normalize


def partition(keys, answers):
    train = sorted(k for k in keys if k[:10] < "2026-10-18")
    dev, dropped = [], []
    if any(not answers.get(k) or k[:10] > "2026-10-31" for k in keys):
        raise ValueError("Missing sheet or unexpected training date")
    for key in sorted(set(keys) - set(train)):
        held = answers[key]
        repeated = any(2 * len(held & answers[old]) >= len(held) for old in train)
        (dropped if repeated else dev).append(key)
    return {"train": train, "dev": dev, "dropped_near_duplicates": dropped}


def main():
    frozen = load_splits()
    keys = set(frozen["train"])
    if keys.intersection(frozen["val"]) or keys.intersection(frozen["test"]):
        raise ValueError("Frozen train overlaps evaluation keys")
    answers, gems = defaultdict(set), defaultdict(set)
    with gzip.open(RAW, "rt") as rows:
        for line in rows:
            row = json.loads(line)
            key = f"{row['game_id']}#{row['round']}"
            if row["mode"] != "daily" or key not in keys:
                continue
            if row.get("source") == "popularity":
                raise ValueError("Non-editorial label in training data")
            answers[key].add(normalize(row["answer"]))
            if row["tier"] == "krillion" and row["score"] == 100:
                gems[key].add(row["answer"])
    split = partition(keys, answers)
    counts = {key: len(value) for key, value in split.items()}
    counts["gems"] = sum(len(gems[key]) for key in split["dev"])
    print(counts)
    if counts != {"train": 657, "dev": 84, "dropped_near_duplicates": 14, "gems": 101}:
        raise ValueError("Unexpected partition. Check GOAL.md and the data snapshot.")
    path = ROOT / "data/dev.json"
    if path.exists():
        if json.loads(path.read_text()) != split:
            raise ValueError("Existing dev partition differs. Preserving it.")
    else:
        with path.open("x") as stream:
            json.dump(split, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
