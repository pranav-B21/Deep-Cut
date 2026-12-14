"""Build supervised candidate-generator warm-up data if the existing generator misses the RL gate."""
import json
import random
from collections import Counter

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize
from krillion.prompts import messages
from scripts.her_collect import training_data
from scripts.her_train import load_pools


def main():
    keys, prompts, sheets = training_data()
    pools, _ = load_pools("her_pool_train62", "train", keys, prompts)
    other = sorted(k for k in prompts if k not in keys)
    rng = random.Random(0)
    rng.shuffle(other)
    train, monitor, counts = [], [], Counter()
    for pool in pools:
        key = pool["key"]
        answers = sheets[key]
        matcher = SheetMatcher(answers)
        # Seed a supervised proposal with editorial training gems and verified
        # teacher samples. Replay itself uses only fresh, unfiltered generations.
        gems = sorted(a for a, (t, _) in answers.items() if t == "krillion")
        teacher = {}
        for a in pool["answers"]:
            hit = matcher.lookup(a, mode="strict")
            if hit and hit[1] in ("rare", "deepcut"):
                teacher[normalize(hit[0])] = hit[0]
        extra = rng.sample(sorted(teacher.values()), min(len(teacher), 3))
        for answer in gems + extra:
            counts[answers[answer][0]] += 1
            train.append({"messages": messages(prompts[key], "gem", answer)})
    for k in other:
        gems = sorted(a for a, (t, _) in sheets[k].items() if t == "krillion")
        if gems:
            monitor.append({"messages": messages(prompts[k], "gem", gems[0])})
        if len(monitor) == 32:
            break
    rng.shuffle(train)
    target = ROOT / "data/sft/her_proposal"
    target.mkdir(parents=True, exist_ok=False)
    for filename, data in (("train", train), ("valid", monitor)):
        with (target / f"{filename}.jsonl").open("x") as out:
            for row in data:
                out.write(json.dumps(row) + "\n")
    print(len(train), len(monitor), dict(counts))


if __name__ == "__main__":
    main()
