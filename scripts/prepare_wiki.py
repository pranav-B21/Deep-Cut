"""Build paired model-only training sets from saved 7B samples and Wikipedia links."""

import argparse
import json
import random
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from krillion.data import HIGH_TIERS, ROOT, load_clean_train_sheets
from krillion.match import SheetMatcher, normalize
from krillion.prompts import messages
from krillion.tools import DEFAULT_CACHE, WikiToolBox, phrase_zipf


def retrieve(toolbox, pages, keys):
    """Only the public list title goes to Wikipedia, never a prompt or answer."""
    candidates = defaultdict(dict)
    for title, targets in pages.items():
        active = set(targets).intersection(keys)
        if not active:
            continue
        source, links, _ = toolbox.list_links(title)
        if not links:
            raise ValueError(f"No links for {title!r}. Check the page or cache.")
        for link in links:
            name = normalize(link)
            if name:
                for key in active:
                    candidates[key].setdefault(name, (link, source))
    return candidates


def model_samples(stream):
    samples = defaultdict(set)
    for line in stream:
        _, question, answer = json.loads(line)["messages"]
        samples[question["content"]].add(normalize(answer["content"]))
    return samples


def match_rows(key, answers, samples, links):
    """Apply the same strict sheet filter to both sources."""
    exact = SheetMatcher(answers).exact
    rows = []
    for name in sorted(samples | links.keys()):
        hit = exact.get(name)
        if not name or not hit or hit[1] not in HIGH_TIERS:
            continue
        answer, tier, _ = hit
        link, source = links.get(name, (None, None))
        rows.append(dict(key=key, answer=answer, tier=tier, model=name in samples,
                         title=link, source=source))
    return rows


def select_additions(records, held, extra, rng):
    """Prioritize gems, then vary Deep Cuts across prompts with overlapping answers."""
    counts = Counter()
    options = defaultdict(list)
    for row in records:
        row["selected"] = row["model"]
        if row["key"] in held:
            continue
        if row["model"]:
            counts[normalize(row["answer"])] += 1
        else:
            options[row["key"]].append(row)

    def priority(row):
        freq = phrase_zipf(row["title"])
        return (row["tier"] != "krillion", counts[normalize(row["answer"])],
                not 0 < freq <= 3.5, freq == 0)

    # Give narrow prompts first pick. Break ties deterministically with the run seed.
    for choices in sorted(options.values(), key=len):
        rng.shuffle(choices)
        for row in sorted(choices, key=priority)[:extra]:
            row["selected"] = True
            counts[normalize(row["answer"])] += 1


def export(path, records, prompts, seed, extra=2):
    rng = random.Random(seed)
    base_keys = sorted({r["key"] for r in records if r["model"]})
    if len(base_keys) < 2:
        raise ValueError("Need saved high-tier samples for at least two training prompts")
    # Split by prompt, never individual answers. Both runs get identical loss monitoring.
    held = set(rng.sample(base_keys, max(1, len(base_keys) // 10)))
    select_additions(records, held, extra, rng)
    rows = [r for r in records if r["selected"]]
    rng.shuffle(rows)
    valid = [r for r in rows if r["key"] in held and r["model"]]
    train = [r for r in rows if r["key"] not in held]
    control = [r for r in train if r["model"]]
    path.mkdir(parents=True, exist_ok=False)
    for dataset, examples in (("control", control), ("augmented", train)):
        folder = path / dataset
        folder.mkdir()
        for file, group in (("train", examples), ("valid", valid)):
            with (folder / f"{file}.jsonl").open("x") as out:
                for row in group:
                    chat = messages(prompts[row["key"]], style="gem", answer=row["answer"])
                    out.write(json.dumps({"messages": chat}) + "\n")
    with (path / "evidence.jsonl").open("x") as out:
        for row in records:
            out.write(json.dumps(dict(row, held=row["key"] in held)) + "\n")
    additions = [r for r in train if not r["model"]]
    frequencies = Counter(normalize(r["answer"]) for r in additions)
    return {
        "unique_added_answers": len(frequencies),
        "max_added_repeats": max(frequencies.values(), default=0),
        "control_rows": len(control), "augmented_rows": len(train), "valid_rows": len(valid),
        "control_prompts": len({r["key"] for r in control}),
        "augmented_prompts": len({r["key"] for r in train}),
        "control_tiers": dict(Counter(r["tier"] for r in control)),
        "augmented_tiers": dict(Counter(r["tier"] for r in train)),
        "added_train": dict(Counter(r["tier"] for r in additions)),
        "added_train_prompts": len({r["key"] for r in train} - set(base_keys)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/sft/q7b4_rft_obscure/train.jsonl")
    parser.add_argument("--pages", type=Path, default=ROOT / "configs/wiki_lists.json")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--fetch", action="store_true", help="Download uncached public Wikipedia lists")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Only use the first N mapped train prompts")
    parser.add_argument("--extra", type=int, default=2, help="Maximum added examples per prompt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.extra < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Choose a fresh directory and positive limits")

    pages = json.loads(args.pages.read_text())
    keys, prompts, sheets = load_clean_train_sheets()
    mapped = list(dict.fromkeys(k for targets in pages.values() for k in targets))
    if not mapped or set(mapped) - set(keys):
        parser.error("Map Wikipedia pages to eligible training keys only")
    if args.limit:
        keys = mapped[:args.limit]
    if len({prompts[k].strip().casefold() for k in keys}) != len(keys):
        parser.error("Ambiguous training prompt in saved model samples")
    with args.source.open() as stream:
        samples = model_samples(stream)
    with closing(WikiToolBox(cache_path=args.cache, offline_only=not args.fetch, min_interval=0.75)) as wiki:
        candidates = retrieve(wiki, pages, set(keys))
    records = [
        row for k in keys
        for row in match_rows(k, sheets[k], samples[prompts[k]], candidates.get(k, {}))
    ]
    new = [r for r in records if not r["model"]]
    summary = {
        "seed": args.seed, "extra": args.extra, "train_keys": len(keys),
        "mapped_keys": len(candidates),
        "model_high_tier_on_mapped_keys": dict(Counter(
            r["tier"] for r in records if r["model"] and r["key"] in candidates
        )),
        "model_high_tier": dict(Counter(r["tier"] for r in records if r["model"])),
        "wiki_high_tier": dict(Counter(r["tier"] for r in records if r["title"])),
        "new_high_tier": dict(Counter(r["tier"] for r in new)),
        "new_answer_prompts": len({r["key"] for r in new}),
        **export(args.output, records, prompts, args.seed, args.extra),
    }
    print(json.dumps(summary, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
