"""Build leak-free same-prompt preference pairs from clean train prompts only (excluding dev/val/test)."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from krillion.data import ROOT, load_clean_train_sheets
from krillion.match import normalize


def format_answer(answer: str, style: str) -> str:
    if style == "list":
        return f"<answer>\n- {answer}\n</answer>"
    return answer


def build_pairs(
    keys,
    prompts,
    sheets,
    *,
    style: str = "gem",
    gem_vs_deepcut: int = 4,
    gem_vs_common: int = 3,
    gem_vs_mid: int = 2,
    deepcut_vs_common: int = 2,
    seed: int = 0,
):
    rng = random.Random(seed)
    pairs = []
    counts = Counter()

    for key in keys:
        prompt = prompts[key]
        sheet = sheets[key]
        gems = sorted(a for a, (t, _) in sheet.items() if t == "krillion")
        deepcuts = sorted(a for a, (t, _) in sheet.items() if t == "deepcut")
        mids = sorted(a for a, (t, _) in sheet.items() if t in {"rare", "schooler"})
        commons = sorted(a for a, (t, _) in sheet.items() if t in {"plankton", "tooclever"})

        def add_pair(chosen, rejected, ptype):
            if normalize(chosen) == normalize(rejected):
                return
            pairs.append({
                "key": key,
                "prompt": prompt,
                "style": style,
                "chosen": format_answer(chosen, style),
                "rejected": format_answer(rejected, style),
                "chosen_raw": chosen,
                "rejected_raw": rejected,
                "pair_type": ptype,
                "sheet_size": len(sheet),
            })
            counts[ptype] += 1

        for g in gems:
            for d in rng.sample(deepcuts, min(gem_vs_deepcut, len(deepcuts))):
                add_pair(g, d, "gem_vs_deepcut")
            for c in rng.sample(commons, min(gem_vs_common, len(commons))):
                add_pair(g, c, "gem_vs_common")
            for m in rng.sample(mids, min(gem_vs_mid, len(mids))):
                add_pair(g, m, "gem_vs_mid")

        if deepcut_vs_common > 0 and deepcuts and commons:
            n_dc = min(deepcut_vs_common, len(deepcuts), len(commons))
            for d, c in zip(rng.sample(deepcuts, n_dc), rng.sample(commons, n_dc), strict=True):
                add_pair(d, c, "deepcut_vs_common")

    rng.shuffle(pairs)
    return pairs, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/dpo_gem_pairs.jsonl")
    ap.add_argument("--style", default="gem", choices=["gem", "obscure", "list", "plain"])
    ap.add_argument("--gem-vs-deepcut", type=int, default=4)
    ap.add_argument("--gem-vs-common", type=int, default=3)
    ap.add_argument("--gem-vs-mid", type=int, default=2)
    ap.add_argument("--deepcut-vs-common", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    keys, prompts, sheets = load_clean_train_sheets()
    pairs, counts = build_pairs(
        keys,
        prompts,
        sheets,
        style=args.style,
        gem_vs_deepcut=args.gem_vs_deepcut,
        gem_vs_common=args.gem_vs_common,
        gem_vs_mid=args.gem_vs_mid,
        deepcut_vs_common=args.deepcut_vs_common,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")

    summary = {
        "output": str(args.output),
        "clean_train_prompts": len(keys),
        "total_pairs": len(pairs),
        "pair_types": dict(counts),
        "style": args.style,
        "seed": args.seed,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
