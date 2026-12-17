"""Build sft_high (or sft_all) from the 657 dev-train prompts only, for size comparisons on dev.

Same sampling as scripts/prepare.py (48 answers per prompt, seed 0), but training keys come from
data/dev.json["train"] and the loss-monitoring file uses dev prompts, so val and test are never read.
"""

import argparse
import json
import random

from krillion.data import HIGH_TIERS, ROOT, load_sheets

from prepare import SFT, examples, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["sft_high", "sft_all"], default="sft_high")
    ap.add_argument("--per-prompt", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = json.loads((ROOT / "data" / "dev.json").read_text())
    if set(dev["train"]) & set(dev["dev"]):
        raise ValueError("dev train and dev keys overlap")
    sheets = load_sheets()
    tiers = HIGH_TIERS if args.variant == "sft_high" else None
    rng = random.Random(args.seed)
    train, counts = examples(sheets, dev["train"], args.per_prompt, tiers, rng)
    valid, _ = examples(sheets, dev["dev"], 8, tiers, rng)
    out = SFT / f"{args.variant}_dev657"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "valid.jsonl", valid)
    print(f"{out.name}: {len(train)} train from {len(dev['train'])} prompts / {len(valid)} valid, tiers {dict(counts)}")


if __name__ == "__main__":
    main()
