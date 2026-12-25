"""Build the clean 7B list-RFT control: the champion's lists restricted to the 657 dev-train prompts.

A seeded slice of dev-train prompts is held out as the loss-monitoring file, so no dev, val or test
prompt is seen in training or in checkpoint monitoring.
"""

import argparse
import gzip
import json
import random
from pathlib import Path

from krillion.data import RAW, ROOT
from scripts.audit_training import audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT / "data/sft/q7b4_rft_obscure_list/train.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/rft_clean657")
    ap.add_argument("--monitor", type=int, default=24, help="dev-train lists held out for loss monitoring")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("output directory already exists")

    split = json.loads((ROOT / "data/dev.json").read_text())
    with gzip.open(RAW, "rt") as rows, args.source.open() as source:
        counts, clean = audit(rows, source, split)
    if counts.get("ambiguous_or_missing"):
        raise SystemExit(f"unmapped rows, review before training: {counts}")
    rng = random.Random(args.seed)
    rng.shuffle(clean)
    monitor, train = clean[:args.monitor], clean[args.monitor:]

    args.output.mkdir(parents=True)
    (args.output / "train.jsonl").write_text("".join(train))
    (args.output / "valid.jsonl").write_text("".join(monitor))
    print(json.dumps({"audit": counts, "train_lists": len(train), "monitor_lists": len(monitor)}))


if __name__ == "__main__":
    main()
