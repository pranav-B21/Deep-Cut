"""Draw a fixed pool for each eligible prompt, without using answer labels to generate it."""
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime

from krillion.data import ROOT
from krillion.generation import generate
from krillion.match import SheetMatcher
from scripts.dev_control import extract_first_guess, load_dev
from scripts.prepare_dpo import load_clean_train_sheets

MODEL = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
ADAPTER = ROOT / "adapters/dpo_q30b_gem_v1"
DRAWS = 32


def training_data():
    keys, prompts, sheets = load_clean_train_sheets()
    split = json.loads((ROOT / "data/dev.json").read_text())
    keys = [k for k in keys if len(sheets[k]) >= 1000]
    if len(keys) != 62 or not set(keys) <= set(split["train"]) or set(keys) & set(split["dev"]):
        raise ValueError("Expected 62 clean, large training sheets")
    return keys, prompts, sheets


def recall(answers, sheet, mode):
    matcher = SheetMatcher(sheet)
    return any(hit[1] == "krillion" for a in answers if (hit := matcher.lookup(a, mode=mode)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--limit", type=int, choices=[4])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--proposal", action="store_true", help="Use the supervised 1.5B warm start")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Choose an alphanumeric name")
    folder = ROOT / "results"
    path = folder / f"{args.name}.jsonl"
    report = folder / f"{args.name}.summary.json"
    if path.exists() or report.exists():
        parser.error("Choose a fresh run name")
    if args.split == "train":
        keys, prompts, sheets = training_data()
    else:
        keys, texts, sheets = load_dev(None, args.seed)
        prompts = dict(zip(keys, texts, strict=True))
    keys = keys[:args.limit]

    import mlx.core as mx
    from mlx_lm import load
    base = "Qwen/Qwen2.5-1.5B-Instruct" if args.proposal else MODEL
    adapter = ROOT / "adapters/her_proposal" if args.proposal else ADAPTER
    model, tokenizer = load(base, adapter_path=str(adapter))
    mx.random.seed(args.seed)
    start = time.monotonic()
    counts = {"strict": 0, "semi_strict": 0}
    with path.open("x") as out:
        for i, key in enumerate(keys, 1):
            batch, = generate(model, tokenizer, [prompts[key]], "gem", DRAWS, 0.7, 32,
                              logprobs=True, completion_batch_size=DRAWS)
            if len(batch) != DRAWS:
                raise RuntimeError("Incomplete candidate set")
            guesses = [extract_first_guess(text) for text, _ in batch]
            row = dict(key=key, prompt=prompts[key], answers=guesses, logp=[lp for _, lp in batch])
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            for mode in counts:
                counts[mode] += recall(guesses, sheets[key], mode)
            mx.clear_cache()
            if i % 8 == 0 or i == len(keys):
                print(i, len(keys), counts, round(time.monotonic()-start, 1), flush=True)
    with (adapter / "adapters.safetensors").open("rb") as data:
        sha = hashlib.file_digest(data, "sha256").hexdigest()
    summary = dict(name=args.name, kind="her_candidates", split=args.split, prompts=len(keys),
                   date=datetime.now().astimezone().isoformat(timespec="seconds"),
                   commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   base_model=base, adapter=str(adapter.relative_to(ROOT)), adapter_sha256=sha,
                   samples=DRAWS, seed=args.seed, style="gem", temp=0.7, top_p=0.95, max_tokens=32,
                   generation_seconds=round(time.monotonic()-start, 2), gem_prompts=counts,
                   gem_recall_at_32={k: v / len(keys) for k,v in counts.items()},
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with report.open("x") as out:
        json.dump(summary, out, indent=2)
    with (folder / "LEDGER.jsonl").open("a") as out:
        out.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
