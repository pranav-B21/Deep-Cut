"""Sample a model's own list answers on the dev-train prompts and save every answer with its match and tier.

The pool feeds Wave 2 data builders (Deep-Cut-first RFT and DPO pairs). It is training data only: the prompts are
the 657 dev-train prompts (data/dev.json "train"), never dev, val or test. Output is gitignored (data/sft/).
"""

import argparse
import gzip
import json
import time

from krillion.data import RAW, ROOT
from krillion.generation import generate
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list


def load_train(limit=None, only=None):
    keys = json.loads((ROOT / "data/dev.json").read_text())["train"]
    if only is not None:
        if not set(only) <= set(keys):
            raise ValueError("Keys outside dev-train")
        keys = [k for k in keys if k in set(only)]
    keys = keys[:limit] if limit else keys
    wanted = set(keys)
    sheets, prompts = {k: {} for k in keys}, {}
    with gzip.open(RAW, "rt") as rows:
        for line in rows:
            r = json.loads(line)
            key = f"{r['game_id']}#{r['round']}"
            if r["mode"] == "daily" and key in wanted:
                prompts[key] = r["prompt"]
                sheets[key][r["answer"]] = (r["tier"], r["score"])
    return keys, prompts, sheets


def label(matcher, text):
    out = {"text": text}
    for mode in ("strict", "semi_strict"):
        hit = matcher.lookup(text, mode=mode)
        out[mode] = None if hit is None else {"answer": hit[0], "tier": hit[1], "score": hit[2]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--adapter")
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-guesses", type=int, default=5, help="list size asked for")
    ap.add_argument("--keys-file", help="JSON list of dev-train keys to sample (default: all)")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--prompt-batch", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_path = ROOT / args.output
    done = set()
    if out_path.exists():  # resume
        done = {json.loads(line)["key"] for line in out_path.open()}

    import mlx.core as mx
    from mlx_lm import load

    mx.random.seed(args.seed)
    keys, prompts, sheets = load_train(
        args.limit, json.loads((ROOT / args.keys_file).read_text()) if args.keys_file else None)
    todo = [k for k in keys if k not in done]
    model, tok = load(args.model, adapter_path=args.adapter)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with out_path.open("a") as out:
        for i in range(0, len(todo), args.prompt_batch):
            batch = todo[i:i + args.prompt_batch]
            samples = generate(model, tok, [prompts[k] for k in batch], "list", args.samples, args.temp,
                               args.max_tokens, max_guesses=args.max_guesses)
            for key, group in zip(batch, samples):
                matcher = SheetMatcher(sheets[key])
                completions = [{"raw": text, "answers": [label(matcher, a) for a in parse_final_list(text)]}
                               for text, _ in group]
                out.write(json.dumps({"key": key, "prompt": prompts[key], "sheet_size": len(sheets[key]),
                                      "model": args.model, "adapter": args.adapter, "temp": args.temp,
                                      "max_guesses": args.max_guesses,
                                      "completions": completions}) + "\n")
            out.flush()
            print(f"[{i + len(batch)}/{len(todo)}] {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
