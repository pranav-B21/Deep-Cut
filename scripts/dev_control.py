"""Compare MLX checkpoints and base models on dev or val; test only behind GOAL.md's lock (--split test)."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import random
import subprocess
import time

import numpy as np

from krillion.data import RAW, ROOT, load_splits
from krillion.generation import generate
from krillion.match import SheetMatcher
from krillion.prompts import clean_output, parse_final_list

DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# GOAL.md: test at most once per 7 days; the last test replay was Dec 12, so the M0 baseline unlocks then.
TEST_UNLOCK = dt.datetime.fromisoformat("2026-12-19T17:40:22-08:00")


def load_dev(limit, seed):
    keys = json.loads((ROOT / "data/dev.json").read_text())["dev"]
    if not set(keys) <= set(load_splits()["train"]) or len(set(keys)) != 84:
        raise ValueError("Invalid development keys")
    if limit:
        keys = random.Random(seed).sample(keys, limit)
    sheets = {key: {} for key in keys}
    prompts = {}
    with gzip.open(RAW, "rt") as rows:
        for line in rows:
            r = json.loads(line)
            key = f"{r['game_id']}#{r['round']}"
            if r["mode"] == "daily" and key in sheets:
                if r.get("source") == "popularity":
                    raise ValueError("Unexpected source")
                prompts[key] = r["prompt"]
                sheets[key][r["answer"]] = (r["tier"], r["score"])
    return keys, [prompts[k] for k in keys], sheets


def load_split(split, limit, seed):
    if split == "dev":
        return load_dev(limit, seed)
    if split not in ("val", "test"):
        raise ValueError("Unknown split")
    keys = load_splits()[split]
    if limit:
        keys = random.Random(seed).sample(keys, limit)
    sheets = {key: {} for key in keys}
    prompts = {}
    with gzip.open(RAW, "rt") as rows:
        for line in rows:
            r = json.loads(line)
            key = f"{r['game_id']}#{r['round']}"
            if r["mode"] == "daily" and key in sheets:
                if r.get("source") == "popularity":
                    raise ValueError("Unexpected source")
                prompts[key] = r["prompt"]
                sheets[key][r["answer"]] = (r["tier"], r["score"])
    return keys, [prompts[k] for k in keys], sheets


def extract_first_guess(text: str, style: str = "list") -> str:
    guesses = parse_final_list(text)
    if guesses:
        return guesses[0]
    return clean_output(text)


def score(texts, answers, *, style: str = "list"):
    matcher = SheetMatcher(answers)
    guesses = [extract_first_guess(text, style) for text in texts]
    hits = [matcher.lookup(g, mode="semi_strict") for g in guesses]
    gems = sum(hit is not None and hit[1] == "krillion" for hit in hits)
    result = {
        "gem@1": gems / len(hits),
        "valid@1": sum(bool(h) for h in hits) / len(hits),
        "deepcut+@1": sum(h is not None and h[2] >= 85 for h in hits) / len(hits),
    }
    if len(hits) == 32:
        result["gem_recall@32"] = float(gems > 0)
    return result


def summarize(rows, against=None):
    if against is not None and rows.keys() != against.keys():
        raise ValueError("Unpaired prompts")
    indices = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
    result = {}
    for field in next(iter(rows.values())):
        v = np.array([r[field] - (against[k][field] if against is not None else 0)
                      for k, r in rows.items()])
        result[field] = [float(v.mean()), *np.quantile(v[indices].mean(1), [0.025, 0.975]).tolist()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--split", default="dev", choices=["dev", "val", "test"])
    parser.add_argument("--style", default="list", choices=["list", "gem", "obscure", "plain", "pick"])
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--samples", type=int, help="Samples per prompt (default: 1 if temp==0 else 32)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-raw", action="store_true", help="Save every output to results/NAME.outputs.jsonl")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--against")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-reason", help="Required with --split test; logged in results/TEST_LEDGER.md")
    args = parser.parse_args()
    if args.split == "test":
        now = dt.datetime.now().astimezone()
        if now < TEST_UNLOCK or not args.test_reason or args.limit or args.against:
            parser.error(f"test is locked until {TEST_UNLOCK.isoformat()}, needs --test-reason, no --limit/--against")

    if not args.name.replace("_", "").isalnum() or not np.isfinite(args.temp) or args.temp < 0:
        parser.error("Invalid run name or temperature")
    path = ROOT / "results" / f"{args.name}.summary.json"
    if path.exists():
        parser.error("Choose a fresh name")

    samples = args.samples if args.samples is not None else (1 if args.temp == 0 else 32)
    keys, prompts, sheets = load_split(args.split, args.limit, args.seed)
    decoding = {
        "style": args.style,
        "temp": args.temp,
        "top_p": 0.95,
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
    }

    comparison = None
    if args.against:
        comparison = json.loads((ROOT / "results" / f"{args.against}.summary.json").read_text())
        if comparison["split"] != args.split or set(comparison["by_prompt"]) != set(keys):
            parser.error("Require a matched prompt split for --against")

    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    mx.random.seed(args.seed)
    started = time.monotonic()
    rows = {}
    all_misses = []
    raw = []
    batch_latencies = []
    size = max(1, args.batch_size // samples)
    for pos in range(0, len(keys), size):
        t0 = time.monotonic()
        outputs = generate(
            model, tokenizer, prompts[pos:pos + size], args.style, samples,
            args.temp, args.max_tokens, completion_batch_size=args.batch_size,
            thinking=args.thinking,
        )
        batch_dt = time.monotonic() - t0
        batch_latencies.append(batch_dt / max(1, len(outputs)))
        for k, p_text, batch in zip(keys[pos:pos + size], prompts[pos:pos + size], outputs, strict=True):
            if len(batch) != samples:
                raise ValueError("Incomplete generation batch")
            texts = [text for text, _ in batch]
            raw.append({"key": k, "prompt": p_text, "texts": texts})
            rows[k] = score(texts, sheets[k], style=args.style)
            matcher = SheetMatcher(sheets[k])
            for draw_i, text in enumerate(texts):
                guess = extract_first_guess(text, args.style)
                if matcher.lookup(guess, mode="semi_strict") is None:
                    all_misses.append({"key": k, "prompt": p_text, "draw": draw_i, "guess": guess, "raw": text})
        mx.clear_cache()
        done = min(pos + size, len(keys))
        if args.limit or done % 16 == 0 or done == len(keys):
            print(f"[{done}/{len(keys)}] {time.monotonic() - started:.1f}s", flush=True)

    run = {
        "name": args.name,
        "split": args.split,
        "prompts": len(rows),
        "base_model": args.model,
        "adapter": args.adapter,
        "samples": samples,
        "decoding": decoding,
        "seed": args.seed,
        "match_mode": "semi_strict",
        "generation_seconds": round(time.monotonic() - started, 2),
        "mean_prompt_seconds": round(float(np.mean(batch_latencies)), 3),
        "max_prompt_seconds": round(float(np.max(batch_latencies)), 3),
        "miss_population": len(all_misses),
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "metrics": summarize(rows),
    }
    if args.adapter:
        with (ROOT / args.adapter / "adapters.safetensors").open("rb") as stream:
            run["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if comparison:
        common = [m for m in rows[keys[0]] if m in comparison["by_prompt"][keys[0]]]
        run["against"] = args.against
        run["paired_delta"] = summarize(
            {k: {m: rows[k][m] for m in common} for k in keys},
            {k: {m: comparison["by_prompt"][k][m] for m in common} for k in keys},
        )
    if all_misses:
        sample_misses = random.Random(args.seed).sample(all_misses, min(40, len(all_misses)))
        miss_path = ROOT / "results" / f"{args.name}.misses.jsonl"
        with miss_path.open("w") as mf:
            for item in sample_misses:
                mf.write(json.dumps(item) + "\n")
        run["audit_misses_file"] = str(miss_path.relative_to(ROOT))
        run["audit_misses_count"] = len(sample_misses)

    path.parent.mkdir(parents=True, exist_ok=True)
    if args.save_raw:
        with (ROOT / "results" / f"{args.name}.outputs.jsonl").open("w") as stream:
            stream.writelines(json.dumps(r) + "\n" for r in raw)
    with path.open("x") as stream:
        json.dump(dict(run, by_prompt=rows), stream, indent=2)
    with (ROOT / "results/LEDGER.jsonl").open("a") as stream:
        stream.write(json.dumps(run) + "\n")
    if args.split == "test":
        with (ROOT / "results/TEST_LEDGER.md").open("a") as stream:
            stream.write(f"- {run['date']} · `{args.name}` · adapter `{args.adapter}` · {args.test_reason} · "
                         f"valid@1 {run['metrics']['valid@1'][0]:.4f}, deepcut+@1 {run['metrics']['deepcut+@1'][0]:.4f}, "
                         f"gem@1 {run['metrics']['gem@1'][0]:.4f}\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
