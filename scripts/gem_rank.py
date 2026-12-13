"""Dev/val gem-rank likelihood probe across models and adapters. Lower percentile is better."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krillion.data import RAW, ROOT, load_splits
from krillion.generation import prompt_ids
from scripts.dev_control import load_dev

DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"


def load_split(split: str, limit: int | None, seed: int):
    if split == "dev":
        return load_dev(limit, seed)
    if split != "val":
        raise ValueError("gem_rank supports only dev and val")
    keys = load_splits()["val"]
    if limit:
        keys = random.Random(seed).sample(keys, limit)
    sheets = {k: {} for k in keys}
    prompts = {}
    with gzip.open(RAW, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            k = f"{row['game_id']}#{row['round']}"
            if row["mode"] != "daily" or k not in sheets:
                continue
            if row.get("source") == "popularity":
                raise ValueError("Unexpected popularity source in editorial split")
            prompts[k] = row["prompt"]
            sheets[k][row["answer"]] = (row["tier"], row["score"])
    return keys, [prompts[k] for k in keys], sheets


def answer_format(style: str) -> str:
    if style == "list":
        return "<answer>\n- {answer}\n"
    return "{answer}"


def rank_metrics(gems, others, sheet_size, prefix=""):
    if not gems or not others or not np.isfinite(gems + others).all():
        raise ValueError("Require finite gem and comparison scores")
    best = max(gems)
    p = sum((v > best) + 0.5 * (v == best) for v in others) / len(others)
    rank = 1 + p * (sheet_size - len(gems))
    return {
        f"{prefix}percentile": float(p),
        f"{prefix}mrr": float(1.0 / rank),
        f"{prefix}recall@10": int(rank <= 10),
        f"{prefix}recall@100": int(rank <= 100),
    }


def summarize(rows, reference=None):
    ids = list(rows)
    if reference is not None and set(reference.keys()) != set(rows.keys()):
        raise ValueError("Different prompts")
    idx = np.random.default_rng(0).integers(len(ids), size=(5000, len(ids)))
    result = {}
    for metric in rows[ids[0]]:
        reduce = np.median if metric.endswith("percentile") else np.mean

        def stats(data):
            v = np.array([data[k][metric] for k in ids], dtype=np.float64)
            return np.r_[reduce(v), reduce(v[idx], axis=1)]

        values = stats(rows)
        if reference is not None:
            values = values - stats(reference)
        result[metric] = [float(values[0]), *np.quantile(values[1:], [0.025, 0.975]).tolist()]
    return result


def _cache_kv(layer):
    if hasattr(layer, "keys_and_values"):
        return layer.keys_and_values()
    return layer.state


def scores(
    model,
    tokenizer,
    prompt: str,
    answers: list[str],
    *,
    style: str = "list",
    thinking: bool = False,
    batch_size: int = 64,
    verify: bool = False,
) -> tuple[list[float], list[float]]:
    """Return (raw_total_logprobs, length_normalized_logprobs) for each answer."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    prefix = prompt_ids(tokenizer, prompt, style, thinking=thinking)
    if not isinstance(prefix, list):
        prefix = list(prefix["input_ids"] if hasattr(prefix, "__getitem__") and not isinstance(prefix, tuple) else prefix)
    fmt = answer_format(style)
    eos = tokenizer.eos_token_id
    tokens = []
    for a in answers:
        toks = tokenizer.encode(fmt.format(answer=a), add_special_tokens=False)
        if style != "list" and eos is not None:
            toks = toks + [eos]
        if not toks:
            toks = [eos if eos is not None else 0]
        tokens.append(toks)

    cache = make_prompt_cache(model)
    model(mx.array([prefix[:-1]]), cache=cache)
    mx.eval([v for layer in cache for v in _cache_kv(layer)])

    def total(logits, targets, lengths):
        logits = logits.astype(mx.float32)
        taken = mx.take_along_axis(logits, targets[..., None], axis=-1).squeeze(-1)
        mask = mx.arange(targets.shape[1]) < mx.array(lengths)[:, None]
        return mx.where(mask, taken - mx.logsumexp(logits, axis=-1), 0.0).sum(axis=1)

    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    raw_out = [0.0] * len(tokens)
    norm_out = [0.0] * len(tokens)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        lengths = [len(tokens[i]) for i in ids]
        n = lengths[-1]
        x = mx.array([[prefix[-1]] + tokens[i] + [0] * (n - len(tokens[i])) for i in ids])
        batch = make_prompt_cache(model)
        for src, dst in zip(cache, batch, strict=True):
            dst.update_and_fetch(
                *(mx.broadcast_to(v, (len(ids), *v.shape[1:])) for v in _cache_kv(src))
            )
        logits = model(x[:, :-1], cache=batch)
        vals = total(logits, x[:, 1:], lengths).tolist()
        for i, value in zip(ids, vals, strict=True):
            raw_out[i] = float(value)
            norm_out[i] = float(value) / max(1, len(tokens[i]))
        mx.clear_cache()

    if verify:
        for i in {0, order[-1]}:
            logits = model(mx.array([prefix + tokens[i][:-1]]))[:, len(prefix) - 1:]
            direct = total(logits, mx.array([tokens[i]]), [len(tokens[i])]).item()
            per_tok_err = abs(raw_out[i] - direct) / max(1, len(tokens[i]))
            if per_tok_err > 0.15:
                raise ValueError(
                    f"Cached score discrepancy {raw_out[i] - direct:.4f} "
                    f"({per_tok_err:.4f}/tok over {len(tokens[i])} toks)"
                )
    return raw_out, norm_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--split", default="dev", choices=["dev", "val"])
    parser.add_argument("--style", default="list", choices=["list", "gem", "obscure", "plain"])
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--cap", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--against")
    args = parser.parse_args()

    if not args.name.replace("_", "").isalnum():
        raise SystemExit("Run name must be alphanumeric/underscore")
    path = ROOT / "results" / f"{args.name}.summary.json"
    if path.exists():
        raise SystemExit(f"Choose a fresh run name ({path} exists)")

    ref = None
    if args.against:
        ref = json.loads((ROOT / "results" / f"{args.against}.summary.json").read_text())
        if ref.get("split") != args.split:
            raise SystemExit("Incompatible split for --against")

    keys, prompts, sheets = load_split(args.split, args.limit, args.seed)
    if ref and set(ref["by_prompt"].keys()) != set(keys):
        raise SystemExit("Different prompt keys for --against")

    from mlx_lm import load

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    start = time.monotonic()
    rows = {}
    counts = []
    for idx_p, (k, prompt) in enumerate(zip(keys, prompts, strict=True), 1):
        sheet = sheets[k]
        gems = sorted(a for a in sheet if sheet[a][0] == "krillion")
        others = sorted(set(sheet) - set(gems))
        sample = random.Random(f"{args.seed}/{k}").sample(others, min(args.cap, len(others)))
        raw_s, norm_s = scores(
            model,
            tokenizer,
            prompt,
            gems + sample,
            style=args.style,
            thinking=args.thinking,
            batch_size=args.batch_size,
            verify=(args.verify or (bool(args.limit) and idx_p == 1)),
        )
        m = rank_metrics(raw_s[:len(gems)], raw_s[len(gems):], len(sheet))
        m.update(rank_metrics(norm_s[:len(gems)], norm_s[len(gems):], len(sheet), prefix="norm_"))
        rows[k] = m
        counts.append((len(gems), len(sample)))
        if args.limit or idx_p % 10 == 0 or idx_p == len(keys):
            print(f"[{idx_p}/{len(keys)}] {time.monotonic() - start:.1f}s", flush=True)

    run = {
        "name": args.name,
        "kind": "gem_rank",
        "split": args.split,
        "base_model": args.model,
        "adapter": args.adapter,
        "style": args.style,
        "format": answer_format(args.style),
        "thinking": args.thinking,
        "cap": args.cap,
        "seed": args.seed,
        "prompts": len(rows),
        "gems": sum(g for g, _ in counts),
        "distractors": sum(n for _, n in counts),
        "metrics": summarize(rows),
        "seconds": round(time.monotonic() - start, 2),
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    if args.adapter:
        with (ROOT / args.adapter / "adapters.safetensors").open("rb") as stream:
            run["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if ref:
        common = [k for k in rows[keys[0]] if k in ref["by_prompt"][keys[0]]]
        run["against"] = args.against
        run["paired_delta"] = summarize(
            {k: {m: rows[k][m] for m in common} for k in keys},
            {k: {m: ref["by_prompt"][k][m] for m in common} for k in keys},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(dict(run, by_prompt=rows), stream, indent=2)
    with (path.parent / "LEDGER.jsonl").open("a") as stream:
        stream.write(json.dumps(run) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
