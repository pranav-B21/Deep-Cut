"""Length-controlled gem rank (`gem_rank_lm`), per-candidate score dumps and a prompt-shuffle control.

Same candidate sets, prompt formatting and scoring as `scripts/gem_rank.py` (imported, not copied). Adds:

- `--save-scores`: results/NAME.scores.jsonl, one line per prompt with key, n_gems, sheet_size, scored_with
  (the prompt key whose text was scored) and arrays in gems-then-sample order: is_gem, char_len,
  n_tokens (scored tokens incl. EOS, as used for normalization), logprob, norm_logprob. No answer text.
- `--shuffle-prompts`: score each prompt's candidates under another prompt's text (fixed derangement,
  `--shuffle-seed`, default 0). Candidates and keys stay the same.
- `gem_rank_lm`: per prompt, min over gems of the share of length-band distractors scored above the gem
  (ties count half). Char band: |chars(d) - chars(g)| <= 2; if fewer than 32 qualify, the 32 nearest by
  char length (ties broken by sample order). `gem_rank_lm_tok`: same with an exact token-count band.
  `norm_*` variants use the per-token score. Median and mean over prompts with bootstrap CIs.
- `--against OTHER`: paired deltas (this - OTHER) from OTHER's scores file (falls back to OTHER's summary
  for the standard gem_rank metrics only if it has no scores file).
- `--compare A B [C D]`: no model; paired A - B (or difference in differences (A - B) - (C - D)) from saved
  scores files. Lower percentile is better, so a negative delta means A ranks gems higher.
- `--dry-run`: no model; builds candidate sets, bands and the derangement and prints counts.
"""

import argparse
import datetime as dt
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krillion.data import ROOT
from krillion.match import normalize
from scripts.gem_rank import DEFAULT_MODEL, answer_format, load_split, rank_metrics, scores, summarize

BAND_CHARS = 2
MIN_BAND = 32
N_BOOT = 5000
RANK_METRICS = [
    "percentile", "mrr", "recall@10", "recall@100",
    "norm_percentile", "norm_mrr", "norm_recall@10", "norm_recall@100",
]
LM_METRICS = ["gem_rank_lm", "gem_rank_lm_tok", "norm_gem_rank_lm", "norm_gem_rank_lm_tok"]
ARRAYS = ["is_gem", "char_len", "n_tokens", "logprob", "norm_logprob"]


def candidates(sheet: dict, key: str, cap: int, seed: int) -> tuple[list[str], list[str]]:
    """Gems and the fixed-seed distractor sample, exactly as gem_rank.main builds them."""
    gems = sorted(a for a in sheet if sheet[a][0] == "krillion")
    others = sorted(set(sheet) - set(gems))
    sample = random.Random(f"{seed}/{key}").sample(others, min(cap, len(others)))
    return gems, sample


def derangement(keys, seed: int = 0, texts: dict | None = None) -> dict:
    """Map each key to a different key (one Sattolo cycle over sorted keys, deterministic in seed).

    With `texts`, also reject mappings that pair two prompts whose normalized text is identical.
    """
    order = sorted(keys)
    if len(order) < 2:
        raise ValueError("A derangement needs at least 2 prompts")
    rng = random.Random(seed)
    for _ in range(1000):
        perm = order[:]
        for i in range(len(perm) - 1, 0, -1):
            j = rng.randrange(i)
            perm[i], perm[j] = perm[j], perm[i]
        mapping = dict(zip(order, perm, strict=True))
        if texts is None or all(normalize(texts[k]) != normalize(texts[v]) for k, v in mapping.items()):
            return mapping
    raise ValueError("No derangement avoids identical prompt texts")


def band(values, target, width: int = BAND_CHARS, min_size: int = MIN_BAND) -> np.ndarray:
    """Indices of distractors within `width` of target; else the `min_size` nearest (stable by index)."""
    values = np.asarray(values, dtype=np.float64)
    dist = np.abs(values - target)
    inside = np.flatnonzero(dist <= width)
    if len(inside) >= min_size or len(inside) == len(values):
        return inside
    return np.sort(np.argsort(dist, kind="stable")[:min(min_size, len(values))])


def band_percentile(gem_score: float, others) -> float:
    """Share of `others` scored above the gem, ties counted half."""
    others = np.asarray(others, dtype=np.float64)
    if not len(others):
        raise ValueError("Empty band")
    return float(((others > gem_score).sum() + 0.5 * (others == gem_score).sum()) / len(others))


def lm_metrics(rec: dict) -> tuple[dict, dict]:
    """Per-prompt gem_rank_lm values (min over gems) and band info for the best gem of each variant."""
    is_gem = np.asarray(rec["is_gem"], dtype=bool)
    if not is_gem.any() or is_gem.all():
        raise ValueError(f"{rec['key']}: need gems and distractors")
    out, info = {}, {}
    for bname, lengths, width in (("", rec["char_len"], BAND_CHARS), ("_tok", rec.get("n_tokens"), 0)):
        if lengths is None:
            continue
        lengths = np.asarray(lengths, dtype=np.float64)
        d_len = lengths[~is_gem]
        for sname, field in (("", "logprob"), ("norm_", "norm_logprob")):
            s = np.asarray(rec[field], dtype=np.float64)
            if not np.isfinite(s).all():
                raise ValueError(f"{rec['key']}: non-finite scores")
            d_s = s[~is_gem]
            best = None
            for g_len, g_s in zip(lengths[is_gem], s[is_gem], strict=True):
                idx = band(d_len, g_len, width)
                p = band_percentile(g_s, d_s[idx])
                if best is None or p < best[0]:
                    best = (p, len(idx), bool(np.abs(d_len[idx] - g_len).max() > width))
            name = f"{sname}gem_rank_lm{bname}"
            out[name] = best[0]
            info[name] = {"band": best[1], "fallback": best[2]}
    return out, info


def prompt_metrics(rec: dict) -> tuple[dict, dict]:
    """Standard gem_rank metrics plus gem_rank_lm for one scores record."""
    is_gem = np.asarray(rec["is_gem"], dtype=bool)
    if int(is_gem.sum()) != rec["n_gems"] or not is_gem[:rec["n_gems"]].all():
        raise ValueError(f"{rec['key']}: is_gem must mark the first n_gems entries")
    raw = np.asarray(rec["logprob"], dtype=np.float64)
    norm = np.asarray(rec["norm_logprob"], dtype=np.float64)
    m = rank_metrics(raw[is_gem].tolist(), raw[~is_gem].tolist(), rec["sheet_size"])
    m.update(rank_metrics(norm[is_gem].tolist(), norm[~is_gem].tolist(), rec["sheet_size"], prefix="norm_"))
    lm, info = lm_metrics(rec)
    m.update(lm)
    return m, info


def contrast(runs: list[dict], weights: list[float], metrics, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Bootstrap over prompts of sum_i w_i * stat(run_i), for stat in (median, mean); paired across runs.

    One run with weight 1 describes it; [1, -1] is a paired delta; [1, -1, -1, 1] a difference in differences.
    Resampling matches gem_rank.summarize (rng seed 0, prompts in the first run's order).
    """
    ids = list(runs[0])
    if any(set(r) != set(ids) for r in runs[1:]):
        raise ValueError("Different prompts")
    idx = np.random.default_rng(seed).integers(len(ids), size=(n_boot, len(ids)))
    out = {}
    for metric in metrics:
        out[metric] = {}
        for name, reduce in (("median", np.median), ("mean", np.mean)):
            total = np.zeros(n_boot + 1)
            for rows, w in zip(runs, weights, strict=True):
                v = np.array([rows[k][metric] for k in ids], dtype=np.float64)
                total += w * np.r_[reduce(v), reduce(v[idx], axis=1)]
            out[metric][name] = [float(total[0]), *np.quantile(total[1:], [0.025, 0.975]).tolist()]
    return out


def band_stats(info: dict) -> dict:
    out = {}
    for metric in LM_METRICS:
        sizes = [v[metric]["band"] for v in info.values() if metric in v]
        if sizes:
            out[metric] = {
                "median_band": float(np.median(sizes)),
                "p10_band": float(np.quantile(sizes, 0.1)),
                "fallback_prompts": sum(v[metric]["fallback"] for v in info.values() if metric in v),
            }
    return out


def token_counts(tokenizer, answers, style: str) -> list[int]:
    """Number of scored target tokens per answer, mirroring gem_rank.scores (format, +EOS unless list)."""
    fmt = answer_format(style)
    eos = tokenizer.eos_token_id
    out = []
    for a in answers:
        n = len(tokenizer.encode(fmt.format(answer=a), add_special_tokens=False))
        if style != "list" and eos is not None:
            n += 1
        out.append(max(1, n))
    return out


def scores_path(name: str) -> Path:
    return ROOT / "results" / f"{name}.scores.jsonl"


def load_scores(name: str) -> dict:
    with scores_path(name).open() as stream:
        recs = [json.loads(line) for line in stream if line.strip()]
    return {r["key"]: r for r in recs}


def load_summary(name: str) -> dict | None:
    path = ROOT / "results" / f"{name}.summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def check_compatible(names: list[str], recs: list[dict]):
    """Same split/cap/seed (when summaries exist) and identical candidate sets in every run."""
    metas = [load_summary(n) for n in names]
    for field in ("split", "cap", "seed"):
        vals = {m[field] for m in metas if m is not None}
        if len(vals) > 1:
            raise SystemExit(f"Incompatible {field} across {names}: {vals}")
    for name, other in zip(names[1:], recs[1:], strict=True):
        same_candidates(recs[0], other, name)


def same_candidates(recs: dict, other: dict, name: str):
    if set(other) != set(recs):
        raise SystemExit(f"Different prompt keys in {name}")
    for k in recs:
        for field in ("n_gems", "sheet_size", "is_gem", "char_len"):
            if recs[k][field] != other[k][field]:
                raise SystemExit(f"Different candidate sets in {name} at {k} ({field})")


def rows_from_scores(recs: dict) -> dict:
    return {k: prompt_metrics(r)[0] for k, r in recs.items()}


def compare(names: list[str], out_name: str | None):
    if len(names) not in (2, 4):
        raise SystemExit("--compare takes 2 names (A - B) or 4 ((A - B) - (C - D))")
    recs = [load_scores(n) for n in names]
    check_compatible(names, recs)
    rows = [rows_from_scores(r) for r in recs]
    weights = [1, -1] if len(names) == 2 else [1, -1, -1, 1]
    metrics = [m for m in RANK_METRICS + LM_METRICS if all(m in r[next(iter(r))] for r in rows)]
    result = {
        "kind": "gem_rank_lm_compare",
        "runs": names,
        "weights": weights,
        "contrast": "A - B" if len(names) == 2 else "(A - B) - (C - D)",
        "prompts": len(rows[0]),
        "by_run": {n: contrast([r], [1], metrics) for n, r in zip(names, rows, strict=True)},
        "delta": contrast(rows, weights, metrics),
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git_commit(),
    }
    if out_name:
        path = ROOT / "results" / f"{out_name}.summary.json"
        with path.open("x") as stream:
            json.dump(dict(result, name=out_name), stream, indent=2)
    print(json.dumps(result, indent=2))


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def dry_run(keys, texts, sheets, donor, args):
    n_gems = n_dist = 0
    info = {}
    for k in keys:
        gems, sample = candidates(sheets[k], k, args.cap, args.seed)
        n_gems += len(gems)
        n_dist += len(sample)
        d_len = np.array([len(a) for a in sample])
        sizes = [band(d_len, len(g)) for g in gems]
        info[k] = {
            "gems": len(gems),
            "distractors": len(sample),
            "char_band": [len(s) for s in sizes],
            "fallback": [bool(np.abs(d_len[s] - len(g)).max() > BAND_CHARS) for s, g in zip(sizes, gems)],
            "scored_with": donor[k],
            "same_text": texts[k] == texts[donor[k]],
        }
    bands = [min(v["char_band"]) for v in info.values()]
    print(json.dumps({
        "prompts": len(keys),
        "gems": n_gems,
        "distractors": n_dist,
        "min_char_band_median": float(np.median(bands)),
        "prompts_with_fallback": sum(any(v["fallback"]) for v in info.values()),
        "shuffled": args.shuffle_prompts,
        "by_prompt": info if args.limit else None,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name")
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
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--shuffle-prompts", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="no model: print candidate and band counts")
    parser.add_argument("--compare", nargs="+", metavar="NAME", help="no model: paired deltas from scores files")
    args = parser.parse_args()

    if args.name and not args.name.replace("_", "").isalnum():
        raise SystemExit("Run name must be alphanumeric/underscore")
    if args.compare:
        compare(args.compare, args.name)
        return

    keys, prompts, sheets = load_split(args.split, args.limit, args.seed)
    texts = dict(zip(keys, prompts, strict=True))
    donor = derangement(keys, args.shuffle_seed, texts) if args.shuffle_prompts else {k: k for k in keys}
    if args.dry_run:
        dry_run(keys, texts, sheets, donor, args)
        return

    if not args.name:
        raise SystemExit("--name is required")
    path = ROOT / "results" / f"{args.name}.summary.json"
    spath = scores_path(args.name)
    if path.exists() or spath.exists():
        raise SystemExit(f"Choose a fresh run name ({args.name} exists)")

    ref_rows = ref_recs = ref_summary = None
    if args.against:
        ref_summary = load_summary(args.against)
        if ref_summary and ref_summary.get("split") != args.split:
            raise SystemExit("Incompatible split for --against")
        if scores_path(args.against).exists():
            ref_recs = load_scores(args.against)
            if set(ref_recs) != set(keys):
                raise SystemExit("Different prompt keys for --against")
            ref_rows = rows_from_scores(ref_recs)
        elif ref_summary is None:
            raise SystemExit(f"No scores or summary for {args.against}")
        elif set(ref_summary["by_prompt"]) != set(keys):
            raise SystemExit("Different prompt keys for --against")

    from mlx_lm import load

    adapter = args.adapter
    if adapter and not Path(adapter).is_absolute() and (ROOT / adapter).exists():
        adapter = str(ROOT / adapter)
    model, tokenizer = load(args.model, adapter_path=adapter)
    start = time.monotonic()
    rows, info, counts, recs = {}, {}, [], {}
    stream = spath.open("x") if args.save_scores else None
    try:
        for idx_p, k in enumerate(keys, 1):
            sheet = sheets[k]
            gems, sample = candidates(sheet, k, args.cap, args.seed)
            answers = gems + sample
            raw_s, norm_s = scores(
                model,
                tokenizer,
                texts[donor[k]],
                answers,
                style=args.style,
                thinking=args.thinking,
                batch_size=args.batch_size,
                verify=(args.verify or (bool(args.limit) and idx_p == 1)),
            )
            n_tok = token_counts(tokenizer, answers, args.style)
            for r, n, t in zip(raw_s, norm_s, n_tok, strict=True):
                if n != 0 and abs(r / n - t) > 1e-6 * t:
                    raise ValueError(f"{k}: token count {t} disagrees with scoring ({r / n:.4f})")
            rec = {
                "key": k,
                "scored_with": donor[k],
                "n_gems": len(gems),
                "sheet_size": len(sheet),
                "is_gem": [1] * len(gems) + [0] * len(sample),
                "char_len": [len(a) for a in answers],
                "n_tokens": n_tok,
                "logprob": raw_s,
                "norm_logprob": norm_s,
            }
            rows[k], info[k] = prompt_metrics(rec)
            recs[k] = rec
            counts.append((len(gems), len(sample)))
            if stream:
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
            if args.limit or idx_p % 10 == 0 or idx_p == len(keys):
                print(f"[{idx_p}/{len(keys)}] {time.monotonic() - start:.1f}s", flush=True)
    finally:
        if stream:
            stream.close()

    run = {
        "name": args.name,
        "kind": "gem_rank_lm",
        "split": args.split,
        "base_model": args.model,
        "adapter": args.adapter,
        "style": args.style,
        "format": answer_format(args.style),
        "thinking": args.thinking,
        "cap": args.cap,
        "seed": args.seed,
        "shuffle_prompts": args.shuffle_prompts,
        "shuffle_seed": args.shuffle_seed if args.shuffle_prompts else None,
        "band": {"chars": BAND_CHARS, "min_size": MIN_BAND, "best_gem": "min over gems"},
        "prompts": len(rows),
        "gems": sum(g for g, _ in counts),
        "distractors": sum(n for _, n in counts),
        "metrics": summarize({k: {m: rows[k][m] for m in RANK_METRICS} for k in keys}),
        "lm_metrics": contrast([rows], [1], LM_METRICS),
        "band_stats": band_stats(info),
        "scores_file": spath.name if args.save_scores else None,
        "seconds": round(time.monotonic() - start, 2),
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if adapter:
        with (Path(adapter) / "adapters.safetensors").open("rb") as f:
            run["adapter_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if args.against:
        run["against"] = args.against
        if ref_rows is not None:
            same_candidates(recs, ref_recs, args.against)
            run["paired_delta"] = summarize(
                {k: {m: rows[k][m] for m in RANK_METRICS} for k in keys},
                {k: {m: ref_rows[k][m] for m in RANK_METRICS} for k in keys},
            )
            run["lm_paired_delta"] = contrast([rows, ref_rows], [1, -1], LM_METRICS)
        else:
            common = [m for m in RANK_METRICS if m in ref_summary["by_prompt"][keys[0]]]
            run["paired_delta"] = summarize(
                {k: {m: rows[k][m] for m in common} for k in keys},
                {k: {m: ref_summary["by_prompt"][k][m] for m in common} for k in keys},
            )
    extra = {"scored_with": donor} if args.shuffle_prompts else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(dict(run, **extra, by_prompt=rows, band_by_prompt=info), f, indent=2)
    with (path.parent / "LEDGER.jsonl").open("a") as f:
        f.write(json.dumps(run) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
