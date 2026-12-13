"""Walk-forward replay: play each day's prompts with only what was known before that day, then learn from it.

For every day D in [start, end]:
  1. Build the knowledge base from days before D (growing) and keep one frozen at `start` (frozen).
  2. For each prompt, take cached model candidates (generated once, shared by every policy) and order them:
       model      the model's own order (first appearance across sampled lists)
       consensus  most-agreed-on candidates first (no knowledge base)
       kb_frozen  expected-score ordering with the knowledge base and validity model frozen at `start`
       kb         the same with both updated after every day (the learning player)
       oracle     best valid candidate in the pool (ceiling)
  3. Score the first accepted answer within K attempts (game rule: retry until the timer runs out).
  4. Label the player's candidates against the revealed sheet and update the validity model.

Official days (to 2026-11-30) score against the game's accepted answers. Popularity days (2026-12-01 on)
only list what players submitted, so an absent answer is "unknown", not invalid; they report how rare the
player's answers were among submissions instead (see `pop_outcome`).

Warm-up: the validity model starts from `--warmup-days` days before `start`, labeled the same way.
"""

import argparse
import copy
import json
from collections import defaultdict

import numpy as np

from krillion.data import ROOT, days, daily_game, latest_snapshot, load_sheets
from krillion.knowledge import KnowledgeBase
from krillion.match import SheetMatcher
from krillion.player import ValidityModel, collect_candidates, order_by, score_candidates
from scripts.evaluate import bootstrap

POLICIES = ["model", "consensus", "kb_frozen", "kb", "oracle"]


def candidate_cache(args, sheets, keys):
    tag = f"{(args.adapter or args.model).rstrip('/').split('/')[-1]}_s{args.samples}_t{args.temp}_seed{args.seed}"
    root = ROOT / "results" / "candidates" / tag
    root.mkdir(parents=True, exist_ok=True)
    missing = [k for k in keys if not (root / f"{k}.json").exists()]
    if missing:
        import mlx.core as mx
        from mlx_lm import load

        from krillion.generation import generate

        print(f"generating candidates for {len(missing)} prompts ({tag})", flush=True)
        mx.random.seed(args.seed)
        model, tok = load(args.model, adapter_path=args.adapter)
        for i in range(0, len(missing), args.prompt_batch):
            batch = missing[i:i + args.prompt_batch]
            outs = generate(model, tok, [sheets[k].prompt for k in batch], "list", args.samples, args.temp,
                            args.max_tokens, max_guesses=5)
            for k, out in zip(batch, outs):
                (root / f"{k}.json").write_text(json.dumps([text for text, _ in out]))
            print(f"  {min(i + args.prompt_batch, len(missing))}/{len(missing)}", flush=True)
    return {k: json.loads((root / f"{k}.json").read_text()) for k in keys}, tag


def official_outcome(matcher, ordered, k, mode):
    for i, c in enumerate(ordered[:k]):
        hit = matcher.lookup(c.text, mode=mode)
        if hit:
            return {"points": hit[2], "tier": hit[1], "attempt": i + 1}
    return {"points": 0, "tier": None, "attempt": None}


def pop_outcome(sheet, matcher, ordered, k, mode):
    """First answer within k that players also submitted; absent answers count as unknown, not wrong."""
    total = sum(sheet.counts.values())
    for i, c in enumerate(ordered[:k]):
        hit = matcher.lookup(c.text, mode=mode)
        if hit:
            count = sheet.counts.get(hit[0], 0)
            return {"points": hit[2], "tier": hit[1], "attempt": i + 1, "found": True,
                    "count": count, "share": count / total if total else None}
    return {"points": 0, "tier": None, "attempt": None, "found": False, "count": None, "share": None}


def labels(sheet, matcher, cands, mode):
    """(candidate, points it would have scored) against a revealed sheet; 0 = not accepted."""
    out = []
    for c in cands:
        hit = matcher.lookup(c.text, mode=mode)
        out.append((c, hit[2] if hit else 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--warmup-days", type=int, default=7)
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--adapter", default="adapters/q7b4_rft_list_it100")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--prompt-batch", type=int, default=16)
    ap.add_argument("--attempts", default="1,3,5")
    ap.add_argument("--match-mode", default="semi_strict", choices=["strict", "semi_strict", "fuzzy"])
    ap.add_argument("--related-min-sim", type=float, default=0.35, help="prompt-text retrieval threshold")
    ap.add_argument("--answer-min-share", type=float, default=0.2, help="answer-overlap retrieval; >1 disables")
    ap.add_argument("--infer-category", action="store_true", help="don't use the dataset's category label")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ks = [int(x) for x in args.attempts.split(",")]
    out_rows = ROOT / "results" / f"{args.name}.replay.jsonl"
    out_sum = ROOT / "results" / f"{args.name}.replay_summary.json"
    if out_rows.exists() or out_sum.exists():
        ap.error("run name already exists")

    sheets = load_sheets(latest_snapshot(), sources=("official", "popularity"))
    all_days = days(sheets)
    targets = [d for d in all_days if args.start <= d <= args.end]
    warm = [d for d in all_days if d < args.start][-args.warmup_days:]
    keys = [s.key for d in warm + targets for s in daily_game(sheets, d)]
    completions, tag = candidate_cache(args, sheets, keys)

    kb_opts = {"related_min_sim": args.related_min_sim, "answer_min_share": args.answer_min_share}

    def category(kb, s):
        return kb.infer_category(s.prompt) if args.infer_category else s.category

    # Warm-up: label earlier days to initialize the validity model.
    validity = ValidityModel()
    for d in warm:
        kb = KnowledgeBase(sheets, d, **kb_opts)
        for s in daily_game(sheets, d):
            cands = collect_candidates(completions[s.key])
            score_candidates(kb, validity, s.prompt, category(kb, s), cands)
            validity.update(labels(s, SheetMatcher(s.answers), cands, args.match_mode))
    frozen_kb, frozen_validity = KnowledgeBase(sheets, args.start, **kb_opts), validity.copy()

    rows = []
    with out_rows.open("x") as f:
        for d in targets:
            kb = KnowledgeBase(sheets, d, **kb_opts)
            day_labels = []
            for s in daily_game(sheets, d):
                matcher = SheetMatcher(s.answers)
                base = collect_candidates(completions[s.key])
                grow, froz = copy.deepcopy(base), copy.deepcopy(base)
                score_candidates(kb, validity, s.prompt, category(kb, s), grow)
                score_candidates(frozen_kb, frozen_validity, s.prompt, category(frozen_kb, s), froz)
                valid = [c for c in grow if matcher.lookup(c.text, mode=args.match_mode)]
                valid.sort(key=lambda c: -matcher.lookup(c.text, mode=args.match_mode)[2])
                row = {"key": s.key, "date": d, "source": s.source, "prompt": s.prompt, "category": s.category,
                       "candidates": len(base), "valid_in_pool": len(valid), "policies": {}}
                for policy in POLICIES:
                    pool = froz if policy == "kb_frozen" else grow
                    for k in ks:
                        if policy == "oracle":
                            ordered = valid[:1]
                        else:
                            ordered = order_by("kb" if policy.startswith("kb") else policy, pool, k)
                        if s.source == "official":
                            res = official_outcome(matcher, ordered, k, args.match_mode)
                        else:
                            res = pop_outcome(s, matcher, ordered, k, args.match_mode)
                        res["answers"] = [{"text": c.text, "p": round(c.p_valid, 3), "v": round(c.value, 1),
                                           "level": c.level, "reason": c.reason} for c in ordered]
                        row["policies"][f"{policy}@{k}"] = res
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                day_labels += labels(s, matcher, grow, args.match_mode)
            validity.update(day_labels)  # learn from today's reveal before playing tomorrow
            day = [r for r in rows if r["date"] == d]
            print(d, " ".join(f"{p}@{ks[-1]}={sum(r['policies'][f'{p}@{ks[-1]}']['points'] for r in day)}"
                              for p in POLICIES), flush=True)

    summary = {"name": args.name, "start": args.start, "end": args.end, "warmup_days": warm, **kb_opts,
               "candidates": tag, "match_mode": args.match_mode, "infer_category": args.infer_category,
               "prompts": len(rows), "days": len(targets)}
    for source in ("official", "popularity"):
        part = [r for r in rows if r["source"] == source]
        if not part:
            continue
        block = {"prompts": len(part), "mean_candidates": round(float(np.mean([r["candidates"] for r in part])), 1),
                 "pool_has_valid": round(float(np.mean([r["valid_in_pool"] > 0 for r in part])), 3)}
        for policy in POLICIES:
            for k in ks:
                res = [r["policies"][f"{policy}@{k}"] for r in part]
                pts = [x["points"] for x in res]
                block[f"{policy}@{k}"] = {
                    "points_per_prompt": bootstrap(pts),
                    "day_score_per_7": round(7 * float(np.mean(pts)), 1),
                    "accepted": round(float(np.mean([x["attempt"] is not None for x in res])), 3),
                    "accepted_first_try": round(float(np.mean([x["attempt"] == 1 for x in res])), 3),
                    "deepcut_or_better": round(float(np.mean([x["tier"] in ("deepcut", "krillion") for x in res])), 3),
                    "krillion": int(sum(x["tier"] == "krillion" for x in res)),
                }
                if source == "popularity":
                    shares = [x["share"] for x in res if x.get("share") is not None]
                    block[f"{policy}@{k}"]["median_share"] = float(np.median(shares)) if shares else None
                    block[f"{policy}@{k}"]["count_le_5"] = round(float(np.mean(
                        [x.get("count") is not None and x["count"] <= 5 for x in res])), 3)
        paired = {}
        for a, b in [("kb", "model"), ("kb", "consensus"), ("kb", "kb_frozen")]:
            for k in ks:
                diff = [r["policies"][f"{a}@{k}"]["points"] - r["policies"][f"{b}@{k}"]["points"] for r in part]
                paired[f"{a}-{b}@{k}"] = bootstrap(diff)
        block["paired"] = paired
        per_day = defaultdict(dict)
        for r in part:
            for policy in ("model", "kb_frozen", "kb"):
                per_day[r["date"]][policy] = per_day[r["date"]].get(policy, 0) + r["policies"][f"{policy}@{ks[-1]}"]["points"]
        block["per_day"] = per_day
        summary[source] = block
    out_sum.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("official", "popularity")}, indent=1))
    for source in ("official", "popularity"):
        if source in summary:
            b = summary[source]
            print(f"\n[{source}] {b['prompts']} prompts, pool has a valid answer {b['pool_has_valid']:.0%}")
            for policy in POLICIES:
                print(f"  {policy:10s} " + "  ".join(
                    f"K={k}: {b[f'{policy}@{k}']['points_per_prompt'][0]:5.1f}/prompt "
                    f"(acc {b[f'{policy}@{k}']['accepted']:.0%})" for k in ks))
            print("  paired:", json.dumps(b["paired"]))


if __name__ == "__main__":
    main()
