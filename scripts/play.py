"""Play a set of Krillion prompts: print ordered attempts per prompt, using everything learned so far.

Input: a text file with one prompt per line (optionally "prompt | category"), or a JSON list of
{"prompt": ..., "category": ...}. Category is inferred from similar past prompts when missing.

    python scripts/play.py prompts.txt --attempts 3

The knowledge base covers every revealed day in the newest snapshot. The validity model is warmed up on the
last `--warmup-days` revealed days (their candidates are cached by scripts/replay.py, or generated here).
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from krillion.data import days, daily_game, latest_snapshot, load_sheets
from krillion.knowledge import KnowledgeBase
from krillion.match import SheetMatcher
from krillion.player import ValidityModel, choose, collect_candidates, expected_score, score_candidates
from scripts.replay import candidate_cache, labels


def read_prompts(path: Path) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".json":
        return [{"prompt": p["prompt"], "category": p.get("category")} for p in json.loads(text)]
    rows = []
    for line in text.splitlines():
        if line.strip():
            prompt, _, cat = line.partition("|")
            rows.append({"prompt": prompt.strip(), "category": cat.strip() or None})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--warmup-days", type=int, default=7)
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--adapter", default="adapters/q7b4_rft_list_it100")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--match-mode", default="semi_strict")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    sheets = load_sheets(latest_snapshot(), sources=("official", "popularity"))
    all_days = days(sheets)
    tomorrow = all_days[-1] + "~"  # sorts after the last revealed day: the knowledge base sees everything
    kb = KnowledgeBase(sheets, tomorrow)

    cache_args = SimpleNamespace(model=args.model, adapter=args.adapter, samples=args.samples, temp=args.temp,
                                 seed=args.seed, max_tokens=args.max_tokens, prompt_batch=16)
    warm = all_days[-args.warmup_days:]
    warm_keys = [s.key for d in warm for s in daily_game(sheets, d)]
    completions, _ = candidate_cache(cache_args, sheets, warm_keys)
    validity = ValidityModel()
    for d in warm:
        kb_d = KnowledgeBase(sheets, d)
        for s in daily_game(sheets, d):
            cands = collect_candidates(completions[s.key])
            score_candidates(kb_d, validity, s.prompt, s.category, cands)
            validity.update(labels(s, SheetMatcher(s.answers), cands, args.match_mode))

    prompts = read_prompts(args.prompts)
    import mlx.core as mx
    from mlx_lm import load

    from krillion.generation import generate

    mx.random.seed(args.seed)
    model, tok = load(args.model, adapter_path=args.adapter)
    outs = generate(model, tok, [p["prompt"] for p in prompts], "list", args.samples, args.temp,
                    args.max_tokens, max_guesses=5)
    result = []
    for p, out in zip(prompts, outs):
        category = p["category"] or kb.infer_category(p["prompt"])
        cands = collect_candidates([text for text, _ in out])
        score_candidates(kb, validity, p["prompt"], category, cands)
        picks = choose(cands, args.attempts)
        result.append({"prompt": p["prompt"], "category": category, "expected_points": round(expected_score(picks), 1),
                       "attempts": [{"answer": c.text, "p_accept": round(c.p_valid, 2), "points_if_accepted": round(c.value),
                                     "agreement": round(c.freq, 2), "why": c.reason} for c in picks]})
    if args.json:
        print(json.dumps(result, indent=1))
        return
    total = 0.0
    for r in result:
        total += r["expected_points"]
        print(f"\n{r['prompt']}  [{r['category']}]  expected {r['expected_points']} pts")
        for i, a in enumerate(r["attempts"], 1):
            print(f"  {i}. {a['answer']:<32} accept {a['p_accept']:.0%}  worth {a['points_if_accepted']}  ({a['why']})")
    print(f"\nexpected total: {total:.0f} / {100 * len(result)}")


if __name__ == "__main__":
    main()
