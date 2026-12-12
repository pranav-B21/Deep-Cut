"""Does the knowledge base predict the next day's answers, and does it improve with more history?

For each day D in [start, end]: build the knowledge base from days before D (optionally only the last
H days), then for every answer on D's sheets predict its expected points and compare with its real tier.
The day's sheets are never seen by the knowledge base before they are scored.

Metrics per day:
  coverage       share of answers the knowledge base has evidence for (not "unseen")
  spearman_seen  rank correlation of predicted vs actual points, answers with evidence only
  avoid_prec     of answers predicted <= 35 pts, share that really scored <= 30 (plankton/schooler)
  avoid_recall   of real plankton answers, share predicted <= 35 pts
  retrieval      precision / recall of text-retrieved related prompts against truly related ones
                 (answer-set Jaccard >= 0.05 with the new sheet)
"""

import argparse
import json

import numpy as np
from scipy.stats import spearmanr

from krillion.data import ROOT, days, daily_game, latest_snapshot, load_sheets
from krillion.knowledge import KnowledgeBase
from krillion.match import normalize

AVOID_AT = 35.0


def check_day(kb: KnowledgeBase, game) -> dict:
    pred, actual, seen = [], [], []
    hits = n_ret = n_true = 0
    for s in game:
        related = kb.related(s.prompt, s.category)
        keys = [k for k, _ in related]
        held = {normalize(a) for a in s.answers}
        truth = {k for k, r in kb.sheet_ranks.items()
                 if len(held & r.keys()) / max(1, len(held | r.keys())) >= 0.05}
        hits += len(set(keys) & truth)
        n_ret += len(keys)
        n_true += len(truth)
        for ans, (_, score) in s.answers.items():
            level, cell, _ = kb._evidence(normalize(ans), s.category, keys)
            _, value = kb.distribution(level, cell)
            pred.append(value)
            actual.append(score)
            seen.append(level != "unseen")
    pred, actual, seen = map(np.asarray, (pred, actual, seen))
    flagged = pred <= AVOID_AT
    plankton = actual <= 10
    return {
        "answers": int(len(actual)),
        "coverage": float(seen.mean()),
        "plankton_coverage": float(seen[plankton].mean()) if plankton.any() else None,
        "spearman_seen": float(spearmanr(pred[seen], actual[seen])[0]) if seen.sum() > 2 else None,
        "avoid_flagged": int(flagged.sum()),
        "avoid_prec": float((actual[flagged] <= 30).mean()) if flagged.any() else None,
        "avoid_recall": float(flagged[plankton].mean()) if plankton.any() else None,
        "retrieval_prec": hits / n_ret if n_ret else None,
        "retrieval_recall": hits / n_true if n_true else None,
    }


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", default="2026-11-01")
    ap.add_argument("--end", default="2026-11-10")
    ap.add_argument("--history", default="30,60,all", help="comma list of history lengths in days, or 'all'")
    ap.add_argument("--min-sim", type=float, default=0.35, help="related-prompt similarity threshold")
    args = ap.parse_args()
    out = ROOT / "results" / f"{args.name}.kb_check.json"
    if out.exists():
        ap.error("run name already exists")

    sheets = load_sheets(latest_snapshot())
    targets = [d for d in days(sheets) if args.start <= d <= args.end]
    report = {"name": args.name, "start": args.start, "end": args.end, "min_sim": args.min_sim, "runs": {}}
    for h in args.history.split(","):
        hist = None if h == "all" else int(h)
        rows = []
        for d in targets:
            kb = KnowledgeBase(sheets, d, history_days=hist, related_min_sim=args.min_sim)
            r = check_day(kb, daily_game(sheets, d))
            r["date"] = d
            rows.append(r)
            print(f"history={h:>4} {d} cov {r['coverage']:.3f} rho {r['spearman_seen']:.3f} "
                  f"avoid P {r['avoid_prec'] or 0:.2f} R {r['avoid_recall'] or 0:.2f} "
                  f"ret P {r['retrieval_prec'] or 0:.2f} R {r['retrieval_recall'] or 0:.2f}", flush=True)
        keys = ["coverage", "plankton_coverage", "spearman_seen", "avoid_prec", "avoid_recall",
                "retrieval_prec", "retrieval_recall"]
        report["runs"][h] = {"mean": {k: mean(rows, k) for k in keys}, "days": rows}
        print(f"history={h}: " + json.dumps(report["runs"][h]["mean"]), flush=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
