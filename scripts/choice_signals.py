"""Which signals predict that a model's own candidate is accepted, and which predict its tier? (CPU only)

Reads a pool from scripts/sample_pool.py (dev-train prompts, 16 lists each) and reports, with 95% bootstraps over prompts:
  - AUC of each signal, and of cross-validated combinations, for acceptance (sheets of >= --min-sheet answers only,
    since absence from a small sheet is unknown) and for Deep Cut or better among accepted answers;
  - choosing rules applied inside one list, scored on the first pick and as a retry order.
Signals about one list come from the other lists of the same prompt, so a list never votes for its own answers.
Prints and saves aggregates only; no sheet answer is written unless --audit asks for a local file of misses.
"""

import argparse
import json
import random
from collections import Counter

import numpy as np

from krillion.data import ROOT
from krillion.match import normalize
from krillion.tools import phrase_zipf

DEEP_CUT = 85
MAX_LIST = 5
NUMERIC = ["freq", "position", "zipf", "tokens", "chars"]


def group_key(text):
    """Label-free grouping of spellings. Merging by matched sheet entry would leak acceptance into frequency."""
    n = normalize(text)
    return n[:-1] if len(n) > 3 and n.endswith("s") and not n.endswith("ss") else n


def read_prompt(row):
    """Lists of up to 5 distinct candidates, plus the label of each distinct candidate (0 = not on the sheet)."""
    lists, score, text = [], {}, {}
    for comp in row["completions"]:
        out = []
        for a in comp["answers"]:
            k = group_key(a["text"])
            if not k or k in out or len(out) == MAX_LIST:
                continue
            out.append(k)
            text.setdefault(k, a["text"])
            hit = a["semi_strict"]
            score[k] = max(score.get(k, 0), hit["score"] if hit else 0)
        lists.append(out)
    return {"key": row["key"], "prompt": row["prompt"], "size": row["sheet_size"], "lists": lists, "score": score,
            "text": text}


def signals(p, k, skip=None):
    """Signals for candidate k. skip: index of a list to leave out of the frequency."""
    others = [x for i, x in enumerate(p["lists"]) if i != skip]
    n = sum(k in x for x in others)
    positions = [x.index(k) for x in (others if skip is None else [p["lists"][skip]]) if k in x]
    t = p["text"][k]
    return {"freq": n / max(len(others), 1), "position": float(np.mean(positions)), "zipf": phrase_zipf(t),
            "tokens": len(t.split()), "chars": len(t)}


def matrix(rows, feats):
    x = np.array([[r[f] for f in feats] for r in rows], float)
    if "freq" in feats:
        j = feats.index("freq")
        x = np.column_stack([x, np.log(x[:, j] + 1 / 32)])
    if "zipf" in feats:
        x = np.column_stack([x, x[:, feats.index("zipf")] == 0])
    return x


def fit_predict(xtr, ytr, xte, l2=1.0):
    """Logistic regression by IRLS with a small ridge penalty."""
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
    a = np.column_stack([np.ones(len(xtr)), (xtr - mu) / sd])
    w, pen = np.zeros(a.shape[1]), np.diag([0.0] + [l2] * xtr.shape[1])
    for _ in range(25):
        q = 1 / (1 + np.exp(-np.clip(a @ w, -30, 30)))
        g = a.T @ (ytr - q) - pen @ w
        h = (a * (q * (1 - q))[:, None]).T @ a + pen + 1e-6 * np.eye(len(w))
        w = w + np.linalg.solve(h, g)
    b = np.column_stack([np.ones(len(xte)), (xte - mu) / sd])
    return 1 / (1 + np.exp(-np.clip(b @ w, -30, 30)))


def cross_validate(train, target, test, feats, fold):
    """Out-of-fold scores for `test` rows; no prompt is ever in both sides."""
    out = np.zeros(len(test))
    for f in sorted(set(fold.values())):
        tr = [i for i, r in enumerate(train) if fold[r["key"]] != f]
        te = [i for i, r in enumerate(test) if fold[r["key"]] == f]
        if te:
            out[te] = fit_predict(matrix([train[i] for i in tr], feats), target[tr], matrix([test[i] for i in te], feats))
    return out


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1 = y.sum()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ci(values, rng, n=2000):
    v = np.asarray([x for x in values if not np.isnan(x)], float)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [round(float(x), 4) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]


def prompt_aucs(rows, s, y):
    """Mean within-prompt AUC: does the signal order one prompt's candidates correctly?"""
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["key"], []).append(i)
    return [auc(np.asarray(s)[i], np.asarray(y)[i]) for i in by.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pool")
    ap.add_argument("--name", required=True)
    ap.add_argument("--min-sheet", type=int, default=1000)
    ap.add_argument("--trained-on", help="JSONL the sampled adapter was trained on; adds a split by seen prompt")
    ap.add_argument("--audit", type=int, default=0, help="write this many misses, stratified by frequency, locally")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_path = ROOT / "results" / f"{args.name}.summary.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; use a new --name")
    allowed = set(json.loads((ROOT / "data/dev.json").read_text())["train"])
    prompts = [read_prompt(json.loads(line)) for line in open(args.pool)]
    if not {p["key"] for p in prompts} <= allowed:
        raise SystemExit("pool holds prompts outside dev-train")
    rng = np.random.default_rng(args.seed)
    keys = sorted(p["key"] for p in prompts)
    random.Random(args.seed).shuffle(keys)
    fold = {k: i % 5 for i, k in enumerate(keys)}
    big = {p["key"] for p in prompts if p["size"] >= args.min_sheet}

    # One row per distinct candidate of a prompt.
    rows = [{"key": p["key"], "k": k, "score": p["score"][k], **signals(p, k)} for p in prompts for k in p["score"]]
    on_big = [r for r in rows if r["key"] in big]
    valid = [r for r in rows if r["score"] > 0]
    valid_big = [r for r in valid if r["key"] in big]
    y_ok = np.array([r["score"] > 0 for r in on_big], float)
    y_dc = np.array([r["score"] >= DEEP_CUT for r in valid], float)
    report = {"pool": args.pool, "prompts": len(prompts), "big_prompts": len(big), "min_sheet": args.min_sheet,
              "counts": {"candidates": len(rows), "accepted_all_sheets": len(valid), "big_candidates": len(on_big),
                         "big_accepted": len(valid_big), "big_missing": len(on_big) - len(valid_big),
                         "tiers_all": dict(Counter(r["score"] for r in valid)),
                         "tiers_big": dict(Counter(r["score"] for r in valid_big))}}

    combos = {"zipf+length": ["zipf", "tokens", "chars"], "freq+position": ["freq", "position"], "all": NUMERIC}

    def score_table(test, y, train, target):
        table = {f: ci(prompt_aucs(test, [r[f] for r in test], y), rng) for f in NUMERIC}
        for name, feats in combos.items():
            table[name] = ci(prompt_aucs(test, cross_validate(train, target, test, feats, fold), y), rng)
        return table

    # AUC above 0.5: a higher value of the signal means more likely accepted / more likely Deep Cut or better.
    report["auc_accepted_big"] = score_table(on_big, y_ok, on_big, y_ok)
    report["auc_deepcut_given_accepted_all"] = score_table(valid, y_dc, valid, y_dc)
    dc_big = np.array([r["score"] >= DEEP_CUT for r in valid_big], float)
    report["auc_deepcut_given_accepted_big"] = score_table(valid_big, dc_big, valid, y_dc)
    report["by_count"] = {}
    n_lists = max(len(p["lists"]) for p in prompts)
    for lo, hi in ((1, 1), (2, 3), (4, 7), (8, 12), (13, n_lists)):
        sel = [r for r in on_big if lo <= round(r["freq"] * n_lists) <= hi]
        if sel:
            report["by_count"][f"{lo}-{hi}"] = {
                "n": len(sel), "accepted": round(np.mean([r["score"] > 0 for r in sel]), 4),
                "deepcut_plus": round(np.mean([r["score"] >= DEEP_CUT for r in sel]), 4),
                "deepcut_given_accepted": round(float(np.mean([r["score"] >= DEEP_CUT for r in sel if r["score"]])), 4)}

    # Choosing inside one list: frequency comes from the other lists of the prompt.
    items = [{"key": p["key"], "list": i, "k": k, "score": p["score"][k], **signals(p, k, skip=i)}
             for p in prompts for i, x in enumerate(p["lists"]) for k in x]
    big_items = [r for r in items if r["key"] in big]
    ok = np.array([r["score"] > 0 for r in big_items], float)
    val_items = [r for r in items if r["score"] > 0]
    dc = np.array([r["score"] >= DEEP_CUT for r in val_items], float)
    for tag, feats in {"all": NUMERIC, "one_list": ["position", "zipf", "tokens", "chars"]}.items():
        p_ok = cross_validate(big_items, ok, big_items, feats, fold)
        p_dc = cross_validate(val_items, dc, big_items, feats, fold)
        for r, a, b in zip(big_items, p_ok, p_dc):
            r[f"ok_{tag}"], r[f"value_{tag}"] = a, a * (50 + 35 * b)  # accepted-but-common is worth ~50 on average
    lists = {}
    for r in big_items:
        lists.setdefault((r["key"], r["list"]), []).append(r)

    def rarest_known(m):
        return lambda r: (r["freq"] * (n_lists - 1) >= m - 1e-9, -r["zipf"] if r["freq"] * (n_lists - 1) >= m - 1e-9
                          else r["freq"])
    rules = {"own order": lambda r: -r["position"], "most frequent": lambda r: r["freq"],
             "least frequent": lambda r: -r["freq"], "lowest zipf": lambda r: -r["zipf"],
             "highest zipf": lambda r: r["zipf"],
             "lowest zipf, seen >=2": rarest_known(2), "lowest zipf, seen >=4": rarest_known(4),
             "lowest zipf, seen >=8": rarest_known(8),
             "model: accepted": lambda r: r["ok_all"], "model: points": lambda r: r["value_all"],
             "model: points, one list only": lambda r: r["value_one_list"]}

    def game(order):
        s = [r["score"] for r in order]
        first = next((x for x in s if x), 0)
        return s[0] > 0, s[0] >= DEEP_CUT, s[0], first, first >= DEEP_CUT

    names = ["valid@1", "deepcut+@1", "points@1", "retry_points", "retry_deepcut+"]
    picks = {}
    for name, rule in rules.items():
        per = {}
        for (key, _), x in lists.items():
            per.setdefault(key, []).append(game(sorted(x, key=rule, reverse=True)))
        picks[name] = np.array([np.mean(per[k], 0) for k in sorted(per)])
    # Exact expectation of a random pick; retry over 200 shuffles.
    rnd = random.Random(args.seed)
    per = {}
    for (key, _), x in lists.items():
        per.setdefault(key, []).append(np.mean([game(rnd.sample(x, len(x))) for _ in range(200)], 0))
    picks["random"] = np.array([np.mean(per[k], 0) for k in sorted(per)])
    best = {}
    for (key, _), x in lists.items():
        best.setdefault(key, []).append(game(sorted(x, key=lambda r: r["score"], reverse=True)))
    picks["perfect chooser (ceiling)"] = np.array([np.mean(best[k], 0) for k in sorted(best)])
    report["choosing_big"] = {r: {n: ci(v[:, j], rng) for j, n in enumerate(names)} for r, v in picks.items()}
    report["choosing_vs_own_order"] = {r: {n: ci(v[:, j] - picks["own order"][:, j], rng) for j, n in enumerate(names)}
                                       for r, v in picks.items() if r != "own order"}

    # After the submitted first answer misses: which way should the next guess go?
    fallback = {}
    for (key, _), x in lists.items():
        own = sorted(x, key=lambda r: r["position"])
        if own[0]["score"] or len(own) < 2:
            continue
        for name, rule in rules.items():
            nxt = sorted(own[1:], key=rule, reverse=True)
            fallback.setdefault(name, {}).setdefault(key, []).append(
                (nxt[0]["score"] > 0, nxt[0]["score"] >= DEEP_CUT, nxt[0]["score"], *game(nxt)[3:]))
    report["after_a_miss"] = {r: {n: ci([np.mean([g[j] for g in v[k]]) for k in sorted(v)], rng)
                                  for j, n in enumerate(names)} for r, v in fallback.items()}
    report["after_a_miss_vs_own_order"] = {
        r: {n: ci([np.mean([g[j] for g in v[k]]) - np.mean([g[j] for g in fallback["own order"][k]]) for k in sorted(v)],
                  rng) for j, n in enumerate(names)} for r, v in fallback.items() if r != "own order"}

    if args.trained_on:
        seen = {m["content"] for line in open(args.trained_on) for m in json.loads(line)["messages"] if m["role"] == "user"}
        by_prompt = {p["key"]: any(p["prompt"] in s for s in seen) for p in prompts}
        report["auc_accepted_freq_by_seen"] = {}
        for flag in (True, False):
            sel = [i for i, r in enumerate(on_big) if by_prompt[r["key"]] == flag]
            report["auc_accepted_freq_by_seen"]["trained" if flag else "unseen"] = {
                "prompts": len({on_big[i]["key"] for i in sel}),
                "auc": ci(prompt_aucs([on_big[i] for i in sel], [on_big[i]["freq"] for i in sel], y_ok[sel]), rng)}

    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if args.audit:
        info = {p["key"]: p for p in prompts}
        misses = [r for r in on_big if not r["score"]]
        bands = [[r for r in misses if lo <= round(r["freq"] * n_lists) <= hi] for lo, hi in ((1, 1), (2, 3), (4, 16))]
        with open(ROOT / "results" / f"{args.name}.audit.jsonl", "x") as f:
            for band in bands:
                for r in rnd.sample(band, min(args.audit // 3, len(band))):
                    p = info[r["key"]]
                    f.write(json.dumps({"key": r["key"], "prompt": p["prompt"], "guess": p["text"][r["k"]],
                                        "count": round(r["freq"] * n_lists), "label": None}) + "\n")


if __name__ == "__main__":
    main()
