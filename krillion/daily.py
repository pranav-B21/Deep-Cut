"""Daily held-out tracking: which prompts count, how an answer is scored, and paired trends across days.

Our data has no official sheets from 2026-12-01 on, only the answers players submitted and how often: Microhx's
krillion-answers for Dec 1-14, and the fuller daily counts in shosamane's krillion-responses from Dec 15. So:
  found@1     the model's first answer is one players also gave. An absent answer is unknown, not invalid.
  uncommon@1  found, and given in under 0.5% of that prompt's submissions.
Misses that are the same answer in other words ("Fennec fox" for "Fennec") count through data/daily_reviews.json,
where every reviewed miss has either the sheet's spelling ("match") or a LABELS code ("label").
These are not GOAL.md's valid@1 and deepcut+@1, and nothing here is a gem metric.
"""

import gzip
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from rapidfuzz import fuzz, process

from krillion.match import SheetMatcher, normalize

FIRST_DAY = "2026-12-01"
MIN_SUBMISSIONS = 1000  # below this the day was captured too early to tell found from not found
UNCOMMON_SHARE = 0.005
MAX_OVERLAP = 0.5  # same near-duplicate rule as data.make_splits
MIN_CI_DAYS = 5
METRICS = ("found@1", "uncommon@1")
LABELS = {"R": "real, fits", "W": "breaks the prompt", "I": "invented", "F": "bad format", "U": "unsure"}


@dataclass
class DailyPrompt:
    key: str
    prompt: str
    counts: dict[str, int]
    excluded: str | None = None
    reviews: dict[str, dict] = field(default_factory=dict)

    @property
    def date(self):
        return self.key.split("#")[0]


def read_responses(path):
    """{key: (prompt, {answer: count})} from one krillion-responses day file, krillion_YYYY-MM-DD.zip."""
    with zipfile.ZipFile(path) as archive:
        today, popularity = (json.loads(archive.read(name)) for name in ("today.json", "popularity.json"))
    date = path.stem.removeprefix("krillion_")
    if not date == today["date"] == popularity["date"]:
        raise ValueError(f"{path.name} holds another day's data")
    return {f"{date}#{i}": (p["text"], popularity["prompts"][p["id"]]) for i, p in enumerate(today["prompts"], 1)}


def load_daily(path, train_keys, reviews=None, responses=()):
    """Daily prompts from FIRST_DAY on, with thin or train-overlapping ones marked excluded.

    path is the krillion-answers file. Each krillion-responses file in responses replaces that day's counts.
    """
    train_keys = set(train_keys)
    train = defaultdict(set)
    prompts = {}
    with gzip.open(path, "rt") as rows:
        for line in rows:
            r = json.loads(line)
            if r["mode"] != "daily":
                continue
            key = f"{r['game_id']}#{r['round']}"
            if key in train_keys:
                train[key].add(normalize(r["answer"]))
            elif r["game_id"] >= FIRST_DAY and r.get("source") == "popularity":
                p = prompts.setdefault(key, DailyPrompt(key, r["prompt"], {}, reviews=(reviews or {}).get(key, {})))
                p.counts[r["answer"]] = r["observed_count"]
    for day in responses:
        for key, (text, counts) in read_responses(day).items():
            prompts[key] = DailyPrompt(key, text, counts, reviews=(reviews or {}).get(key, {}))
    if set(train) != train_keys:
        raise ValueError("The dataset is missing training sheets, so overlap can't be checked")
    for p in prompts.values():
        held = {normalize(a) for a in p.counts}
        if sum(p.counts.values()) < MIN_SUBMISSIONS:
            p.excluded = "thin"
        elif any(len(held & t) >= MAX_OVERLAP * len(held) for t in train.values()):
            p.excluded = "train_overlap"
    return dict(sorted(prompts.items()))


def score_answer(prompt, answer):
    # SheetMatcher keeps the higher "score" when two spellings normalize alike; the count serves as the score.
    matcher = SheetMatcher({a: ("", n) for a, n in prompt.counts.items()})
    hit = matcher.lookup(answer, mode="semi_strict")
    match = prompt.reviews.get(answer, {}).get("match")
    if hit is None and match:
        hit = matcher.lookup(match, mode="strict")
    share = hit[2] / sum(prompt.counts.values()) if hit else None
    return {"found@1": float(hit is not None), "uncommon@1": float(hit is not None and share < UNCOMMON_SHARE),
            "share": share}


def suggestions(prompt, answer, limit=5):
    """Player answers spelled most like this one, for reviewing a miss."""
    names = {a: normalize(a) for a in prompt.counts}
    guess = normalize(answer)
    close = process.extract(guess, names, scorer=fuzz.ratio, limit=limit)
    inside = process.extract(guess, {a: n for a, n in names.items() if len(n) > 3}, scorer=fuzz.token_set_ratio,
                             limit=limit, score_cutoff=85)
    best = {a: s for _, s, a in close}
    best.update({a: s for _, s, a in inside})
    return sorted(best, key=lambda a: (-best[a], -prompt.counts[a]))[:limit]


def player_uncommon(prompt):
    """Share of player submissions that were uncommon answers. Players' rejected guesses don't seem to be in the data."""
    total = sum(prompt.counts.values())
    return sum(n for n in prompt.counts.values() if n / total < UNCOMMON_SHARE) / total


def day_bootstrap(by_key, iters=5000, seed=0):
    """Mean over prompts with a 95% CI from resampling whole days; no CI under MIN_CI_DAYS days."""
    days = defaultdict(list)
    for key, value in by_key.items():
        days[key.split("#")[0]].append(value)
    sums = np.array([sum(v) for v in days.values()])
    sizes = np.array([len(v) for v in days.values()])
    mean = float(sums.sum() / sizes.sum())
    if len(days) < MIN_CI_DAYS:
        return mean, None
    picks = np.random.default_rng(seed).integers(len(days), size=(iters, len(days)))
    return mean, tuple(np.quantile(sums[picks].sum(1) / sizes[picks].sum(1), [0.025, 0.975]).tolist())


def score_rows(rows, prompts):
    """{model: {key: scores}} for saved answers, always against the newest counts."""
    out = defaultdict(dict)
    for r in rows:
        p = prompts.get(r["key"])
        if p and not p.excluded:
            out[r["name"]][r["key"]] = score_answer(p, r["answer"])
    return dict(out)


def compare(scores, baseline, metric):
    """Mean on each model's own prompts, and the paired difference on prompts shared with the baseline."""
    result = {}
    for name, rows in scores.items():
        shared = rows.keys() & scores.get(baseline, {}).keys()
        result[name] = {
            "days": len({k.split("#")[0] for k in rows}), "prompts": len(rows),
            "mean": day_bootstrap({k: r[metric] for k, r in rows.items()}),
            "delta": None if name == baseline or not shared else day_bootstrap(
                {k: rows[k][metric] - scores[baseline][k][metric] for k in sorted(shared)}),
        }
    return result
