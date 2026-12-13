"""What the player knows about Krillion before playing a given day.

`KnowledgeBase(sheets, as_of)` reads only sheets revealed before `as_of` and learns:

- answer memory: how often each answer appeared and how rare it was, per category and per prompt;
- a prompt index for finding past prompts related to a new one (TF-IDF over prompt text);
- calibration: when an answer comes back, how its new tier relates to what we knew
  (estimated by replaying the most recent history days against the days before them);
- category profiles and points per tier, written out as a stats-only playbook.

Everything is rebuilt deterministically from the data, so "storing knowledge" means saving the
derived tables and playbook (`save`), not hand-written facts.
"""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from krillion.data import TIERS, Sheet, days, sheets_before
from krillion.match import normalize
from krillion.tools import phrase_zipf

RANK = {t: i for i, t in enumerate(TIERS)}
LEVELS = ("related", "category", "global", "unseen")
_STOP = {
    "a", "an", "the", "name", "of", "or", "and", "that", "is", "are", "in", "on", "for", "to", "with",
    "you", "your", "can", "be", "by", "from", "at", "as", "any", "one", "something", "someone", "like",
    "its", "it", "has", "have", "which", "who", "what", "e", "g", "etc",
}


def bucket(rank: float) -> str:
    """Coarse popularity bucket for an old tier (or a mean tier)."""
    if rank < 1.5:
        return "common"
    if rank < 2.5:
        return "schooler"
    if rank < 3.5:
        return "rare"
    return "deep"


def count_bucket(n: int) -> str:
    return "1x" if n <= 1 else "2-3x" if n <= 3 else "4x+"


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


@dataclass
class Prediction:
    level: str                  # related / category / global / unseen
    tier_probs: dict[str, float]
    value: float                # expected points if the answer is accepted
    reason: str


class KnowledgeBase:
    def __init__(self, sheets: dict[str, Sheet], as_of: str, *, calib_days: int = 30,
                 history_days: int | None = None, related_k: int = 3, related_min_sim: float = 0.35,
                 answer_min_share: float = 0.2):
        past = sheets_before(sheets, as_of)
        if history_days is not None:
            keep = set(days(past)[-history_days:])
            past = {k: s for k, s in past.items() if s.date in keep}
        if not past:
            raise ValueError(f"no sheets before {as_of}")
        assert all(s.date < as_of for s in past.values())
        self.as_of = as_of
        self.related_k, self.related_min_sim = related_k, related_min_sim
        self.answer_min_share = answer_min_share  # > 1 disables answer-overlap retrieval
        official = {k: v for k, v in past.items() if v.source == "official"}
        if not official:
            raise ValueError(f"no official sheets before {as_of}")
        self.points = self._learn_points(official)
        # share[norm][category] = list of submission shares on popularity sheets (Dec 2026 on)
        self.share: dict[str, dict[str | None, list[float]]] = defaultdict(dict)
        # memory[norm][category] = [count, sum of ranks]
        self.memory: dict[str, dict[str | None, list[float]]] = defaultdict(dict)
        self.sheet_ranks: dict[str, dict[str, int]] = {}
        self.sheets: dict[str, Sheet] = {}
        self.df: Counter = Counter()
        self.vecs: dict[str, dict[str, float]] = {}
        # calib[(level, bucket)] = Counter(new rank)
        self.calib: dict[tuple[str, str | None], Counter] = defaultdict(Counter)

        ordered = days(past)
        # Calibrate only against the game's own tiers (official days), never derived ones.
        calib_from = set(days(official)[-calib_days:]) if calib_days else set()
        by_day = defaultdict(list)
        for s in past.values():
            by_day[s.date].append(s)
        for d in ordered:
            todays = sorted(by_day[d], key=lambda s: s.round)
            if d in calib_from and self.sheets:
                self._refresh_index()
                for s in todays:
                    related = [k for k, _ in self.related(s.prompt, s.category)]
                    for ans, (tier, _) in s.answers.items():
                        level, cell, _ = self._evidence(normalize(ans), s.category, related)
                        self.calib[(level, cell)][RANK[tier]] += 1
            for s in todays:
                self._add(s)
        self._refresh_index()

    # ---- building ----------------------------------------------------------------
    @staticmethod
    def _learn_points(past) -> dict[str, int]:
        seen = defaultdict(Counter)
        for s in past.values():
            for tier, score in s.answers.values():
                seen[tier][score] += 1
        return {t: seen[t].most_common(1)[0][0] for t in TIERS if seen[t]}

    def _add(self, s: Sheet):
        ranks = {}
        total = sum(s.counts.values())
        for ans, (tier, _) in s.answers.items():
            n = normalize(ans)
            if not n:
                continue
            r = RANK[tier]
            if s.source == "popularity":
                # Derived tiers call ~95% of submissions "krillion"; cap at deepcut so popularity
                # rows share the official buckets (common / schooler / rare / deep).
                r = min(r, RANK["deepcut"])
                if total and ans in s.counts:
                    self.share[n].setdefault(s.category, []).append(s.counts[ans] / total)
            if n in ranks:
                r = max(r, ranks[n])
            ranks[n] = r
        for n, r in ranks.items():
            slot = self.memory[n].setdefault(s.category, [0, 0.0])
            slot[0] += 1
            slot[1] += r
        self.sheet_ranks[s.key] = ranks
        self.sheets[s.key] = s
        self.df.update(set(_tokens(s.prompt)))

    def _refresh_index(self):
        n = len(self.sheets)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in self.df.items()}
        self.vecs = {k: self._vec(s.prompt) for k, s in self.sheets.items()}

    def _vec(self, text: str) -> dict[str, float]:
        tf = Counter(_tokens(text))
        v = {t: c * self.idf.get(t, 0.0) for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    # ---- querying ------------------------------------------------------------------
    def related(self, prompt: str, category: str | None = None, k: int | None = None) -> list[tuple[str, float]]:
        """Past prompts whose wording is close to `prompt` (same category preferred)."""
        q = self._vec(prompt)
        scored = []
        for key, v in self.vecs.items():
            sim = sum(x * v.get(t, 0.0) for t, x in q.items())
            if category is not None and self.sheets[key].category == category:
                sim += 0.05
            if sim >= self.related_min_sim:
                scored.append((key, round(sim, 3)))
        scored.sort(key=lambda x: -x[1])
        return scored[: k or self.related_k]

    def related_by_answers(self, norms: list[str], k: int | None = None, min_hits: int = 3,
                           min_share: float | None = None) -> list[tuple[str, float]]:
        """Past prompts whose sheets contain many of these (normalized) candidate answers.

        Works when wording differs ("toy brand" vs "boy band" read alike; "Name a big cat" and
        "Name an animal in the Panthera genus" don't), using the player's own candidates.
        """
        if "_by_answer" not in self.__dict__:
            index = defaultdict(list)
            for key, ranks in self.sheet_ranks.items():
                for n in ranks:
                    index[n].append(key)
            self._by_answer = index
        min_share = self.answer_min_share if min_share is None else min_share
        norms = list(dict.fromkeys(n for n in norms if n))
        if not norms or min_share > 1:
            return []
        hits = Counter(key for n in norms for key in self._by_answer.get(n, ()))
        scored = [(key, round(h / len(norms), 3)) for key, h in hits.items()
                  if h >= min_hits and h / len(norms) >= min_share]
        scored.sort(key=lambda x: -x[1])
        return scored[: k or self.related_k]

    def infer_category(self, prompt: str) -> str | None:
        q = self._vec(prompt)
        best = max(self.vecs, key=lambda key: sum(x * self.vecs[key].get(t, 0.0) for t, x in q.items()))
        return self.sheets[best].category

    def _evidence(self, norm: str, category, related_keys) -> tuple[str, str | None, float | None]:
        """(level, calibration cell, old mean tier rank) for one normalized answer."""
        for key in related_keys:
            r = self.sheet_ranks[key].get(norm)
            if r is not None:
                return "related", bucket(r), float(r)
        mem = self.memory.get(norm)
        if not mem:
            return "unseen", None, None
        if category in mem:
            c, total = mem[category]
            level = "category"
        else:
            c, total = sum(v[0] for v in mem.values()), sum(v[1] for v in mem.values())
            level = "global"
        old = total / c
        return level, f"{bucket(old)}/{count_bucket(c)}", old

    def predict(self, candidate: str, prompt: str, category: str | None = None,
                related: list[tuple[str, float]] | None = None) -> Prediction:
        """Tier distribution and expected points for `candidate` if the game accepts it."""
        if related is None:
            related = self.related(prompt, category)
        norm = normalize(candidate)
        level, cell, old = self._evidence(norm, category, [k for k, _ in related])
        probs, value = self.distribution(level, cell)
        if level == "related":
            src = next(k for k, _ in related if norm in self.sheet_ranks[k])
            reason = f"{TIERS[int(old)]} on related prompt {src} ({self.sheets[src].prompt!r})"
        elif level in ("category", "global"):
            mem = self.memory[norm]
            n = mem[category][0] if level == "category" else sum(v[0] for v in mem.values())
            where = f"in {category}" if level == "category" else "in other categories"
            reason = f"seen on {n} past sheet(s) {where}, usually {bucket(old)}"
        else:
            reason = "never seen before"
        shares = [x for v in self.share.get(norm, {}).values() for x in v]
        if shares:
            reason += f"; given by {max(shares):.2%} of players on {len(shares)} recent prompt(s)"
        return Prediction(level, probs, round(value, 2), reason)

    def distribution(self, level: str, b: str | None) -> tuple[dict[str, float], float]:
        """Calibrated tier distribution and expected points for one evidence cell (cached)."""
        cache = self.__dict__.setdefault("_dist_cache", {})
        if (level, b) in cache:
            return cache[(level, b)]
        counts = self.calib.get((level, b)) or Counter()
        level_total = Counter()
        for (lvl, _), c in self.calib.items():
            if lvl == level:
                level_total.update(c)
        # Smooth toward the level-wide distribution, which is smoothed toward uniform.
        alpha, lt, ct = 20.0, sum(level_total.values()), sum(counts.values())
        probs = {}
        for t in TIERS:
            prior = (level_total[RANK[t]] + 1) / (lt + len(TIERS))
            probs[t] = (counts[RANK[t]] + alpha * prior) / (ct + alpha)
        value = sum(p * self.points.get(t, 0) for t, p in probs.items())
        cache[(level, b)] = (probs, value)
        return probs, value

    # ---- storing ------------------------------------------------------------------
    def category_profiles(self, top: int = 12) -> dict:
        out = {}
        by_cat = defaultdict(list)
        for s in self.sheets.values():
            by_cat[s.category].append(s)
        for cat, group in sorted(by_cat.items(), key=lambda x: -len(x[1])):
            tiers = Counter(t for s in group for t, _ in s.answers.values())
            total = sum(tiers.values())
            picked = Counter()
            for norm, mem in self.memory.items():
                if cat in mem:
                    c, sr = mem[cat]
                    if c >= 3 and sr / c < 1.5:
                        picked[norm] = c
            words = defaultdict(Counter)
            for s in group:
                for ans, (tier, _) in s.answers.items():
                    words[min(len(normalize(ans).split()), 3)][tier in ("deepcut", "krillion")] += 1
            out[cat] = {
                "prompts": len(group),
                "median_sheet_size": int(np.median([len(s.answers) for s in group])),
                "tier_mix": {t: round(tiers[t] / total, 3) for t in TIERS},
                "always_common": [n for n, _ in picked.most_common(top)],
                "deepcut_rate_by_words": {
                    f"{k}{'+' if k == 3 else ''} words": round(v[True] / max(1, sum(v.values())), 3)
                    for k, v in sorted(words.items())
                },
            }
        return out

    def calibration_table(self) -> dict:
        out = {}
        for (level, b), c in sorted(self.calib.items(), key=lambda x: (LEVELS.index(x[0][0]), str(x[0][1]))):
            n = sum(c.values())
            out[f"{level}/{b or '-'}"] = {
                "n": n, **{t: round(c[RANK[t]] / n, 3) for t in TIERS},
                "points_if_valid": round(sum(c[RANK[t]] * self.points.get(t, 0) for t in TIERS) / n, 1),
            }
        return out

    def playbook(self) -> str:
        lines = [f"# Krillion playbook (from {len(self.sheets)} prompts before {self.as_of})", "",
                 "## Scoring", "", " · ".join(f"{t} {p}" for t, p in self.points.items()), "",
                 "## What past answers tell us about a new prompt", "",
                 "Tier mix of answers on recent days, by what memory knew about each answer beforehand.", "",
                 "| evidence | n | plankton | schooler | rare | deepcut | krillion | pts if valid |",
                 "|---|---|---|---|---|---|---|---|"]
        for name, row in self.calibration_table().items():
            lines.append(f"| {name} | {row['n']} | {row['plankton']:.0%} | {row['schooler']:.0%} | "
                         f"{row['rare']:.0%} | {row['deepcut']:.0%} | {row['krillion']:.1%} | {row['points_if_valid']} |")
        lines += ["", "## Categories", ""]
        for cat, p in self.category_profiles().items():
            mix = ", ".join(f"{t} {v:.0%}" for t, v in p["tier_mix"].items() if v >= 0.005)
            lines += [f"### {cat}", "",
                      f"- {p['prompts']} prompts, median sheet size {p['median_sheet_size']}; answers: {mix}.",
                      f"- Deep Cut+ rate by answer length: " +
                      ", ".join(f"{k} {v:.0%}" for k, v in p["deepcut_rate_by_words"].items()) + ".",
                      f"- Picked by many players again and again (avoid): {', '.join(p['always_common']) or '-'}.", ""]
        return "\n".join(lines)

    def save(self, root: Path) -> Path:
        out = root / self.as_of
        out.mkdir(parents=True, exist_ok=True)
        (out / "rules.json").write_text(json.dumps({"as_of": self.as_of, "points": self.points,
                                                    "prompts": len(self.sheets)}, indent=1))
        (out / "calibration.json").write_text(json.dumps(self.calibration_table(), indent=1))
        (out / "categories.json").write_text(json.dumps(self.category_profiles(), indent=1))
        (out / "playbook.md").write_text(self.playbook())
        return out


def familiarity(candidate: str) -> float:
    """Word-frequency Zipf score: higher means a more familiar phrase."""
    return phrase_zipf(candidate)
