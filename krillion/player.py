"""Turn model samples into an ordered list of attempts for one prompt.

The game has a timer and accepts retries: a prompt scores the first accepted answer. With K attempts,
candidates i = 1..K, acceptance probability p_i and points-if-accepted v_i, the expected score is

    EV = sum_i v_i p_i prod_{j<i} (1 - p_j).

Swapping neighbours i, j changes EV by p_i p_j (v_i - v_j), so the best order for a chosen set is by value,
highest first. `choose` then picks the best set exactly with a small dynamic program over that order.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from krillion.knowledge import KnowledgeBase
from krillion.match import normalize
from krillion.prompts import parse_final_list


@dataclass
class Candidate:
    text: str
    norm: str
    freq: float          # share of sampled completions that contain it
    first_pos: int       # order of first appearance across completions (model's own order)
    p_valid: float = 0.0
    value: float = 0.0
    level: str = ""
    reason: str = ""


def collect_candidates(completions: list[str]) -> list[Candidate]:
    seen: dict[str, Candidate] = {}
    hits = Counter()
    pos = 0
    for text in completions:
        in_this = set()
        for guess in parse_final_list(text):
            n = normalize(guess)
            if not n or n in in_this:
                continue
            in_this.add(n)
            if n not in seen:
                seen[n] = Candidate(guess, n, 0.0, pos)
                pos += 1
        hits.update(in_this)
    for n, c in seen.items():
        c.freq = hits[n] / max(1, len(completions))
    return sorted(seen.values(), key=lambda c: c.first_pos)


def freq_bucket(freq: float) -> str:
    return "50%+" if freq >= 0.5 else "20-50%" if freq >= 0.2 else "2+ samples" if freq >= 0.07 else "1 sample"


class OutcomeModel:
    """Learned from the player's own revealed guesses, per (evidence level, sample agreement) cell:

    - P(accepted), smoothed toward the level-wide and overall acceptance rates;
    - points if accepted, smoothed toward the knowledge base's sheet-based estimate. Sheets are
      dominated by the rare long tail, but model candidates come from the popular end, so the
      sheet-based estimate runs high; the player's own history corrects it.
    """

    def __init__(self, strength: float = 5.0):
        self.counts: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0, 0.0])  # valid, total, pts
        self.strength = strength

    @staticmethod
    def cell(c: Candidate) -> tuple[str, str]:
        return c.level, freq_bucket(c.freq)

    def update(self, labeled: list[tuple[Candidate, int]]):
        """`labeled`: (candidate, points scored); 0 points means rejected."""
        for c, pts in labeled:
            slot = self.counts[self.cell(c)]
            slot[0] += pts > 0
            slot[1] += 1
            slot[2] += pts

    def copy(self) -> "OutcomeModel":
        m = OutcomeModel(self.strength)
        for k, v in self.counts.items():
            m.counts[k] = list(v)
        return m

    def p(self, c: Candidate) -> float:
        level, fb = self.cell(c)
        total = [sum(v[i] for v in self.counts.values()) for i in (0, 1)]
        by_level = [sum(v[i] for (lvl, _), v in self.counts.items() if lvl == level) for i in (0, 1)]
        base = (total[0] + 1) / (total[1] + 2)
        level_p = (by_level[0] + self.strength * base) / (by_level[1] + self.strength)
        v, n, _ = self.counts.get((level, fb), (0, 0, 0.0))
        return (v + self.strength * level_p) / (n + self.strength)

    def value(self, c: Candidate, prior: float) -> float:
        v, _, pts = self.counts.get(self.cell(c), (0, 0, 0.0))
        return (pts + self.strength * prior) / (v + self.strength)


ValidityModel = OutcomeModel  # earlier name


def score_candidates(kb: KnowledgeBase, validity: ValidityModel, prompt: str, category: str | None,
                     cands: list[Candidate]) -> list[tuple[str, float]]:
    """Fill in p_valid / value / reason for every candidate; returns the related prompts used."""
    related = kb.related(prompt, category)
    by_answers = kb.related_by_answers([c.norm for c in cands])
    keys = {k for k, _ in related}
    related = related + [(k, s) for k, s in by_answers if k not in keys]
    for c in cands:
        pred = kb.predict(c.text, prompt, category, related=related)
        c.level, c.reason = pred.level, pred.reason
        c.p_valid, c.value = validity.p(c), validity.value(c, pred.value)
    return related


def expected_score(ordered: list[Candidate]) -> float:
    ev, miss = 0.0, 1.0
    for c in ordered:
        ev += miss * c.p_valid * c.value
        miss *= 1 - c.p_valid
    return ev


def choose(cands: list[Candidate], k: int) -> list[Candidate]:
    """The set of at most k candidates, in value order, with the highest expected first-accepted score."""
    order = sorted(cands, key=lambda c: (-c.value, -c.p_valid))
    n = len(order)
    # best[i][j]: max EV using candidates i.. with j attempts left.
    best = [[0.0] * (k + 1) for _ in range(n + 1)]
    take = [[False] * (k + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        c = order[i]
        for j in range(1, k + 1):
            skip = best[i + 1][j]
            use = c.value * c.p_valid + (1 - c.p_valid) * best[i + 1][j - 1]
            best[i][j], take[i][j] = (use, True) if use > skip else (skip, False)
    out, j = [], k
    for i in range(n):
        if j and take[i][j]:
            out.append(order[i])
            j -= 1
    return out


def order_by(policy: str, cands: list[Candidate], k: int) -> list[Candidate]:
    if policy == "model":
        return sorted(cands, key=lambda c: c.first_pos)[:k]
    if policy == "consensus":
        return sorted(cands, key=lambda c: (-c.freq, c.first_pos))[:k]
    if policy == "kb":
        return choose(cands, k)
    raise ValueError(policy)
