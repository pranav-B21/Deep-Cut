"""One-step off-policy answer selection with hindsight experience replay."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.special import expit

from krillion.match import SheetMatcher, normalize
from krillion.tools import phrase_zipf

GOALS = ("valid", "deepcut", "gem")
THRESHOLDS = (10, 85, 100)


@dataclass(frozen=True)
class Episode:
    pool: int
    action: int
    goal: int
    points: int

    @property
    def reward(self):
        return int(self.points >= THRESHOLDS[self.goal])

    def hindsight(self):
        """A failed goal can supply at most one positive at a lower threshold."""
        if self.reward or self.points < THRESHOLDS[0]:
            return None
        achieved = max(i for i, threshold in enumerate(THRESHOLDS) if self.points >= threshold)
        return replace(self, goal=achieved)


def collect(pools, sheets, seed):
    """Uniform exploration without replacement. Choose goals and actions before scoring."""
    rng = np.random.default_rng(seed)
    episodes = []
    for i, pool in enumerate(pools):
        sheet = sheets[pool["key"]]
        if len(sheet) < 1000:
            raise ValueError("Refusing to penalize misses on a partial sheet")
        matcher = SheetMatcher(sheet)
        n = len(pool["answers"])
        if n < 4 or n % 4:
            raise ValueError("Expected complete groups of four draws")
        goals = [0, 1, 2, 2] * (n // 4)
        for action, goal in zip(rng.permutation(n).tolist(), goals, strict=True):
            chosen = pool["answers"][action]
            hit = matcher.lookup(chosen, mode="strict")
            episodes.append(Episode(i, action, goal, hit[2] if hit else 0))
    return episodes


@lru_cache(maxsize=32768)
def _frequency(text):
    return phrase_zipf(text)


def features(pool):
    """Observable features only. The same array serves every goal and replay policy."""
    answers = pool["answers"]
    question = set(normalize(pool["prompt"]).split())
    names = [normalize(a) for a in answers]
    counts = Counter(names)
    tokens = [set(n.split()) for n in names]
    support = Counter(t for ts in tokens for t in ts)
    rows = []
    for text, name, words, logp in zip(answers, names, tokens, pool["logp"], strict=True):
        length = max(1, len(text))
        rows.append([
            logp if logp is not None else -10., np.log1p(counts[name]), len(text),
            len(name.split()), len(words & question) / max(1, len(words)),
            len(question), _frequency(text), int(not name),
            sum(c.isdigit() for c in text) / length,
            sum(c.isupper() for c in text) / length,
            int(any(c in text for c in "():/")),
            sum(support[t] - counts[name] for t in words) / max(1, len(words)),
        ])
    x = np.asarray(rows, dtype=float)
    # Relative confidence, recurrence, length and word frequency within this prompt.
    local = x[:, [0, 1, 2, 6]]
    relative = (local - local.mean(0)) / np.maximum(local.std(0), 1e-6)
    return np.column_stack((x, relative))


def replay_indices(n, n_relabels, seed, steps, batch_size, her):
    """Both arms see identical original half-batches and equal numbers of updates."""
    if batch_size < 2 or batch_size % 2 or not n or (her and not n_relabels):
        raise ValueError("Need an even batch and a nonempty source for each half")
    shared, extra = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    shape = (steps, batch_size // 2)
    first = shared.integers(n, size=shape)
    second = extra.integers(n_relabels if her else n, size=shape)
    return np.hstack((first, second + (n if her else 0)))


def predict(params, x):
    """Estimate terminal success probabilities for all three goals."""
    z = np.clip((x - params["mean"]) / params["scale"], -5, 5)
    h = np.tanh(z @ params["w1"] + params["b1"])
    return expit(h @ params["w2"] + params["b2"])


def fit(x, originals, relabels, *, her, seed=0, steps=300, batch_size=64, lr=0.003):
    """Fit Q(s, a, g) to binary terminal rewards, updating only the logged action and goal."""
    rng = np.random.default_rng(seed)
    width, hidden = x.shape[-1], 32
    mean = x.mean((0, 1))
    scale = np.maximum(x.std((0, 1)), 1e-6)
    weights = {
        "w1": rng.normal(size=(width, hidden)) / np.sqrt(width),
        "b1": np.zeros(hidden),
        "w2": rng.normal(size=(hidden, len(GOALS))) / np.sqrt(hidden),
        "b2": np.zeros(len(GOALS)),
    }
    data = originals + (relabels if her else [])
    inputs = np.stack([x[e.pool, e.action] for e in data])
    inputs = np.clip((inputs - mean) / scale, -5, 5)
    goals = np.array([e.goal for e in data])
    targets = np.array([e.reward for e in data])
    first = {k: np.zeros_like(v) for k, v in weights.items()}
    second = {k: np.zeros_like(v) for k, v in weights.items()}
    losses = []
    schedule = replay_indices(len(originals), len(relabels), seed, steps, batch_size, her)
    for step, idx in enumerate(schedule, 1):
        z = inputs[idx]
        h = np.tanh(z @ weights["w1"] + weights["b1"])
        logits = h @ weights["w2"] + weights["b2"]
        active = (np.arange(batch_size), goals[idx])
        selected = logits[active]
        losses.append(float(np.mean(np.logaddexp(0, selected) - targets[idx] * selected)))
        dy = np.zeros_like(logits)
        dy[active] = (expit(selected) - targets[idx]) / batch_size
        dh = (dy @ weights["w2"].T) * (1 - h**2)
        grads = {"w1": z.T @ dh, "b1": dh.sum(0), "w2": h.T @ dy, "b2": dy.sum(0)}
        for key, grad in grads.items():
            first[key] = .9 * first[key] + .1 * grad
            second[key] = .999 * second[key] + .001 * grad**2
            m = first[key] / (1 - .9**step)
            v = second[key] / (1 - .999**step)
            weights[key] -= lr * m / (np.sqrt(v) + 1e-8)
    return dict(weights, mean=mean, scale=scale), losses
