"""Two-step, goal-conditioned Wikipedia search. No sheet access in the policy."""

from __future__ import annotations

import random
from dataclasses import dataclass

from krillion.match import normalize
from krillion.tools import phrase_zipf

GOALS = {
    "valid": "Maximize acceptance. Prefer an unmistakably correct, familiar answer.",
    "deepcut": "Aim for a Deep Cut (85+). Find a genuinely uncommon answer that clearly fits.",
    "gem": "Aim for the single 100-point gem. Pick a quirky, memorable obscure answer an editor would love.",
}
ACTIONS = {"A": "familiar", "B": "uncommon", "C": "obscure"}
INITIAL = 8
FOLLOWUP = 12


@dataclass(frozen=True)
class Search:
    source: str
    initial: tuple[str, ...]
    remaining: tuple[str, ...]

    def followup(self, action):
        """A fixed draw stays in shuffled order. Other actions prioritize one frequency band."""
        if action not in (*ACTIONS, "fixed"):
            raise ValueError(action)
        if action == "fixed":
            return self.remaining[:FOLLOWUP]
        # Stable sort preserves the seeded random order within a band.
        def priority(title):
            z = phrase_zipf(title)
            band = "A" if z >= 3.8 else "B" if z >= 2.0 else "C"
            return band != action

        return tuple(sorted(self.remaining, key=priority)[:FOLLOWUP])


def search(wiki, topic, key, seed):
    source, links, _ = wiki.list_links(topic)
    unique = {}
    for title in links:
        name = normalize(title)
        if name and len(title) <= 70:
            unique.setdefault(name, title)
    pool = list(unique.values())
    random.Random(f"{seed}/{key}").shuffle(pool)
    return Search(source, tuple(pool[:INITIAL]), tuple(pool[INITIAL:]))


def chat(prompt, goal, titles=(), *, plan=False):
    system = f"Play Krillion. {GOALS[goal]} Obey all question constraints."
    user = prompt
    if titles:
        user += "\nWikipedia links (some unrelated): " + " | ".join(titles)
    if plan:
        user += (
            "\nConsidering these results and your goal, which names should the next search explore? "
            "A familiar, B uncommon but recognizable, C extremely obscure or specialized. "
            "Reply with one letter only."
        )
    else:
        if titles:
            user += "\nYou may use your own knowledge if the links are poor fits."
        user += "\nGive one real answer only. No explanation."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def explore(cases, generate):
    """Use the same model, goals, initial batch and final prompt in both search arms."""
    tasks = [(key, goal, prompt, state) for key, (prompt, state) in cases.items() for goal in GOALS]
    plans = generate([chat(p, g, s.initial, plan=True) for _, g, p, s in tasks], 2)
    rows, requests = [], []
    for (key, goal, prompt, state), plan in zip(tasks, plans, strict=True):
        action = plan.strip().upper()[:1]
        if action not in ACTIONS:
            action = "fixed"
        for mode in ("direct", "fixed", "adaptive"):
            choice = action if mode == "adaptive" else "fixed"
            titles = () if mode == "direct" else state.initial + state.followup(choice)
            requests.append(chat(prompt, goal, titles))
            rows.append(dict(key=key, goal=goal, mode=mode, titles=titles,
                             action=action if mode == "adaptive" else None,
                             source=state.source if titles else None))
    for row, text in zip(rows, generate(requests, 24), strict=True):
        row["response"] = text
    return rows
