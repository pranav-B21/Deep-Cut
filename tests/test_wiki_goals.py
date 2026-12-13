from collections import Counter

import pytest

from krillion import wiki_goals
from krillion.wiki_goals import GOALS, Search, chat, explore, search
from scripts.eval_wiki_goals import score


class FakeWiki:
    def list_links(self, title):
        return title, ["Pear", "The Pear", "", "x" * 71] + [f"Fruit {i}" for i in range(48)], []


def test_shared_prefix_seed_budget_and_no_repeats(monkeypatch):
    state = search(FakeWiki(), "Fruit", "k", 3)
    assert state == search(FakeWiki(), "Fruit", "k", 3)
    assert state != search(FakeWiki(), "Fruit", "k", 4)
    assert len(state.initial) == 8
    assert len(state.remaining) == 41
    monkeypatch.setattr(wiki_goals, "phrase_zipf", lambda t: 4 if t == state.remaining[-1] else 1)
    assert state.followup("A")[0] == state.remaining[-1]
    assert state.followup("fixed") == state.remaining[:12]
    for action in ["A", "B", "C", "fixed"]:
        assert len(set(state.initial + state.followup(action))) == 20
    with pytest.raises(ValueError):
        state.followup("bogus")


def test_policy_sees_goal_and_observations_without_sheet():
    state = Search("Fruit", ("Apple",), ("Pear", "Banana"))
    plans = [" A", "B", "?"]
    calls = []

    def generate(chats, n):
        calls.append(chats)
        if n == 2:
            return plans
        return ["Pear"] * len(chats)

    rows = explore({"one": ("A fruit", state)}, generate)
    assert len(rows) == 9
    assert [len(c) for c in calls] == [3, 9]
    for goal, c in zip(GOALS, calls[0], strict=True):
        assert GOALS[goal] in c[0]["content"]
        assert "Apple" in c[1]["content"]
    assert [r["action"] for r in rows if r["mode"] == "adaptive"] == ["A", "B", "fixed"]
    assert all(not row["titles"] for row in rows if row["mode"] == "direct")
    assert calls[1][-1] == calls[1][-2]
    assert Counter(len(row["titles"]) for row in rows) == {0: 3, 3: 6}
    assert "Apple" not in chat("A fruit", "gem")[1]["content"]


def test_paired_scores_use_only_first_submission():
    cases = {"p": ("Fruit", Search("Fruit", ("Pear",), ()))}
    def generate(chats, tokens):
        if tokens == 2:
            return ["A", "B", "C"]
        return ["Wrong\nPear", "Pear", "Apple"] * 3

    rows = explore(cases, generate)
    metrics, changed = score(rows, {"p": {"Pear": ("deepcut", 85), "Apple": ("krillion", 100)}})
    assert changed == 1
    for goal in GOALS:
        assert metrics[goal]["direct"]["valid@1"][0] == 0
        assert metrics[goal]["fixed"]["from_titles"][0] == 1
        assert metrics[goal]["adaptive"]["from_titles"][0] == 0
        assert metrics[goal]["adaptive_minus_fixed"]["points"] == [15, 15, 15]
        assert metrics[goal]["adaptive_minus_fixed"]["gem@1"][0] == 1


def test_blind_plan_and_title_coverage():
    from krillion.match import SheetMatcher
    from scripts.wiki_goal_diagnostics import coverage

    seen = chat("A fruit", "deepcut", ("Pear",), plan=True)
    blind = chat("A fruit", "deepcut", plan=True)
    assert seen[0] == blind[0]
    assert "Pear" in seen[1]["content"] and "Pear" not in blind[1]["content"]
    matcher = SheetMatcher({"Pear": ("deepcut", 85), "Apple": ("krillion", 100)})
    assert coverage(matcher, ["Pears"])["valid"] == 0
    assert coverage(matcher, ["Pear"]) == {"valid": 1, "deepcut": 1, "gem": 0}
    assert coverage(matcher, ["Apple", "Pear"]) == {"valid": 1, "deepcut": 1, "gem": 1}
