"""scripts/evaluate.py must score first answers with the --match-mode it was given.

Before 2026-12-17 first answers were always scored fuzzy, so "Murexography" counted as
the sheet's "Museography" even under --match-mode semi_strict (logbook, Dec 14 zoom-out).
"""

from krillion.match import SheetMatcher
from krillion.reward import RewardConfig, score_list_prompt
from scripts.evaluate import resolve_match_modes, score_prompt

ANSWERS = {"Museography": ("deepcut", 85), "Pasta": ("plankton", 10)}
SAMPLES = ["Murexography", "Pastas", "Museography"]


def test_explicit_mode_applies_to_first_answers_and_lists():
    matcher = SheetMatcher(ANSWERS)
    first_mode, list_mode = resolve_match_modes("semi_strict")
    assert (first_mode, list_mode) == ("semi_strict", "semi_strict")

    r = score_prompt(matcher, "Murexography", SAMPLES, 5, first_mode)
    assert r["valid"] == [False, True, True]
    assert r["greedy_valid"] is False and r["greedy_points"] == 0
    assert r["game_points"] == 10

    config = RewardConfig(match_mode=list_mode)
    lists, greedy_list = score_list_prompt(
        matcher, "Murexography", [(s, None) for s in SAMPLES], config, "sample")
    assert greedy_list["n_invalid"] == 1
    assert lists[0]["n_valid_unique"] == 2


def test_strict_and_fuzzy_are_honored_too():
    matcher = SheetMatcher(ANSWERS)
    strict = score_prompt(matcher, "Pastas", SAMPLES, 5, resolve_match_modes("strict")[0])
    assert strict["valid"] == [False, False, True] and strict["greedy_valid"] is False
    fuzzy = score_prompt(matcher, "Murexography", SAMPLES, 5, resolve_match_modes("fuzzy")[0])
    assert fuzzy["valid"] == [True, True, True] and fuzzy["greedy_points"] == 85


def test_default_keeps_legacy_scoring():
    # No --match-mode: first answers fuzzy, lists strict, as in every run before the fix.
    assert resolve_match_modes(None) == ("fuzzy", "strict")
    matcher = SheetMatcher(ANSWERS)
    r = score_prompt(matcher, "Murexography", SAMPLES, 5)
    assert r["valid"] == [True, True, True] and r["game_points"] == 85
