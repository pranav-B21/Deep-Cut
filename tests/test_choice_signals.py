import numpy as np

from scripts.choice_followup import parse_draw
from scripts.choice_signals import auc, cross_validate, group_key, read_prompt, signals


def _answer(text, score=None):
    hit = None if score is None else {"answer": text, "tier": "x", "score": score}
    return {"text": text, "strict": hit, "semi_strict": hit}


def _row(*lists):
    return {"key": "k", "prompt": "p", "sheet_size": 2000, "completions": [{"answers": x} for x in lists]}


def test_group_key_merges_plurals_only():
    assert group_key("The Otters") == group_key("otter")
    assert group_key("Glass") == "glass"


def test_signals_leave_the_scored_list_out_of_frequency():
    p = read_prompt(_row([_answer("Otter", 85), _answer("Cat", 10)], [_answer("Cat", 10)], [_answer("Cat", 10)]))
    assert p["score"] == {"otter": 85, "cat": 10}
    assert signals(p, "otter", skip=0)["freq"] == 0
    assert signals(p, "cat", skip=0)["freq"] == 1
    assert signals(p, "cat", skip=0)["position"] == 1


def test_lists_are_deduplicated_and_capped():
    p = read_prompt(_row([_answer(x) for x in ("a1", "a1", "b2", "c3", "d4", "e5", "f6")]))
    assert p["lists"] == [["a1", "b2", "c3", "d4", "e5"]]


def test_auc_handles_ties_and_single_class():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert auc([1, 1], [0, 1]) == 0.5
    assert np.isnan(auc([1, 2], [1, 1]))


def test_cross_validation_never_trains_on_the_scored_prompt():
    rows = [{"key": k, "freq": f} for k in "ab" for f in (0.1, 0.9)]
    # The signal points opposite ways in the two prompts, so held-out scores must be reversed for both.
    y = np.array([0, 1, 1, 0], float)
    s = cross_validate(rows, y, rows, ["freq"], {"a": 0, "b": 1})
    assert s[0] > s[1] and s[3] > s[2]


def test_parse_draw_reads_candidates_choice_and_checks():
    text = "<think>\nCandidates: Loquat | Kiwi | kiwi\nChecks: deep | valid | valid\n</think>\n<answer>Loquat</answer>"
    cands, pick, checks = parse_draw(text)
    assert list(cands) == ["loquat", "kiwi"] and pick == "loquat"
    assert checks[0] == ("Loquat", "deep")
    assert parse_draw("no notes")[0] == {}
