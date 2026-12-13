import json
import pytest

from scripts.audit_training import audit
from scripts.dev_control import score, summarize
from scripts.prepare_dev import partition


def test_cutoff_and_overlap_boundary():
    answers = {"2026-10-17#1": {"abc", "def"}, "2026-10-18#1": {"def", "ghi"},
               "2026-10-19#1": {"ghi", "jkl", "def"}}
    assert partition(answers, answers) == {"train": ["2026-10-17#1"], "dev": ["2026-10-19#1"],
                                          "dropped_near_duplicates": ["2026-10-18#1"]}


def test_training_filter_removes_held_and_ambiguous_prompts():
    parts = {"train": ["a#1", "b#1"], "dev": ["c#1", "d#1"]}
    rows = [json.dumps(dict(mode="daily", game_id=key, round=1, tier="krillion",
                            prompt=prompt, answer="abc")) for key, prompt in zip("abcd", "ABCB")]
    lines = [json.dumps({"messages": [{}, {"content": prompt}, {"content": "abc"}]})
             for prompt in "ABC"]
    counts, selected = audit(rows, lines, parts)
    assert selected == lines[:1]
    assert counts["dev"] == counts["ambiguous_or_missing"] == counts["clean_first_gem_matches"] == 1


def test_first_answer_only_separate_recall():
    answers = {"alpha": ("krillion", 100), "beta": ("schooler", 30)}
    results = score(["<answer>beta\nalpha</answer>"] * 31 + ["alpha"], answers)
    assert results == {"gem@1": 1/32, "gem_recall@32": 1, "valid@1": 1, "deepcut+@1": 1/32}
    assert score(["unknown\nalpha"], answers)["gem@1"] == 0


def test_paired_differences_align_by_prompt():
    rows = {"a": {"x": 1.0}, "b": {"x": 0.0}}
    assert summarize(rows, dict(reversed(rows.items()))) == {"x": [0, 0, 0]}
    with pytest.raises(ValueError):
        summarize(rows, {"a": {"x": 1.0}})
