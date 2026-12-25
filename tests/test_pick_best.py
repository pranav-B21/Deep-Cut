import pytest

from krillion.prompts import parse_think
from scripts.pick_best import distinct, ratio, read_output, sample_coverage, score_output, summarize_run

SHEET = {"Violin": ("plankton", 10), "Theremin": ("rare", 60), "Nyckelharpa": ("deepcut", 85), "Serpent": ("krillion", 100)}
BIG = SHEET | {f"Filler number {i}": ("deepcut", 85) for i in range(1000)}
THINK = """<think>
Rule: a real instrument
Candidates:
- Serpent | fits: yes | rare
2. Metronome | fits: no | common
- Nyckelharpa | fits: no | rare
- Vuvuzelaphone | fits: yes
</think>
<answer>
Theremin
Violin | fits: yes | common
</answer>"""


def test_think_candidates_and_submission():
    candidates, submitted = parse_think(THINK)
    assert candidates == [("Serpent", True, "rare"), ("Metronome", False, "common"), ("Nyckelharpa", False, "rare"),
                          ("Vuvuzelaphone", True, None)]
    assert submitted == ["Theremin", "Violin"]


@pytest.mark.parametrize("text", [
    "<think>\nRule: x\n- Serpent | fits: yes | rare\nPick: Serpent",
    "<think>\n- Serpent | fits: yes | rare\n<answer>\nSerpent\n</answer>",
    "<think>\n<answer>Serpent</answer>\n</think>",
    "Rule: x\nCandidates:\n- Serpent | fits: yes | rare",
    "<think>Serpent",
])
def test_nothing_inside_think_is_submitted(text):
    assert parse_think(text)[1] == []
    row = score_output(text, "think", SHEET)
    assert row["valid@1"] == row["retry_points"] == row["submitted"] == 0


def test_missing_opening_tag_and_untagged_answer():
    assert parse_think("- Serpent | yes | rare\n</think>\nTheremin") == ([("Serpent", True, "rare")], ["Theremin"])


def test_scores_first_best_random_and_retry():
    row = score_output("<answer>\nBanana\nTheremin\nnyckelharpa\nNyckelharpa\nSerpent\n</answer>", "list3", SHEET)
    assert (row["listed"], row["listed_valid"], row["listed_deepcut+"]) == (3, 2, 1)
    assert (row["valid@1"], row["deepcut+@1"], row["best_deepcut+"], row["retry_points"]) == (0, 0, 1, 60)
    assert row["random_deepcut+"] == pytest.approx(1 / 3)


def test_retries_stop_at_five_but_the_list_does_not():
    row = score_output("\n".join(["a1", "b2", "c3", "d4", "e5", "Serpent"]), "list8", SHEET)
    assert row["retry_points"] == 0 and row["best_deepcut+"] == 1


def test_rule_check_only_counts_large_sheets():
    assert score_output(THINK, "think", SHEET)["fit_labeled"] == 0
    row = score_output(THINK, "think", BIG)
    assert (row["fit_yes_valid"], row["fit_yes"], row["fit_valid"], row["fit_labeled"]) == (1, 2, 2, 4)


def test_think_lists_candidates_and_submissions_once():
    assert read_output(THINK, "think")[1] == ["Theremin", "Violin", "Serpent", "Metronome", "Nyckelharpa", "Vuvuzelaphone"]
    assert distinct(["The Serpent", "serpent", "左边"]) == ["The Serpent", "左边"]


def test_answer_in_another_script_is_still_the_first_guess():
    row = score_output("左边\nSerpent", "list5", SHEET)
    assert row["valid@1"] == 0 and row["listed"] == 2 and row["retry_points"] == 100


def test_run_summary_gate_needs_room_and_time():
    rows = {k: score_output("Theremin\nSerpent", "list5", SHEET) for k in "ab"}
    outputs = [{"seconds": 1.0, "tokens": 5, "max_tokens": 80}] * 2
    result = summarize_run(rows, outputs, rows)
    assert result["gate"] and result["best_minus_first"] == [1, 1, 1] and result["pick_accuracy"] == [0, 0, 0]
    assert result["random_pick_accuracy"] == [0.5, 0.5, 0.5] and result["fit_precision"] is None
    assert not summarize_run(rows, [outputs[0] | {"seconds": 21.0}] * 2, rows)["gate"]
    strong_first = {k: score_output("Serpent", "list5", SHEET) for k in "ab"}
    assert not summarize_run(rows, outputs, strong_first)["gate"]
    assert summarize_run(rows, outputs, None)["gate"] is None


def test_ratio_pools_over_prompts():
    assert ratio({"a": {"x": 1, "y": 1}, "b": {"x": 0, "y": 3}}, "x", "y")[0] == 0.25


def test_independent_sample_coverage():
    assert sample_coverage({"a": {"deepcut+@1": 1 / 32}}, 8)[0] == pytest.approx(8 / 32)
    assert sample_coverage({"a": {"deepcut+@1": 1.0}, "b": {"deepcut+@1": 0.0}}, 16)[0] == 0.5


def test_subcategory_labels_are_not_part_of_the_answer():
    row = score_output("<answer>\n- Serpent | wind\n- Theremin | electronic\n</answer>", "subcat8", SHEET)
    assert (row["gem@1"], row["listed"], row["listed_valid"]) == (1, 2, 2)
