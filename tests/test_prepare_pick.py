import json
from collections import Counter

import pytest

import scripts.prepare_pick as pp
from krillion.generation import prompt_ids
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list, parse_pick
from scripts import score_pick

SCORES = {"common": 10, "rare": 60, "deep": 85, "gem": 100}


def ans(text, tier=None, sheet=None):
    return {"text": text, "strict": None,
            "semi_strict": {"answer": sheet or text, "tier": tier, "score": SCORES[tier]} if tier else None}


def row(lists, key="2026-10-01#1", size=2000, adapter="adapters/pick8_fold_a", n=8):
    return {"key": key, "prompt": "Name a tool", "sheet_size": size, "adapter": adapter, "max_guesses": n,
            "completions": [{"raw": "", "answers": x} for x in lists]}


LIST = [ans("Hammer", "common"), ans("Banana"), ans("Adze", "deep"), ans("Froe", "deep"), ans("Saw", "rare")]


def cands(*items):
    return [{"text": t, "group": t.lower(), "score": s} for t, s in items]


def test_overlapping_sheets_stay_in_one_half():
    answers = {"small": {"a", "b"}, "big": {"a", *"cdefgh"}, "far": {"x", "y"}, "chain": {"b", "z", "q", "r"}}
    groups = pp.overlap_groups(answers)
    assert groups == [["big", "chain", "small"], ["far"]]  # big and chain share nothing, but both hold half of small


def test_folds_are_balanced_and_refuse_a_giant_group():
    folds = pp.split_folds([[f"k{i}"] for i in range(9)] + [["x", "y", "z"]], 0)
    assert sorted(map(len, folds.values())) == [6, 6]
    assert not set(folds["a"]) & set(folds["b"])
    with pytest.raises(SystemExit):
        pp.split_folds([[f"k{i}" for i in range(9)], ["x"]], 0)


def test_pick_takes_best_tier_then_rarest_repeated_word():
    c = cands(("house", 85), ("nyckelharpa", 85), ("saw", 60), ("wrong", 0))
    pick, rest = pp.choose(c, Counter({"house": 9, "nyckelharpa": 4, "saw": 12, "wrong": 16}), 4)
    assert pick["text"] == "nyckelharpa"
    assert [x["text"] for x in rest] == ["saw", "house"]  # most repeated first, never the off-sheet answer
    # Below the repeat limit the rare word doesn't qualify; with none qualifying, the most repeated of the tier wins.
    assert pp.choose(c, Counter({"house": 9, "nyckelharpa": 3, "saw": 12}), 4)[0]["text"] == "house"
    assert pp.choose(c, Counter({"house": 1, "nyckelharpa": 3, "saw": 12}), 4)[0]["text"] == "nyckelharpa"
    assert pp.choose(cands(("wrong", 0)), Counter(), 4) is None


def test_lists_drop_repeats_and_two_spellings_of_one_sheet_answer():
    lists = pp.read_lists(row([[ans("Saw", "rare"), ans("saws", "rare", "Saw"), ans("Hand saw", "rare", "Saw"), ans("Awl")]]))
    assert [c["text"] for c in lists[0]] == ["Saw", "Awl"]


def test_arms_submit_the_same_text_and_only_pick_shows_wrong_candidates():
    example, = pp.prompt_examples(row([LIST] * 4), 0)
    direct, pick = pp.to_rows(example)
    direct_text, pick_text = direct["messages"][-1]["content"], pick["messages"][-1]["content"]
    assert pick_text.endswith(direct_text)
    shown, submitted = parse_pick(pick_text)
    assert sorted(shown) == sorted(a["text"] for a in LIST)
    assert submitted == parse_final_list(direct_text) and "Banana" not in submitted
    assert set(submitted) <= set(shown)
    assert direct["messages"][1] == pick["messages"][1]
    assert direct["messages"][0] != pick["messages"][0]


def test_example_limits():
    other = [ans("Hammer", "common"), ans("Banana"), ans("Rake", "rare"), ans("Pear"), ans("Fig")]
    bad = [ans(f"wrong {i}") for i in range(6)]
    picks = [e["submit"][0]["text"] for e in pp.prompt_examples(row([other, LIST, LIST, bad, LIST[:3]]), 0)]
    assert len(picks) == 2 and picks[0] in ("Adze", "Froe") and picks[1] == "Rake"  # different picks, Deep Cuts first
    assert len(pp.prompt_examples(row([other, LIST], key="2026-07-20#1"), 0)) == 1
    assert pp.prompt_examples(row([bad]), 0) == []


def test_training_prompt_matches_the_evaluation_prompt():
    class Tokenizer:
        def apply_chat_template(self, chat, **_):
            return chat

    direct, pick = pp.to_rows(pp.prompt_examples(row([LIST]), 0)[0])
    assert prompt_ids(Tokenizer(), "Name a tool", "list") == direct["messages"][:-1]
    assert prompt_ids(Tokenizer(), "Name a tool", "pick") == pick["messages"][:-1]


def write_pools(tmp_path, a_key="2026-10-02#1", a_adapter="adapters/pick8_fold_a", n=8):
    (tmp_path / "keys_a.json").write_text(json.dumps([f"2026-10-01#{i}" for i in range(9)]))
    (tmp_path / "keys_b.json").write_text(json.dumps([f"2026-10-02#{i}" for i in range(9)]))
    pools = {"a": [row([LIST] * 4, a_key, adapter=a_adapter, n=n)] + [row([LIST] * 4, f"2026-10-02#{i}") for i in range(2, 6)],
             "b": [row([LIST] * 4, f"2026-10-01#{i}", adapter="adapters/pick8_fold_b") for i in range(5)]}
    for name, rows in pools.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return ["build", "--folds", str(tmp_path), "--pool-a", str(tmp_path / "a.jsonl"), "--pool-b", str(tmp_path / "b.jsonl"),
            "--monitor", "2", "--output", str(tmp_path / "out")]


def test_build_writes_matched_arms(tmp_path):
    pp.main(write_pools(tmp_path))
    for part in ("train", "valid"):
        direct, pick = ([json.loads(x)["messages"] for x in (tmp_path / "out" / arm / f"{part}.jsonl").open()]
                        for arm in ("direct", "pick"))
        assert len(direct) == len(pick) > 0
        assert all(p[-1]["content"].endswith(d[-1]["content"]) for d, p in zip(direct, pick, strict=True))
    stats = json.loads((tmp_path / "out/stats.json").read_text())
    assert stats["train"]["prompts"] == 8 and stats["train"]["big_sheet_with_off_sheet_candidate"] == stats["train"]["examples"]
    with pytest.raises(SystemExit):  # never overwrites
        pp.main(["build", "--folds", ".", "--pool-a", ".", "--pool-b", ".", "--output", str(tmp_path / "out")])


@pytest.mark.parametrize("bad", [{"a_key": "2026-10-01#7"}, {"a_adapter": "adapters/pick8_fold_b"}, {"n": 5}])
def test_build_refuses_lists_from_a_model_that_saw_the_prompt(tmp_path, bad):
    with pytest.raises(SystemExit):
        pp.main(write_pools(tmp_path, **bad))


def test_score_reads_candidates_and_submission():
    matcher = SheetMatcher({"Hammer": ("plankton", 10), "Adze": ("deepcut", 85)})
    text = "<think>\n- Adze\n- Hammer\n- Banana\n- adze\n</think>\n<answer>\n- Banana\n- Hammer\n</answer>"
    s = score_pick.score_text(text, matcher)
    assert (s["valid@1"], s["coverage"], s["retry_points"], s["listed"], s["pick_was_listed"]) == (False, True, 10, 3, True)
    assert s["random_deepcut+"] == pytest.approx(1 / 3)
    cut = score_pick.score_text("<think>\n- Adze\n- Ham", matcher)
    assert not cut["submitted"] and not cut["valid@1"] and cut["coverage"]
    direct = score_pick.score_text("<answer>\n- Adze\n</answer>", matcher)
    assert direct["deepcut+@1"] and direct["listed"] == 0


@pytest.mark.parametrize("dc,valid,room,choosing,expected", [
    ([.05, .01, .1], [-.01, -.05, .03], [.2, .1, .3], [.1, .05, .2], "pass"),
    ([.05, .01, .1], [-.03, -.05, .03], [.2, .1, .3], [.1, .05, .2], "fail: stop"),
    ([.02, -.01, .1], [0, 0, 0], [.2, .1, .3], [.01, -.02, .04], "fail: enough"),
    ([.02, -.01, .1], [0, 0, 0], [.05, .0, .1], [.01, -.02, .04], "fail: stop"),
])
def test_verdict(dc, valid, room, choosing, expected):
    assert score_pick.verdict({"deepcut+@1": dc, "valid@1": valid}, room, choosing).startswith(expected)


def test_compare_is_paired_by_prompt():
    matcher = SheetMatcher({"Hammer": ("plankton", 10), "Adze": ("deepcut", 85)})
    good = score_pick.score_text("<think>\n- Adze\n- Hammer\n</think>\n<answer>\n- Adze\n</answer>", matcher)
    plain = score_pick.score_text("<answer>\n- Hammer\n</answer>", matcher)
    as_rows = lambda s: {k: {f: float(v) for f, v in s.items()} for k in "abc"}
    result = score_pick.compare(as_rows(good), as_rows(plain))
    assert result["pick_minus_direct"]["deepcut+@1"] == [1, 1, 1] and result["gate_4"] == "pass"
    assert result["pick_accuracy"] == 1 and result["random_pick_accuracy"] == 0.5
