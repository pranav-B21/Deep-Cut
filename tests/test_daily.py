import gzip
import json

import pytest

from krillion.daily import DailyPrompt, compare, day_bootstrap, load_daily, player_uncommon, score_answer, score_rows
from scripts.daily import fingerprint, pending, render

DECODING = {"style": "list", "temp": 0.0, "max_tokens": 80}


def write(path, sheets):
    with gzip.open(path, "wt") as f:
        for (date, rnd, source), answers in sheets.items():
            for a, n in answers.items():
                f.write(json.dumps(dict(mode="daily", game_id=date, round=rnd, prompt="p", answer=a,
                                        source=source, observed_count=n)) + "\n")


def test_load_marks_thin_and_overlapping_prompts(tmp_path):
    path = tmp_path / "d.gz"
    write(path, {("2026-10-01", 1, "official"): {"Alpha": None, "Beta": None},
                 ("2026-11-20", 1, "official"): {"Alpha": None},
                 ("2026-12-01", 1, "popularity"): {"Gamma": 900, "Delta": 100},
                 ("2026-12-01", 2, "popularity"): {"Gamma": 9},
                 ("2026-12-01", 3, "popularity"): {"alpha": 5000, "Delta": 100}})
    prompts = load_daily(path, ["2026-10-01#1"])
    assert {k: p.excluded for k, p in prompts.items()} == {
        "2026-12-01#1": None, "2026-12-01#2": "thin", "2026-12-01#3": "train_overlap"}
    with pytest.raises(ValueError):
        load_daily(path, ["2026-10-02#1"])


def test_score_uses_submission_share_and_unknown_is_not_found():
    p = DailyPrompt("2026-12-01#1", "p", {"Common": 9950, "Edge": 50, "Rare one": 3})
    assert score_answer(p, "common")["uncommon@1"] == 0
    assert score_answer(p, "the rare ones") == {"found@1": 1, "uncommon@1": 1, "share": 3 / 10003}
    assert score_answer(p, "nope") == {"found@1": 0, "uncommon@1": 0, "share": None}


def test_alias_uses_the_sheet_spelling_and_null_stays_unmatched():
    p = DailyPrompt("2026-12-01#1", "p", {"Fennec": 990, "Zuko": 3}, aliases={"Fennec fox": "Fennec", "Desert dog": None})
    assert score_answer(p, "Fennec fox") == {"found@1": 1, "uncommon@1": 0, "share": 990 / 993}
    assert score_answer(p, "Desert dog")["found@1"] == score_answer(p, "Prince Zuko")["found@1"] == 0
    assert player_uncommon(p) == 3 / 993


def test_ci_resamples_days_and_needs_enough_of_them():
    # Prompts within a day agree perfectly, so a prompt-level CI would be too narrow.
    rows = {f"2026-12-{d:02}#{r}": float(d % 2) for d in range(1, 11) for r in range(7)}
    mean, (low, high) = day_bootstrap(rows)
    assert mean == 0.5 and high - low > 0.5
    assert day_bootstrap({k: v for k, v in rows.items() if k < "2026-12-05"})[1] is None


def test_compare_pairs_only_shared_prompts():
    row = lambda x: {"found@1": x}
    scores = {"base": {"2026-12-01#1": row(0.0), "2026-12-02#1": row(1.0)}, "new": {"2026-12-02#1": row(1.0)}}
    result = compare(scores, "base", "found@1")
    assert result["new"]["delta"] == (0.0, None) and result["base"]["delta"] is None


def test_pending_skips_done_and_refuses_changed_or_trained_models():
    prompts = {k: DailyPrompt(k, "p", {}, ex) for k, ex in
               [("2026-12-01#1", None), ("2026-12-02#1", None), ("2026-12-02#2", "thin")]}
    saved = [{"name": "m", "key": "2026-12-01#1", "fingerprint": "x"}]
    spec = {"trained_through": "2026-10-31"}
    assert [p.key for day in pending("m", spec, "x", saved, prompts).values() for p in day] == ["2026-12-02#1"]
    with pytest.raises(SystemExit, match="new name"):
        pending("m", spec, "y", saved, prompts)
    with pytest.raises(SystemExit, match="held out"):
        pending("m", {"trained_through": "2026-12-02"}, "x", saved, prompts)


def test_fingerprint_follows_adapter_and_decoding(tmp_path):
    (tmp_path / "a").mkdir()
    weights = tmp_path / "a/adapters.safetensors"
    weights.write_bytes(b"1")
    spec = {"model": "m", "adapter": "a"}
    first = fingerprint(spec, DECODING, tmp_path)
    assert first != fingerprint(spec, dict(DECODING, temp=0.7), tmp_path)
    weights.write_bytes(b"2")
    assert first != fingerprint(spec, DECODING, tmp_path)


def test_report_leaves_out_excluded_prompts():
    prompts = {"2026-12-01#1": DailyPrompt("2026-12-01#1", "p", {"A thing": 2000}),
               "2026-12-01#2": DailyPrompt("2026-12-01#2", "p", {"B": 1}, "thin")}
    rows = [{"name": "base", "key": k, "answer": "a thing"} for k in prompts]
    scores = score_rows(rows, prompts)
    assert list(scores["base"]) == ["2026-12-01#1"]
    assert "| `base` | 1 | 1 | 100.0 (no CI yet) | - |" in render(scores, prompts, "base", DECODING)
