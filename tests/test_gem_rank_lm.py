import json

import numpy as np
import pytest

import scripts.gem_rank_lm as glm
from scripts.gem_rank import summarize
from scripts.gem_rank_lm import (
    band, band_percentile, candidates, contrast, derangement, lm_metrics, prompt_metrics,
)


def rec(key, gem_lens, gem_scores, d_lens, d_scores, n_tokens=None, norm=None, sheet_size=1000):
    lens = list(gem_lens) + list(d_lens)
    raw = list(gem_scores) + list(d_scores)
    return {
        "key": key,
        "n_gems": len(gem_lens),
        "sheet_size": sheet_size,
        "is_gem": [1] * len(gem_lens) + [0] * len(d_lens),
        "char_len": lens,
        "n_tokens": n_tokens if n_tokens is not None else lens,
        "logprob": raw,
        "norm_logprob": norm if norm is not None else raw,
    }


def test_band_within_width():
    lens = [8, 10, 12, 13, 7] + [10] * 40
    idx = band(lens, 10, width=2, min_size=32)
    assert set(idx) == {0, 1, 2} | set(range(5, 45))


def test_band_fallback_nearest_ties_by_index():
    lens = [1, 50, 20, 21, 19, 30, 19]
    idx = band(lens, 20, width=0, min_size=4)
    # within width: index 2 only -> fallback to 4 nearest: 2 (0), 3 (1), 4 (1), 6 (1)
    assert list(idx) == [2, 3, 4, 6]
    # fewer distractors than min_size: all of them
    assert list(band([1, 100], 50, width=2, min_size=32)) == [0, 1]


def test_band_percentile_ties_half():
    assert band_percentile(0.0, [1.0, -1.0, 0.0, 0.0]) == pytest.approx((1 + 0.5 * 2) / 4)
    assert band_percentile(5.0, [1.0, 2.0]) == 0.0
    assert band_percentile(-5.0, [1.0, 2.0]) == 1.0
    with pytest.raises(ValueError):
        band_percentile(0.0, [])


def test_lm_metrics_min_over_gems_and_band_only():
    # Gem A (len 5) beats nothing in its band; gem B (len 20) beats its whole band.
    d_lens = [5] * 32 + [20] * 32 + [50] * 10
    d_scores = [0.0] * 32 + [-10.0] * 32 + [100.0] * 10  # len-50 distractors outside both bands
    r = rec("k", [5, 20], [-1.0, -5.0], d_lens, d_scores)
    m, info = lm_metrics(r)
    assert m["gem_rank_lm"] == 0.0
    assert m["gem_rank_lm_tok"] == 0.0
    assert info["gem_rank_lm"] == {"band": 32, "fallback": False}
    # Unbanded: best gem (-1) is beaten by gem A's 32 band mates and the 10 long distractors.
    pm, _ = prompt_metrics(r)
    assert pm["percentile"] == pytest.approx(42 / 74)


def test_lm_metrics_token_band_differs_and_norm():
    # Same chars, different token counts: the token band isolates 32 distractors with n_tokens 3.
    d_lens = [10] * 64
    d_tok = [3] * 32 + [6] * 32
    d_raw = [-2.0] * 32 + [-1.0] * 32  # 3-token ones below gem, 6-token ones above gem
    r = rec("k", [10], [-1.5], d_lens, d_raw, n_tokens=[3] + d_tok,
            norm=[-0.5] + [x / t for x, t in zip(d_raw, d_tok)])
    m, info = lm_metrics(r)
    assert m["gem_rank_lm"] == pytest.approx(0.5)
    assert m["gem_rank_lm_tok"] == 0.0
    # Per token: gem -0.5; 3-tok -0.667 (below), 6-tok -0.167 (above).
    assert m["norm_gem_rank_lm"] == pytest.approx(0.5)
    assert m["norm_gem_rank_lm_tok"] == 0.0
    assert info["gem_rank_lm_tok"]["band"] == 32


def test_lm_metrics_fallback_flag_and_no_tokens():
    r = rec("k", [10], [0.0], [30] * 40 + [10] * 5, [1.0] * 45)
    r["n_tokens"] = None
    m, info = lm_metrics(r)
    assert set(m) == {"gem_rank_lm", "norm_gem_rank_lm"}
    assert info["gem_rank_lm"] == {"band": 32, "fallback": True}
    assert m["gem_rank_lm"] == 1.0


def test_prompt_metrics_rejects_bad_layout():
    r = rec("k", [10], [0.0], [10] * 40, [1.0] * 40)
    r["is_gem"] = [0, 1] + [0] * 39
    with pytest.raises(ValueError):
        prompt_metrics(r)
    r = rec("k", [10], [float("nan")], [10] * 40, [1.0] * 40)
    with pytest.raises(ValueError):
        prompt_metrics(r)


def test_derangement_no_fixed_points_deterministic():
    keys = [f"2026-08-{d:02d}#{r}" for d in range(1, 13) for r in range(1, 8)]
    m1 = derangement(keys, seed=0)
    m2 = derangement(list(reversed(keys)), seed=0)
    assert m1 == m2
    assert set(m1) == set(keys) and set(m1.values()) == set(keys)
    assert all(k != v for k, v in m1.items())
    assert derangement(keys, seed=1) != m1
    assert derangement(["a", "b"]) == {"a": "b", "b": "a"}
    with pytest.raises(ValueError):
        derangement(["a"])


def test_derangement_avoids_identical_texts():
    keys = ["a", "b", "c", "d"]
    texts = {"a": "Fruits", "b": "fruits!", "c": "Rivers", "d": "Birds"}
    for seed in range(20):
        m = derangement(keys, seed=seed, texts=texts)
        assert all(texts[k].lower().strip("!") != texts[v].lower().strip("!") for k, v in m.items())


def test_contrast_matches_gem_rank_summarize():
    rng = np.random.default_rng(1)
    a = {f"k{i}": {"percentile": float(rng.random())} for i in range(30)}
    b = {f"k{i}": {"percentile": float(rng.random())} for i in range(30)}
    assert contrast([a], [1], ["percentile"])["percentile"]["median"] == pytest.approx(
        summarize(a)["percentile"])
    assert contrast([a, b], [1, -1], ["percentile"])["percentile"]["median"] == pytest.approx(
        summarize(a, b)["percentile"])


def test_contrast_paired_and_did_math():
    a = {"k1": {"m": 0.2}, "k2": {"m": 0.4}, "k3": {"m": 0.6}}
    b = {"k1": {"m": 0.3}, "k2": {"m": 0.5}, "k3": {"m": 0.7}}
    d = contrast([a, b], [1, -1], ["m"])["m"]
    # Constant per-prompt shift: every resample gives exactly -0.1.
    assert d["median"] == pytest.approx([-0.1, -0.1, -0.1])
    assert d["mean"] == pytest.approx([-0.1, -0.1, -0.1])
    did = contrast([a, b, b, a], [1, -1, -1, 1], ["m"])["m"]
    assert did["mean"] == pytest.approx([-0.2, -0.2, -0.2])
    one = contrast([a], [1], ["m"])["m"]
    assert one["median"][0] == pytest.approx(0.4) and one["mean"][0] == pytest.approx(0.4)
    assert one["mean"][1] <= 0.4 <= one["mean"][2]
    with pytest.raises(ValueError):
        contrast([a, {"k1": {"m": 0}}], [1, -1], ["m"])


def test_candidates_match_gem_rank_sampling():
    import random
    sheet = {f"ans{i}": ("deepcut", 85) for i in range(50)}
    sheet["Gem"] = ("krillion", 100)
    gems, sample = candidates(sheet, "2026-08-01#1", cap=10, seed=0)
    assert gems == ["Gem"]
    others = sorted(a for a in sheet if a != "Gem")
    assert sample == random.Random("0/2026-08-01#1").sample(others, 10)


def test_compare_from_scores_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(glm, "ROOT", tmp_path)
    monkeypatch.setattr(glm, "git_commit", lambda: "test")
    (tmp_path / "results").mkdir()

    def write(name, shift):
        with (tmp_path / "results" / f"{name}.scores.jsonl").open("w") as f:
            for i in range(6):
                d_scores = [float(j % 7) for j in range(40)]
                f.write(json.dumps(rec(f"k{i}", [10], [3.0 + shift], [10] * 40, d_scores)) + "\n")

    write("a", 2.5)  # gem above more distractors -> lower percentile
    write("b", 0.0)
    glm.compare(["a", "b"], "a_vs_b")
    out = json.loads((tmp_path / "results" / "a_vs_b.summary.json").read_text())
    delta = out["delta"]["gem_rank_lm"]["median"][0]
    pa = out["by_run"]["a"]["gem_rank_lm"]["median"][0]
    pb = out["by_run"]["b"]["gem_rank_lm"]["median"][0]
    assert delta == pytest.approx(pa - pb) and delta < 0
    capsys.readouterr()

    # Different candidate sets are refused.
    with (tmp_path / "results" / "c.scores.jsonl").open("w") as f:
        for i in range(6):
            f.write(json.dumps(rec(f"k{i}", [11], [3.0], [10] * 40, [0.0] * 40)) + "\n")
    with pytest.raises(SystemExit):
        glm.compare(["a", "c"], None)
