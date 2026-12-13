import itertools
import random

import pytest

from krillion.player import Candidate, ValidityModel, choose, collect_candidates, expected_score, order_by


def cand(name, p, v, pos=0, freq=0.1, level="unseen"):
    c = Candidate(name, name.lower(), freq, pos, level=level)
    c.p_valid, c.value = p, v
    return c


def test_collect_candidates_counts_agreement_and_keeps_model_order():
    completions = [
        "<answer>\n- Jaguar\n- Tapir\n</answer>",
        "<answer>\n- tapir\n- Hoatzin\n- Tapir\n</answer>",
        "<answer>Jaguar</answer>\n<answer>Margay</answer>",
        "",
    ]
    cands = collect_candidates(completions)
    assert [c.norm for c in cands] == ["jaguar", "tapir", "hoatzin", "margay"]
    freq = {c.norm: c.freq for c in cands}
    assert freq["jaguar"] == freq["tapir"] == 0.5  # duplicates within one completion count once
    assert freq["hoatzin"] == 0.25


@pytest.mark.parametrize("seed", range(20))
def test_choose_matches_brute_force(seed):
    rng = random.Random(seed)
    cands = [cand(f"c{i}", rng.random(), rng.choice([10, 30, 60, 85, 100]) * rng.random()) for i in range(6)]
    for k in (1, 2, 3):
        best = max(
            expected_score(list(p))
            for r in range(1, k + 1)
            for p in itertools.permutations(cands, r)
        )
        assert expected_score(choose(cands, k)) == pytest.approx(best)


def test_choose_trades_rarity_against_risk():
    safe_common = cand("Lion", 0.95, 10)
    risky_rare = cand("Margay", 0.5, 85)
    made_up = cand("Velvet Boy", 0.02, 85)
    assert [c.text for c in choose([safe_common, risky_rare, made_up], 1)] == ["Margay"]
    # With a second attempt, fall back to the safe answer after the rare one.
    assert [c.text for c in choose([safe_common, risky_rare, made_up], 2)] == ["Margay", "Lion"]


def test_order_by_baselines():
    a, b = cand("A", 0.5, 50, pos=1, freq=0.9), cand("B", 0.5, 50, pos=0, freq=0.1)
    assert [c.text for c in order_by("model", [a, b], 2)] == ["B", "A"]
    assert [c.text for c in order_by("consensus", [a, b], 2)] == ["A", "B"]


def test_validity_model_learns_per_cell():
    m = ValidityModel(strength=1.0)
    good = cand("x", 0, 0, freq=0.6, level="related")
    bad = cand("y", 0, 0, freq=0.0, level="unseen")
    m.update([(good, 30)] * 20 + [(bad, 0)] * 20)
    assert m.p(good) > 0.9 > 0.1 > m.p(bad)
    # Points-if-accepted move from the sheet-based prior toward what this cell really scored.
    assert m.value(good, prior=85) == pytest.approx((20 * 30 + 85) / 21)
    assert m.value(bad, prior=85) == pytest.approx(85)
    frozen = m.copy()
    m.update([(bad, 60)] * 50)
    assert frozen.p(bad) < 0.1 < m.p(bad)
