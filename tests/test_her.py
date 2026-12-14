import numpy as np
import pytest

from krillion.her import Episode, collect, features, fit, predict, replay_indices


@pytest.mark.parametrize("goal,points,reward,new_goal", [
    (2, 85, 0, 1), (2, 60, 0, 0), (1, 10, 0, 0), (2, 0, 0, None),
    (2, 100, 1, None), (1, 100, 1, None), (0, 10, 1, None), (1, 85, 1, None),
])
def test_relabel(goal, points, reward, new_goal):
    episode = Episode(2, 3, goal, points)
    relabeled = episode.hindsight()
    assert episode.reward == reward
    if new_goal is None:
        assert relabeled is None
    else:
        assert relabeled == Episode(2, 3, new_goal, points)
        assert relabeled.reward == 1
        assert episode.goal == goal


def test_outcomes_do_not_influence_exploration_or_features():
    pool = dict(key="x", prompt="Fruit", answers=["Apple", "Pear", "Unknown", "Melon"], logp=[-2.]*4)
    answers = {str(i): ("rare", 60) for i in range(1000)}
    with pytest.raises(ValueError):
        collect([pool], {"x": {}}, 4)
    first = collect([pool], {"x": answers}, 4)
    answers["Pear"] = ("krillion", 100)
    second = collect([pool], {"x": answers}, 4)
    assert [(e.goal, e.action) for e in first] == [(e.goal, e.action) for e in second]
    assert {e.action for e in second} == set(range(4))
    assert [e.action for e in second if e.points] == [1]
    np.testing.assert_array_equal(features(pool), features(dict(pool, scores=[1, 2, 3, 4])))


def test_paired_sampling_and_goal_heads():
    a, b = [replay_indices(40, 11, 2, 20, 64, flag) for flag in (False, True)]
    np.testing.assert_array_equal(a[:, :32], b[:, :32])
    assert a.max() < 40 and 40 <= b[:, 32:].min() and b.max() < 51

    # The same candidate can succeed for Deep Cut and fail for gem.
    x = np.array([[[1.], [-1.]]])
    originals = [Episode(0, 0, 2, 85), Episode(0, 1, 1, 0), Episode(0, 1, 2, 100)]
    relabeled = [originals[0].hindsight()]
    params, losses = fit(x, originals, relabeled, her=True)
    scores = predict(params, x)[0]
    assert np.isfinite(losses).all() and losses[-1] < losses[0]
    assert scores[0, 1] > scores[1, 1] and scores[1, 2] > scores[0, 2]


def test_evaluation_keeps_unreachable_prompts_in_denominator():
    from scripts.her_eval import evaluate
    pools = [dict(key=k, answers=["Apple", "Pear"]) for k in ("a", "b")]
    sheets = {"a": {"Pear": ("deepcut", 85)}, "b": {"Apple": ("rare", 60)}}
    actions = {"her": np.ones((2, 3), dtype=int), "ordinary": np.zeros((2, 3), dtype=int)}
    result = evaluate(pools, sheets, actions, "semi_strict")
    assert result["her"]["deepcut"]["hits"] == 1
    assert result["her"]["deepcut"]["conversion"] == 1
    assert result["her"]["deepcut"]["deepcut+@1"][0] == .5
    assert result["her"]["gem"]["conversion"] is None
    assert result["her_minus_ordinary"]["deepcut"]["deepcut+@1"][0] == .5
    assert result["her_minus_ordinary"]["deepcut"]["valid@1"][0] == 0
    assert result["deepcut_gained_lost"] == [1, 0]


def test_pool_validation_rejects_leakage(tmp_path, monkeypatch):
    from scripts import her_train
    import hashlib
    import json
    monkeypatch.setattr(her_train, "RESULTS", tmp_path)
    candidate = dict(key="devkey", prompt="Fruit", answers=["Apple"]*32, logp=[-1.]*32)
    raw = json.dumps(candidate).encode()
    (tmp_path / "p.jsonl").write_bytes(raw)
    (tmp_path / "p.summary.json").write_text(json.dumps(dict(split="dev", sha256=hashlib.sha256(raw).hexdigest())))
    with pytest.raises(ValueError, match="provenance"):
        her_train.load_pools("p", "train", ["devkey"], {"devkey": "Fruit"})
    with pytest.raises(ValueError, match="canonical"):
        her_train.load_pools("p", "dev", ["wrongkey"], {"devkey": "Fruit"})
    assert her_train.load_pools("p", "dev", ["devkey"], {"devkey": "Fruit"})[0] == [candidate]


def test_her_can_never_make_an_unobserved_gem():
    for g in range(3):
        for points in [0, 10, 15, 30, 60, 85, 100]:
            e = Episode(0, 2, g, points)
            r = e.hindsight()
            if r:
                assert r.goal < g and r.goal < 2 and e.reward == 0
                assert (r.pool, r.action, r.points, r.reward) == (0, 2, points, 1)
