import json

import pytest

from scripts.gem_rank import rank_metrics, summarize
from scripts.prepare_dpo import build_pairs


def test_rank_metrics_exact_and_ties():
    m = rank_metrics([0.0], [-1.0, -2.0, -3.0, -4.0], sheet_size=100)
    assert m["percentile"] == 0.0
    assert m["mrr"] == 1.0
    assert m["recall@10"] == 1
    assert m["recall@100"] == 1

    m_mid = rank_metrics([-2.0], [-1.0, -2.0, -3.0, -4.0], sheet_size=101)
    assert m_mid["percentile"] == pytest.approx(1.5 / 4.0)
    assert m_mid["recall@10"] == 0
    assert m_mid["recall@100"] == 1


def test_rank_summarize_paired_delta():
    a = {"k1": {"percentile": 0.2, "mrr": 0.5}, "k2": {"percentile": 0.4, "mrr": 0.1}}
    b = {"k1": {"percentile": 0.3, "mrr": 0.2}, "k2": {"percentile": 0.5, "mrr": 0.1}}
    delta = summarize(a, b)
    assert delta["percentile"][0] == pytest.approx(-0.1)
    assert delta["mrr"][0] == pytest.approx(0.15)


def test_build_pairs_respects_tiers_and_formatting():
    keys = ["2026-08-01#1"]
    prompts = {"2026-08-01#1": "A fruit"}
    sheets = {
        "2026-08-01#1": {
            "Jabuticaba": ("krillion", 100),
            "Ackee": ("deepcut", 85),
            "Durian": ("deepcut", 85),
            "Kumquat": ("rare", 60),
            "Apple": ("plankton", 10),
            "Tomato": ("tooclever", 15),
        }
    }
    pairs, counts = build_pairs(
        keys, prompts, sheets,
        style="gem", gem_vs_deepcut=2, gem_vs_common=2, gem_vs_mid=1, deepcut_vs_common=1, seed=0,
    )
    assert counts["gem_vs_deepcut"] == 2
    assert counts["gem_vs_common"] == 2
    assert counts["gem_vs_mid"] == 1
    assert counts["deepcut_vs_common"] == 1
    assert len(pairs) == 6
    assert all(p["chosen"] != p["rejected"] for p in pairs)
    assert all(p["chosen_raw"] == "Jabuticaba" for p in pairs if p["pair_type"].startswith("gem_vs_"))


def test_dpo_simpo_loss_finite_and_directional():
    import mlx.core as mx
    from scripts.dpo_train import dpo_simpo_loss

    # Chosen beats rejected relative to reference -> low loss, acc = 1
    loss_good, _, acc_good, margin_good = dpo_simpo_loss(
        mx.array([-2.0, -3.0]), mx.array([-6.0, -7.0]),
        mx.array([-4.0, -5.0]), mx.array([-4.0, -5.0]),
        algo="dpo", beta=0.1, sft_weight=0.1, chosen_avg_logp=mx.array([-1.0, -1.5]),
    )
    loss_bad, _, acc_bad, margin_bad = dpo_simpo_loss(
        mx.array([-6.0, -7.0]), mx.array([-2.0, -3.0]),
        mx.array([-4.0, -5.0]), mx.array([-4.0, -5.0]),
        algo="dpo", beta=0.1, sft_weight=0.1, chosen_avg_logp=mx.array([-3.0, -3.5]),
    )
    mx.eval(loss_good, loss_bad, acc_good, acc_bad, margin_good, margin_bad)
    assert float(acc_good.item()) == 1.0
    assert float(acc_bad.item()) == 0.0
    assert float(loss_good.item()) < float(loss_bad.item())
    assert float(margin_good.item()) > 0.0
    assert float(margin_bad.item()) < 0.0

    # SimPO branch
    s_loss, _, s_acc, _ = dpo_simpo_loss(
        mx.array([-0.5]), mx.array([-2.0]), mx.array([0.0]), mx.array([0.0]),
        algo="simpo", beta=2.0, simpo_gamma=0.5, sft_weight=0.0,
    )
    mx.eval(s_loss, s_acc)
    assert float(s_acc.item()) == 1.0
    assert float(s_loss.item()) < 0.5
