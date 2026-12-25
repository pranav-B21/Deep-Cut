"""Offline tests for the dpo_valid_gem pair builder and the trainer's per-pair anchor flag. No model, no network."""

import json
import types
import urllib.parse

import pytest

from scripts.prepare_dpo_valid_gem import (
    TitleChecker, assert_train_only, build_pairs, format_list, load_pool, parse_query, title_variants,
)


def ans(text, tier=None, score=None, semi=None):
    strict = None if tier is None else {"answer": text, "tier": tier, "score": score}
    return {"text": text, "strict": strict, "semi_strict": strict or semi}


def comp(*answers):
    return {"raw": format_list([a["text"] for a in answers]), "answers": list(answers)}


BIG = {
    "key": "2026-09-01#1", "prompt": "A bird", "sheet_size": 5000,
    "completions": [
        comp(ans("Robin", "plankton", 10), ans("Kakapo", "deepcut", 85), ans("Fakebird")),
        comp(ans("Fakebird"), ans("Hoatzin", "deepcut", 85), ans("Sparrow", "schooler", 30)),
        comp(ans("Kakapo", "deepcut", 85), ans("Penguin")),          # Penguin: real, has a Wikipedia page
        comp(ans("Mercury")),                                       # disambiguation: uncertain, skipped
        comp(ans("--Goliath heron"), ans("Kakapo", "deepcut", 85)),  # list debris: skipped
        comp(ans("Robin", "plankton", 10), ans("Hoatzin", "deepcut", 85)),
        comp(ans("Hoatzn", None, None, semi={"answer": "Hoatzin", "tier": "deepcut", "score": 85})),
    ],
}
SMALL = {
    "key": "2026-09-01#2", "prompt": "A fruit", "sheet_size": 40,
    "completions": [
        comp(ans("Apple", "plankton", 10), ans("Durian", "deepcut", 85), ans("Zorkfruit")),
        comp(ans("Ackee", "deepcut", 85), ans("Jabuticaba", "krillion", 100)),
    ],
}
GEMS = {"2026-09-01#1": ["Shoebill"], "2026-09-01#2": ["Jabuticaba"]}
WIKI = {"Penguin": "exists", "Mercury": "uncertain"}


def fake_checker(texts):
    return {t: WIKI.get(t, "missing") for t in texts}


def build(**kw):
    kw.setdefault("g_share", 0.9)
    return build_pairs([BIG, SMALL], GEMS, fake_checker, **kw)


def first_and_tail(completion):
    lines = completion.split("\n")
    assert lines[0] == "<answer>" and lines[-1] == "</answer>"
    items = [line[2:] for line in lines[1:-1]]
    assert all(line.startswith("- ") for line in lines[1:-1])
    return items[0], items[1:]


def test_pairs_differ_only_in_first_answer_and_tail_is_own_valid():
    pairs, _ = build()
    assert pairs
    valid_texts = {a["text"] for r in (BIG, SMALL) for c in r["completions"] for a in c["answers"] if a["strict"]}
    for p in pairs:
        c_first, c_tail = first_and_tail(p["chosen"])
        r_first, r_tail = first_and_tail(p["rejected"])
        assert c_tail == r_tail == p["tail"]
        assert c_first == p["chosen_raw"] and r_first == p["rejected_raw"] and c_first != r_first
        assert set(p["tail"]) <= valid_texts
        assert c_first not in p["tail"] and r_first not in p["tail"]
        assert len(p["tail"]) == len(set(p["tail"]))
        assert p["style"] == "list"
        assert p["anchor"] is (p["pair_type"] != "G")
        assert set(p) >= {"key", "prompt", "style", "chosen", "rejected", "pair_type", "sheet_size", "anchor"}


def test_validity_pairs_use_big_sheets_and_wikipedia_filter():
    pairs, stats = build()
    v = [p for p in pairs if p["pair_type"] == "V"]
    assert v and all(p["key"] == BIG["key"] for p in v)          # small sheet never gives V pairs
    assert {p["rejected_raw"] for p in v} == {"Fakebird"}           # Penguin has a page, Mercury uncertain,
    assert all(p["chosen_tier"] in {"deepcut", "krillion"} for p in v)  # Hoatzn semi-matches
    assert stats["v_removed_wiki_exists"] == 1
    assert stats["v_skipped_uncertain"] == 1
    assert stats["v_candidates_kept"] == 1
    assert stats["v_format_skipped"] == 1


def test_rarity_and_gem_pairs():
    pairs, _ = build()
    r = [p for p in pairs if p["pair_type"] == "R"]
    assert r and all(p["chosen_tier"] in {"deepcut", "krillion"} for p in r)
    assert all(p["rejected_tier"] in {"plankton", "tooclever", "schooler"} for p in r)
    g = [p for p in pairs if p["pair_type"] == "G"]
    assert {p["chosen_raw"] for p in g} == {"Shoebill", "Jabuticaba"}
    assert all(p["rejected_tier"] == "deepcut" and p["rejected_raw"] != p["chosen_raw"] for p in g)
    # the gem never appears in the shared tail
    assert all("Jabuticaba" not in p["tail"] for p in g if p["key"] == SMALL["key"])


def test_caps_and_seed():
    pairs, _ = build(max_per_prompt=1)
    per = {}
    for p in pairs:
        per[(p["key"], p["pair_type"])] = per.get((p["key"], p["pair_type"]), 0) + 1
    assert max(per.values()) == 1
    a, _ = build(seed=3)
    b, _ = build(seed=3)
    assert a == b
    no_g, stats = build(g_share=0.0)
    assert not any(p["pair_type"] == "G" for p in no_g) and stats["g_before_cap"] > 0
    capped, _ = build(g_share=0.33)
    n_g = sum(p["pair_type"] == "G" for p in capped)
    assert n_g <= 0.33 * len(capped) + 1e-9


def test_assert_train_only():
    dev = {"train": ["a", "b"], "dev": ["c"], "dropped_near_duplicates": []}
    assert_train_only(["a"], dev)
    with pytest.raises(SystemExit):
        assert_train_only(["a", "c"], dev)


def test_load_pool_skips_partial_last_line(tmp_path):
    p = tmp_path / "pool.jsonl"
    p.write_text(json.dumps(BIG) + "\n" + json.dumps(SMALL)[:20])
    assert [r["key"] for r in load_pool(p)] == [BIG["key"]]


def test_parse_query_normalized_redirect_disambig():
    titles = ["kakapo", "Mercury", "Notathing", "Bad|"]
    data = {"query": {
        "normalized": [{"from": "kakapo", "to": "Kakapo"}],
        "redirects": [{"from": "Kakapo", "to": "Kākāpō"}],
        "pages": [
            {"title": "Kākāpō", "pageid": 1},
            {"title": "Mercury", "pageid": 2, "pageprops": {"disambiguation": ""}},
            {"title": "Notathing", "missing": True},
        ],
    }}
    out = parse_query(titles, data)
    assert out == {"kakapo": "exists", "Mercury": "disambig", "Notathing": "missing", "Bad|": "invalid"}


def test_title_checker_batches_caches_and_sets_user_agent(tmp_path):
    seen = []

    def fetch(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        titles = q["titles"].split("|")
        assert len(titles) <= 50 and q["redirects"] == "1"
        seen.append(titles)
        return {"query": {"pages": [{"title": t, "missing": True} if t.startswith("X") else {"title": t}
                                    for t in titles]}}

    checker = TitleChecker(tmp_path / "c.json", fetch=fetch, min_interval=0.0)
    names = [f"X{i}" for i in range(60)] + ["Kea"]
    out = checker.answer_status(names)
    assert out["Kea"] == "exists" and out["X1"] == "missing"
    assert len(seen) == 2 and checker.requests == 2
    again = TitleChecker(tmp_path / "c.json", fetch=fetch, min_interval=0.0)
    again.answer_status(names)
    assert again.requests == 0  # served from the disk cache

    import scripts.prepare_dpo_valid_gem as mod
    assert mod.USER_AGENT == "KrillionResearch/0.1"


def test_title_variants():
    assert title_variants("kit Fox") == ["kit Fox", "Kit fox", "Kit Fox"]


# ---------------------------------------------------------------- trainer: anchor flag and LoRA flags

def test_anchor_mask_limits_nll_to_anchored_pairs():
    import mlx.core as mx
    from scripts.dpo_train import dpo_simpo_loss

    mx.set_default_device(mx.cpu)
    args = (mx.array([-2.0, -3.0]), mx.array([-6.0, -7.0]), mx.array([-4.0, -5.0]), mx.array([-4.0, -5.0]))
    avg = mx.array([-1.0, -3.0])
    kw = dict(algo="dpo", beta=0.1, sft_weight=0.5, chosen_avg_logp=avg)
    base, pref, _, _ = dpo_simpo_loss(*args, **kw)
    ones, _, _, _ = dpo_simpo_loss(*args, anchor_mask=mx.array([1.0, 1.0]), **kw)
    first, _, _, _ = dpo_simpo_loss(*args, anchor_mask=mx.array([1.0, 0.0]), **kw)
    none, _, _, _ = dpo_simpo_loss(*args, anchor_mask=mx.array([0.0, 0.0]), **kw)
    pref = float(pref.item())
    assert float(ones.item()) == pytest.approx(float(base.item()))          # old behaviour when all anchored
    assert float(base.item()) == pytest.approx(pref + 0.5 * 2.0)            # mean NLL = 2.0
    assert float(first.item()) == pytest.approx(pref + 0.5 * 1.0 / 2)       # only pair 0, divided by batch size
    assert float(none.item()) == pytest.approx(pref)

    # gradient of the anchor flows only through anchored pairs
    def f(x):
        return dpo_simpo_loss(*args, algo="dpo", beta=0.1, sft_weight=0.5, chosen_avg_logp=x,
                              anchor_mask=mx.array([1.0, 0.0]))[0]
    g = mx.grad(f)(avg)
    assert float(g[0].item()) == pytest.approx(-0.25) and float(g[1].item()) == 0.0


def test_lora_flags_must_match_init_adapter():
    from scripts.dpo_train import check_lora_flags

    cfg = {"num_layers": 16, "lora_parameters": {"rank": 16, "scale": 2.0, "dropout": 0.05,
                                                 "keys": ["self_attn.q_proj", "mlp.up_proj"]}}
    ns = types.SimpleNamespace
    assert check_lora_flags(ns(lora_layers=None, lora_rank=None, lora_scale=None, lora_keys=None), cfg) == []
    assert check_lora_flags(ns(lora_layers=16, lora_rank=16, lora_scale=2.0,
                               lora_keys="mlp.up_proj,self_attn.q_proj"), cfg) == []
    bad = check_lora_flags(ns(lora_layers=8, lora_rank=16, lora_scale=20.0, lora_keys=None), cfg)
    assert len(bad) == 2


def test_init_adapter_unfreeze_trains_only_lora_matrices():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    mx.set_default_device(mx.cpu)
    model = nn.Sequential(LoRALinear.from_base(nn.Linear(8, 8), r=2, scale=2.0), nn.Linear(8, 8))
    model.freeze()
    for _, module in model.named_modules():
        if hasattr(module, "lora_a"):
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False, strict=False)
    names = sorted(k for k, _ in tree_flatten(model.trainable_parameters()))
    assert names == ["layers.0.lora_a", "layers.0.lora_b"]
