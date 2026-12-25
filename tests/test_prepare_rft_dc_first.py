import json
import random
import urllib.parse

import pytest

import scripts.prepare_rft_dc_first as dc

SCORES = {"plankton": 10, "schooler": 30, "rare": 60, "deepcut": 85, "krillion": 100}


def hit(answer, tier):
    return {"answer": answer, "tier": tier, "score": SCORES[tier]}


def ans(text, sheet=None, tier=None, semi=False):
    h = hit(sheet or text, tier) if tier else None
    return {"text": text, "strict": h, "semi_strict": h or (hit(text, "rare") if semi else None)}


def row(key, completions, sheet_size=50, prompt=None):
    return {"key": key, "prompt": prompt or f"prompt {key}", "sheet_size": sheet_size,
            "completions": [{"raw": "", "answers": c} for c in completions]}


def args(**kw):
    base = dict(seed=0, monitor=0, max_lists_per_prompt=2, early_months_max=1, tie_margin=0,
                include_no_dc=True, control=None)
    base.update(kw)
    return type("A", (), base)


GEMMY = row("2026-10-01#1", [
    [ans("Gem"), ans("Deep A"), ans("Common", tier="plankton")],
    [ans("deep a", sheet="Deep A", tier="deepcut"), ans("Rare One", tier="rare"), ans("Made Up")],
    [ans("Deep A", tier="deepcut"), ans("Deep B", tier="deepcut"), ans("Plural", semi=True)],
])
GEMMY["completions"][0]["answers"][0] = ans("Gem", tier="krillion")
GEMMY["completions"][0]["answers"][1] = ans("Deep A", tier="deepcut")


def test_candidates_dedupe_and_strict_only():
    cands = dc.candidates(GEMMY)
    assert set(cands) == {"gem", "deep a", "deep b", "common", "rare one"}  # no invented, no semi-only
    assert cands["deep a"].count == 3 and cands["deep a"].text == "Deep A"  # most common surface


def test_lists_gem_first_then_most_produced_deep_cut():
    lists = dc.build_lists(dc.candidates(GEMMY), 2, random.Random(0), tie_margin=0)
    assert [lst[0].text for lst in lists] == ["Gem", "Deep A"]
    for lst in lists:
        assert len(lst) == 5 and len({c.key for c in lst}) == 5
        assert [c.score for c in lst[1:]] == sorted((c.score for c in lst[1:]), reverse=True)


def test_near_tie_gives_variety():
    r = row("2026-10-01#1", [[ans("A", tier="deepcut"), ans("B", tier="deepcut")],
                             [ans("A", tier="deepcut")], [ans("B", tier="deepcut")], [ans("A", tier="deepcut")]])
    cands = dc.candidates(r)  # A: 3, B: 2
    strict = {dc.build_lists(cands, 1, random.Random(s), tie_margin=0)[0][0].text for s in range(20)}
    loose = {dc.build_lists(cands, 1, random.Random(s), tie_margin=1)[0][0].text for s in range(20)}
    assert strict == {"A"} and loose == {"A", "B"}


def test_no_deep_cut_prompt_and_too_few_answers():
    low = row("2026-10-01#1", [[ans("X", tier="rare"), ans("Y", tier="schooler"), ans("Z", tier="rare")],
                               [ans("Z", tier="rare")]])
    lists = dc.build_lists(dc.candidates(low), 2, random.Random(0), tie_margin=0)
    assert len(lists) == 1 and lists[0][0].text == "Z" and len(lists[0]) == 3
    assert dc.build_lists(dc.candidates(low), 2, random.Random(0), include_no_dc=False) == []
    single = row("2026-10-01#1", [[ans("Only", tier="deepcut"), ans("Fake")]])
    assert dc.build_lists(dc.candidates(single), 2, random.Random(0)) == []


def test_early_months_capped_and_holdout():
    early = json.loads(json.dumps(GEMMY))
    early["key"] = "2026-08-03#2"
    train, valid, stats, _ = dc.build([GEMMY, early], args())
    assert stats["lists_per_month"] == {"2026-08": 1, "2026-10": 2}
    assert stats["first_answer"] == {"gem": 2, "deepcut": 1}
    assert len(train) == 3 and valid == []
    train, valid, stats, _ = dc.build([GEMMY, early], args(monitor=1))
    assert stats["monitor_prompts"] == 1 and len(train) + len(valid) == 3
    msg = train[0]["messages"]
    assert [m["role"] for m in msg] == ["system", "user", "assistant"]
    assert msg[2]["content"].startswith("<answer>\n- ") and msg[2]["content"].endswith("\n</answer>")


def test_wiki_accept_small_sheets_only():
    small = row("2026-07-20#1", [[ans("Real Thing"), ans("Fake Thing"), ans("Known", tier="rare"),
                                  ans("Plural", semi=True), ans("Disambig")]], sheet_size=200)
    big = row("2026-10-20#1", [[ans("Real Thing"), ans("Known", tier="rare")]], sheet_size=5000)
    seen = []

    def check(texts):
        seen.extend(texts)
        return {t: {"Real Thing": "article", "Disambig": "disambiguation"}.get(t, "missing") for t in texts}

    accepted, stats = dc.wiki_accept([small, big], check, 1000)
    assert seen == ["Real Thing", "Fake Thing", "Disambig"]
    assert accepted == {"2026-07-20#1": {"real thing"}}
    assert stats["off_sheet_article"] == 1 and stats["off_sheet_checked"] == 3
    cands = dc.candidates(small, accepted["2026-07-20#1"])
    assert cands["real thing"].score == 85 and cands["real thing"].source == "wiki"
    lists = dc.build_lists(cands, 2, random.Random(0))
    assert [c.text for c in lists[0]] == ["Real Thing", "Known"]


def test_sheet_deep_cut_leads_before_wiki():
    r = row("2026-09-01#1", [[ans("Wiki One"), ans("Sheet DC", tier="deepcut")], [ans("Wiki One")]], 100)
    lists = dc.build_lists(dc.candidates(r, {"wiki one"}), 2, random.Random(0))
    assert [lst[0].text for lst in lists] == ["Sheet DC", "Wiki One"]


def fake_api(pages):
    """A fetcher emulating action=query&titles=...&redirects with formatversion=2."""
    redirects = {"Cats": "Cat"}
    calls = []

    def fetch(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        titles = q["titles"].split("|")
        calls.append(titles)
        assert len(titles) <= dc.WIKI_BATCH and q["redirects"] == "1"
        norm = [{"from": t, "to": t[0].upper() + t[1:]} for t in titles if t[0].islower()]
        named = [t[0].upper() + t[1:] for t in titles]
        reds = [{"from": t, "to": redirects[t]} for t in named if t in redirects]
        final = {redirects.get(t, t) for t in named}
        out = []
        for t in final:
            if t in pages:
                out.append({"title": t, "pageid": 1, **({"pageprops": {"disambiguation": ""}}
                                                         if pages[t] == "dis" else {})})
            else:
                out.append({"title": t, "missing": True})
        return {"query": {"normalized": norm, "redirects": reds, "pages": out}}

    return fetch, calls


def test_wiki_titles_batches_redirects_case_and_disambiguation(tmp_path):
    fetch, calls = fake_api({"Cat": "ok", "Mercury": "dis", "Strandbeest": "ok", "Pasta e fagioli": "ok"})
    wt = dc.WikiTitles(tmp_path / "c.sqlite", fetcher=fetch)
    import krillion.tools
    assert krillion.tools.USER_AGENT == dc.USER_AGENT == "KrillionResearch/0.1"
    texts = ["cats", "Mercury", "STRANDBEEST", "Pasta E Fagioli", "Nope", "bad|title"] + [f"x{i}" for i in range(60)]
    got = wt.check(texts)
    assert got["cats"] == "article"  # normalized + redirect
    assert got["Mercury"] == "disambiguation"
    assert got["STRANDBEEST"] == "article" and got["Pasta E Fagioli"] == "article"  # case variants
    assert got["Nope"] == "missing" and got["bad|title"] == "missing"
    n = len(calls)
    assert all(len(c) <= 50 for c in calls)
    wt.check(texts)  # cached
    assert len(calls) == n


def test_fetch_backs_off_on_429_and_sends_only_research_ua(monkeypatch, tmp_path):
    import io
    import urllib.error

    sent, sleeps, responses = [], [], [429, 200]

    def urlopen(req, timeout):
        sent.append(req.get_header("User-agent"))
        if responses.pop(0) == 429:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"Retry-After": "3"}, io.BytesIO())
        return io.BytesIO(b'{"query": {"pages": []}}')

    monkeypatch.setattr(dc.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(dc.time, "sleep", sleeps.append)
    wt = dc.WikiTitles(tmp_path / "c.sqlite")
    assert wt._fetch("https://example.invalid") == {"query": {"pages": []}}
    assert sent == ["KrillionResearch/0.1"] * 2 and 3.0 in sleeps and wt.requests == 2


def test_main_writes_and_refuses_existing(tmp_path):
    pool = tmp_path / "pool.jsonl"
    rows = [GEMMY] + [dict(json.loads(json.dumps(GEMMY)), key=f"2026-09-{d:02d}#1", prompt=f"p{d}") for d in range(1, 6)]
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"key": "partial')
    out = tmp_path / "out"
    calls = []
    stats = dc.main(["--pool", str(pool), "--output", str(out), "--monitor", "2", "--wiki",
                     "--control", str(tmp_path / "none")], wiki_check=lambda t: calls.append(t) or {})
    assert stats["pool_prompts"] == 6 and stats["monitor_prompts"] == 2
    assert len((out / "valid.jsonl").read_text().splitlines()) == 4
    assert len((out / "train.jsonl").read_text().splitlines()) == 8
    assert stats["wiki"]["accepted_answers"] == 0 and calls
    with pytest.raises(SystemExit):
        dc.main(["--pool", str(pool), "--output", str(out)])


def test_control_first_differs(tmp_path):
    ctrl = tmp_path / "ctrl"
    ctrl.mkdir()
    msgs = [{}, {"content": GEMMY["prompt"]}, {"content": "<answer>\n- Gem\n- Deep B\n</answer>"}]
    (ctrl / "train.jsonl").write_text(json.dumps({"messages": msgs}) + "\n")
    _, _, stats, _ = dc.build([GEMMY], args(control=ctrl))
    assert stats["vs_control"] == {"lists_on_control_prompts": 2, "first_differs": 1, "first_differs_share": 0.5}


def test_prefer_rare_picks_rarely_produced_deep_cut():
    import random
    from scripts.prepare_rft_dc_first import Candidate, _pick
    common, rare = Candidate("a", 85, "deepcut", "sheet"), Candidate("b", 85, "deepcut", "sheet")
    common.completions.update(range(9))
    rare.completions.add(0)
    rng = random.Random(0)
    assert _pick([common, rare], rng, 1) is common
    assert _pick([common, rare], rng, 1, prefer="rare") is rare
