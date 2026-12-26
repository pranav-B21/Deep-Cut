import datetime as dt
import gzip
import io
import json
import plistlib
import urllib.error
import zipfile

import pytest

from krillion.daily import DailyPrompt, compare, day_bootstrap, load_daily, player_uncommon, score_answer, score_rows
from krillion.daily_view import render_page
from scripts import daily
from scripts.daily import fingerprint, pending, render, review
from scripts.daily_schedule import job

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


def day_zip(date, *sheets):
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as z:
        z.writestr("today.json", json.dumps({"date": date, "prompts": [{"id": f"p{i}", "text": "new"} for i, _ in enumerate(sheets, 1)]}))
        z.writestr("popularity.json", json.dumps({"date": date, "prompts": {f"p{i}": s for i, s in enumerate(sheets, 1)}}))
    return body.getvalue()


def test_responses_replace_that_days_counts_and_must_hold_that_day(tmp_path):
    path = tmp_path / "d.gz"
    write(path, {("2026-10-01", 1, "official"): {"Alpha": None},
                 ("2026-12-14", 1, "popularity"): {"Gamma": 2000},
                 ("2026-12-17", 1, "popularity"): {"Gamma": 2}})
    day = tmp_path / "krillion_2026-12-17.zip"
    day.write_bytes(day_zip("2026-12-17", {"Gamma": 5000, "Delta": 1}, {"Alpha": 4000}))
    prompts = load_daily(path, ["2026-10-01#1"], {"2026-12-17#1": {"D": {"match": "Delta"}}}, [day])
    assert {k: (p.excluded, p.counts) for k, p in prompts.items()} == {
        "2026-12-14#1": (None, {"Gamma": 2000}), "2026-12-17#1": (None, {"Gamma": 5000, "Delta": 1}),
        "2026-12-17#2": ("train_overlap", {"Alpha": 4000})}
    assert score_answer(prompts["2026-12-17#1"], "D")["uncommon@1"] == 1
    assert daily.missing_days(prompts) == ["2026-12-15", "2026-12-16"]
    day.write_bytes(day_zip("2026-12-18", {"Gamma": 5000}))
    with pytest.raises(ValueError):
        load_daily(path, ["2026-10-01#1"], responses=[day])


def test_refresh_fetches_finished_days_once_and_picks_up_changes(tmp_path, monkeypatch):
    remote = {f"2026-12-{d}": day_zip(f"2026-12-{d}", {"Gamma": 1}) for d in (15, 17, 18)}  # 16 was never published
    fetched = []

    class Response(io.BytesIO):
        headers = {}

    def urlopen(request, timeout):
        day = request.full_url[-14:-4]
        body = remote.get(day)
        if body is None or request.get_header("If-none-match") == str(hash(body)):
            raise urllib.error.HTTPError(request.full_url, 404 if body is None else 304, "", {}, None)
        fetched.append(day)
        response = Response(body)
        response.headers = {"ETag": str(hash(body))}
        return response

    monkeypatch.setattr(daily, "RESPONSES", tmp_path / "responses")
    monkeypatch.setattr(daily.urllib.request, "urlopen", urlopen)
    today = dt.date(2026, 12, 18)
    daily.refresh_responses(today)
    daily.refresh_responses(today)
    assert fetched == ["2026-12-15", "2026-12-17"] == [p.stem[9:] for p in daily.response_files()]
    remote["2026-12-17"] = day_zip("2026-12-17", {"Gamma": 2})
    daily.refresh_responses(today)
    assert fetched[2:] == ["2026-12-17"]


def test_score_uses_submission_share_and_unknown_is_not_found():
    p = DailyPrompt("2026-12-01#1", "p", {"Common": 9950, "Edge": 50, "Rare one": 3})
    assert score_answer(p, "common")["uncommon@1"] == 0
    assert score_answer(p, "the rare ones") == {"found@1": 1, "uncommon@1": 1, "share": 3 / 10003}
    assert score_answer(p, "nope") == {"found@1": 0, "uncommon@1": 0, "share": None}


def test_review_match_counts_and_label_stays_unmatched():
    p = DailyPrompt("2026-12-01#1", "p", {"Fennec": 990, "Zuko": 3}, reviews={"Fennec fox": {"match": "Fennec"},
                                                                                 "Desert dog": {"label": "I"}})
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


def test_review_saves_matches_and_labels_and_skips(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{}")
    key = "2026-12-01#1"
    prompts = {key: DailyPrompt(key, "Name a dog", {"Fennec": 9, "Husky": 5})}
    replies = iter(["9", "1", "w", ""])
    review([(key, "Fennec fox"), (key, "Bilberry"), (key, "Skipped")], prompts, path, lambda _: next(replies))
    assert json.loads(path.read_text()) == {key: {"Fennec fox": {"match": "Fennec"}, "Bilberry": {"label": "W"}}}
    assert score_answer(prompts[key], "Fennec fox")["found@1"] == 1


def test_page_escapes_text_and_flags_unreviewed_answers():
    key = "2026-12-01#1"
    prompts = {key: DailyPrompt(key, "Name <b>", {"Fennec": 990, "Zuko": 1}, reviews={"Bad": {"label": "I"}})}
    rows = [{"name": n, "key": key, "answer": a} for n, a in [("a", "<script>x"), ("b", "Bad"), ("c", "zuko")]]
    page = render_page(rows, score_rows(rows, prompts), prompts)
    assert "<script>x" not in page and "Name &lt;b&gt;" in page
    assert all(f"data-v='{kind}'" in page for kind in ("todo", "miss-I", "rare"))


def test_scheduled_run_does_nothing_without_new_data(tmp_path, monkeypatch, capsys):
    source, config = tmp_path / "source", tmp_path / "config.json"
    source.write_text("data")
    config.write_text('{"decoding": {}, "models": {}}')
    monkeypatch.setattr(daily, "SOURCE", source)
    monkeypatch.setattr(daily, "DONE", tmp_path / "last_run")
    monkeypatch.setattr(daily, "refresh", lambda: None)
    monkeypatch.setattr(daily, "busy", lambda: None)
    monkeypatch.setattr("sys.argv", ["daily.py", "--scheduled", "--config", str(config)])
    daily.DONE.write_text(daily.run_token(config))
    daily.main()
    assert "Nothing new" in capsys.readouterr().out
    config.write_text('{"decoding": {}, "models": {"new": 1}}')
    assert daily.DONE.read_text() != daily.run_token(config)


def test_launchd_job_is_a_valid_plist(tmp_path):
    spec = plistlib.loads(plistlib.dumps(job(tmp_path, tmp_path / "python", tmp_path / "log")))
    assert spec["StartInterval"] == 3600 and spec["ProgramArguments"][-1] == "--scheduled"
