import pytest

from krillion.data import Sheet, daily_game, days, sheets_before
from krillion.knowledge import KnowledgeBase

PTS = {"plankton": 10, "schooler": 30, "rare": 60, "deepcut": 85, "krillion": 100}


def sheet(date, rnd, prompt, cat, answers):
    return Sheet(f"{date}#{rnd}", date, rnd, prompt, cat, {a: (t, PTS[t]) for a, t in answers.items()})


@pytest.fixture
def sheets():
    rows = [
        sheet("2026-01-01", 1, "Name an animal native to South America", "Animals",
              {"Jaguar": "plankton", "Capybara": "schooler", "Hoatzin": "deepcut"}),
        sheet("2026-01-01", 2, "Name a holiday", "Society", {"Christmas": "plankton", "Diwali": "rare"}),
        sheet("2026-01-02", 1, "Name a big cat", "Animals", {"Jaguar": "schooler", "Ocelot": "deepcut"}),
        sheet("2026-01-02", 2, "Name a toy brand", "Brands", {"Lego": "plankton"}),
        sheet("2026-01-03", 1, "Name an animal native to South America", "Animals",
              {"Jaguar": "plankton", "Tapir": "rare", "Hoatzin": "deepcut"}),
        sheet("2026-01-04", 1, "Name a fruit", "Food", {"Apple": "plankton", "Jaguar": "deepcut"}),
    ]
    return {s.key: s for s in rows}


def test_day_helpers(sheets):
    assert days(sheets) == ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    assert [s.round for s in daily_game(sheets, "2026-01-02")] == [1, 2]
    assert set(sheets_before(sheets, "2026-01-02")) == {"2026-01-01#1", "2026-01-01#2"}


def test_knowledge_never_sees_the_day_it_plays(sheets):
    kb = KnowledgeBase(sheets, "2026-01-03", calib_days=1)
    assert all(s.date < "2026-01-03" for s in kb.sheets.values())
    assert "tapir" not in kb.memory
    # Same-day and later answers must not leak into calibration counts either.
    assert sum(sum(c.values()) for c in kb.calib.values()) == 3  # only 2026-01-02's answers
    with pytest.raises(ValueError):
        KnowledgeBase(sheets, "2026-01-01")


def test_history_window_drops_old_days(sheets):
    kb = KnowledgeBase(sheets, "2026-01-04", history_days=1, calib_days=0)
    assert {s.date for s in kb.sheets.values()} == {"2026-01-03"}


def test_predict_backs_off_from_related_to_unseen(sheets):
    kb = KnowledgeBase(sheets, "2026-01-04", calib_days=2, related_min_sim=0.3)
    prompt, cat = "Name an animal native to South America", "Animals"
    related = kb.related(prompt, cat)
    assert related and related[0][0] in {"2026-01-01#1", "2026-01-03#1"}
    assert kb.predict("Jaguar", prompt, cat).level == "related"
    assert "plankton on related prompt" in kb.predict("Jaguar", prompt, cat).reason
    assert kb.predict("Ocelot", prompt, cat).level == "category"
    assert kb.predict("Lego", prompt, cat).level == "global"
    assert kb.predict("Okapi", prompt, cat).level == "unseen"
    probs = kb.predict("Okapi", prompt, cat).tier_probs
    assert sum(probs.values()) == pytest.approx(1.0)


def test_save_writes_playbook(sheets, tmp_path):
    kb = KnowledgeBase(sheets, "2026-01-04", calib_days=2)
    out = kb.save(tmp_path)
    assert (out / "playbook.md").read_text().startswith("# Krillion playbook")
    assert (out / "calibration.json").exists() and (out / "categories.json").exists()


def test_popularity_rows_feed_memory_but_not_calibration(sheets):
    pop = Sheet("2026-01-05#1", "2026-01-05", 1, "Name a big cat", "Animals",
                {"Lion": ("plankton", 10), "Margay": ("krillion", 100)},
                source="popularity", counts={"Lion": 90, "Margay": 10})
    sheets = {**sheets, pop.key: pop}
    kb = KnowledgeBase(sheets, "2026-01-06", calib_days=1)
    calibrated = sum(sum(c.values()) for c in kb.calib.values())
    assert calibrated == 2  # only the last official day (2026-01-04), not the popularity day
    assert kb.sheet_ranks[pop.key]["margay"] == 4  # derived "krillion" capped at deepcut
    assert kb.share["lion"]["Animals"] == [0.9]
    assert "given by 90.00% of players" in kb.predict("Lion", "Name a big cat", "Animals").reason
    with pytest.raises(ValueError):
        KnowledgeBase({pop.key: pop}, "2026-01-06")
