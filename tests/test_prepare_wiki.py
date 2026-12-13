import random
import gzip
import json
from contextlib import closing

import pytest

from krillion import data
from krillion.tools import WikiToolBox
from scripts.prepare_wiki import export, match_rows, retrieve, select_additions


def test_only_train_and_no_verbatim_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "RAW", tmp_path / "rows.gz")
    monkeypatch.setattr(data, "load_splits", lambda: {
        "train": ["d#1", "d#2", "d#3"], "val": ["v#1"], "test": ["t#1"],
    })
    (tmp_path / "data").mkdir()
    dev = tmp_path / "data/dev.json"
    dev.write_text(json.dumps({"train": ["d#1", "d#2"], "dev": ["d#3"]}))
    with gzip.open(data.RAW, "wt") as stream:
        for i, prompt in enumerate(["Bread", "Dogs", " DOGS "], 1):
            row = dict(mode="daily", game_id="d", round=i, prompt=prompt,
                       answer="Test", tier="deepcut", score=85)
            stream.write(json.dumps(row) + "\n")
    assert data.load_clean_train_sheets()[0] == ["d#1"]
    dev.write_text(json.dumps({"train": ["v#1"], "dev": []}))
    with pytest.raises(RuntimeError, match="outside frozen train"):
        data.load_clean_train_sheets()


def test_retrieval_respects_mapping_and_agent_cap(tmp_path):
    def fetch(url):
        assert "Unused" not in url
        links = [{"title": f"Item {i}"} for i in range(55)]
        return {"query": {"pages": [{"title": "Things", "links": links}]}}

    with closing(WikiToolBox(tmp_path / "wiki.db", fetcher=fetch)) as wiki:
        pages = {"Things": ["a", "b"], "Unused": ["c"]}
        result = retrieve(wiki, pages, {"a"})
        assert set(result) == {"a"}
        assert result["a"]["item 54"] == ("Item 54", "Things")
        assert len(wiki.wiki_list("Things", limit=100)["items"]) == 40


def test_only_exact_high_tiers_and_gems_first():
    answers = {"Bread": ("plankton", 10), "Brioche": ("deepcut", 85),
               "Simit": ("deepcut", 85), "Bolillo": ("krillion", 100),
               "Baguette": ("deepcut", 85)}
    links = {t.lower(): (t, "Breads") for t in ["Bread", "Simit", "Bolillo", "Baguettes", "Brioche"]}
    rows = match_rows("k", answers, {"brioche", "unknown"}, links)
    select_additions(rows, set(), 1, random.Random(0))
    assert sorted(r["answer"] for r in rows) == ["Bolillo", "Brioche", "Simit"]
    assert sorted(r["answer"] for r in rows if r["selected"]) == ["Bolillo", "Brioche"]


def test_paired_exports_are_prompt_disjoint_and_tool_free(tmp_path):
    prompts = {"a": "A fruit", "b": "A vegetable"}
    records = [
        dict(key=k, answer=value, model=model, tier="deepcut", title=value, source="List")
        for k in prompts for value, model in [("Control", True), ("Addition", False)]
    ]
    root = tmp_path / "out"
    summary = export(root, records, prompts, seed=0)
    assert (summary["control_rows"], summary["augmented_rows"]) == (1, 2)
    assert (root / "control/valid.jsonl").read_bytes() == (root / "augmented/valid.jsonl").read_bytes()
    held = json.loads((root / "control/valid.jsonl").read_text())["messages"][1]["content"]
    for line in (root / "augmented/train.jsonl").read_text().splitlines():
        chat = json.loads(line)["messages"]
        assert [m["role"] for m in chat] == ["system", "user", "assistant"]
        assert chat[1]["content"] != held
        assert chat[2]["content"] in {"Control", "Addition"}
    with pytest.raises(FileExistsError):
        export(root, records, prompts, seed=0)


def test_prefer_unused_deepcuts_without_learning_from_held_prompts():
    answers = {"Bolillo": ("deepcut", 85), "Simit": ("deepcut", 85)}
    links = {t.lower(): (t, "Breads") for t in answers}
    rows = (match_rows("broad", answers, set(), links)
            + match_rows("narrow", answers, set(), {"simit": links["simit"]})
            + match_rows("held", answers, set(), links))
    select_additions(rows, {"held"}, 1, random.Random(0))
    assert {(r["key"], r["answer"]) for r in rows if r["selected"]} == {
        ("broad", "Bolillo"), ("narrow", "Simit"),
    }
