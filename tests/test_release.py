"""Check private release packaging with local synthetic evidence and no model calls."""

import json
import sys
from types import SimpleNamespace

import pytest

from krillion import prompts
from scripts import model_release as release
from scripts import play


def write_json(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    root = tmp_path
    results = root / "results"
    results.mkdir()
    adapter = root / "adapters/candidate"
    adapter.mkdir(parents=True)
    (adapter / "adapters.safetensors").write_bytes(b"fixture adapter")
    (adapter / "adapter_config.json").write_text("{}")
    original = root / "adapters/q7b4_rft_list_it100"
    original.mkdir()
    (original / "adapters.safetensors").write_bytes(b"historical adapter")
    (root / "krillion").mkdir()
    (root / "krillion/prompts.py").write_text("# fixture")
    base = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    revision = "a" * 40
    decoding = {"style": "list", "temp": 0.7, "top_p": 0.95, "max_tokens": 80}
    champion = {
        "base_model": base, "revision": revision, "adapter_path": "adapters/candidate",
        "decoding": decoding, "promoted_on_val": True, "m0_test": "baseline_m0",
        "test": "candidate_m3", "commit": "b" * 40,
    }
    write_json(results / "CHAMPION.json", champion)
    (results / "TEST_LEDGER.md").write_text(
        "2026-12-01 | baseline_m0 | M0 baseline\n2026-12-10 | candidate_m3 | M3 confirmation\n"
    )
    metrics = {
        "name": "candidate_m3", "split": "test", "prompts": 128, "samples": 32,
        "match_mode": "semi_strict", "audit_misses": 40, "max_seconds": 20,
        "temp": decoding["temp"], "base_model": base, "revision": revision,
        "decoding": decoding, "adapter_sha256": release.digest(adapter / "adapters.safetensors"),
        "adapter_config_sha256": release.digest(adapter / "adapter_config.json"),
        "prompts_sha256": release.digest(root / "krillion/prompts.py"),
        "gem@1": [.05, .011, .08], "valid@1": [.65, .55, .7],
        "deepcut+@1": [.2, .15, .25], "invented@1": [.1, .05, .15],
        "date": "2026-12-10T11:00:00-08:00",
    }
    baseline = dict(metrics, name="baseline_m0", date="2026-12-01T11:00:00-08:00",
                    adapter_path="adapters/q7b4_rft_list_it100",
                    adapter_sha256=release.digest(original / "adapters.safetensors"))
    baseline["gem@1"] = [0, 0, 0]
    write_json(results / "baseline_m0.summary.json", baseline)
    write_json(results / "candidate_m3.summary.json", metrics)

    def cached_snapshot(repo, **kwargs):
        assert repo == base
        assert kwargs == {"revision": revision, "local_files_only": True}
        return str(root / "cache" / revision)

    hub = SimpleNamespace(snapshot_download=cached_snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(release.importlib.metadata, "version", lambda _: "1.0")
    return root


def packaged(root):
    dest = release.build(root)
    write_json(dest / "smoke.json", {
        "manifest_sha256": release.digest(dest / "manifest.json"),
        "seconds": [1, 2, 3, 20],
    })
    return dest


def test_release_verifies_pinned_bundle_and_preserves_previous_run(candidate):
    dest = packaged(candidate)
    assert release.verify(candidate) == dest
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == {
        "adapter/adapters.safetensors", "adapter/adapter_config.json", "prompts.py", "play.py",
        "manifest.json", "requirements.txt", "README.md", "smoke.json",
    }
    with pytest.raises(FileExistsError):
        release.build(candidate)


@pytest.mark.parametrize(("field", "bad_value"), [
    ("valid@1", [.64, .55, .7]),
    ("deepcut+@1", [.19, .15, .25]),
    ("invented@1", [.11, .05, .15]),
    ("gem@1", [.049, .02, .08]),
    ("gem@1", [.05, .01, .08]),
    ("gem@1", [.05, .06, .08]),
    ("samples", 16),
    ("prompts", 127),
    ("audit_misses", 39),
    ("split", "val"),
    ("match_mode", "fuzzy"),
    ("max_seconds", 20.1),
    ("adapter_sha256", "d" * 64),
    ("revision", "e" * 40),
    ("adapter_config_sha256", "0" * 64),
    ("prompts_sha256", "0" * 64),
    ("date", "2026-12-08T10:59:59-08:00"),
])
def test_bad_test_evidence_blocks_packaging(candidate, field, bad_value):
    summary = candidate / "results/candidate_m3.summary.json"
    values = json.loads(summary.read_text())
    values[field] = bad_value
    write_json(summary, values)
    with pytest.raises(ValueError):
        release.build(candidate)
    assert not (candidate / "releases").exists()


@pytest.mark.parametrize("missing", ["TEST_LEDGER.md", "baseline_m0.summary.json",
                                     "candidate_m3.summary.json", "CHAMPION.json"])
def test_missing_evidence_blocks_packaging(candidate, missing):
    (candidate / "results" / missing).unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        release.build(candidate)


def test_replaced_baseline_fails_verification(candidate):
    packaged(candidate)
    (candidate / "adapters/q7b4_rft_list_it100/adapters.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError):
        release.verify(candidate)


def test_ledger_requires_whole_run_name(candidate):
    ledger = candidate / "results/TEST_LEDGER.md"
    ledger.write_text(ledger.read_text().replace("candidate_m3", "candidate_m30"))
    with pytest.raises(ValueError):
        release.build(candidate)


@pytest.mark.parametrize("changed", ["adapter/adapters.safetensors", "adapter/adapter_config.json",
                                     "play.py", "prompts.py", "requirements.txt"])
def test_modified_bundle_fails_checksum(candidate, changed):
    dest = packaged(candidate)
    (dest / changed).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        release.verify(candidate)


def test_missing_or_stale_reload_record_fails(candidate):
    dest = release.build(candidate)
    with pytest.raises((FileNotFoundError, ValueError)):
        release.verify(candidate)
    write_json(dest / "smoke.json", {"manifest_sha256": "0" * 64, "seconds": [1, 1, 1, 1]})
    with pytest.raises(ValueError, match="reload"):
        release.verify(candidate)


def test_preview_cannot_be_promoted_by_renaming(candidate):
    dest = packaged(candidate)
    manifest = dest / "manifest.json"
    info = json.loads(manifest.read_text())
    info["preview"] = True
    write_json(manifest, info)
    with pytest.raises(ValueError, match="M3"):
        release.verify(candidate)


def test_offline_player_returns_first_answer_only(candidate, monkeypatch, capsys):
    dest = release.build(candidate)
    calls = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: [1, 2])

    def generate(model, tok, **kwargs):
        calls.append(kwargs["prompt"])
        return "<think>draft</think><answer>\n- first\n- second\n</answer>"

    monkeypatch.setattr(play, "BUNDLE", dest)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "argv", ["play.py", "synthetic prompt"])
    monkeypatch.setitem(sys.modules, "prompts", prompts)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(
        load=lambda base, adapter_path: (object(), tokenizer), generate=generate))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", SimpleNamespace(
        make_sampler=lambda **kwargs: None))
    play.main()
    assert capsys.readouterr().out.strip() == "first"
    assert calls == [[1, 2]]
