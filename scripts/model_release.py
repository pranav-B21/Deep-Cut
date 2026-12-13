"""Build a private MLX adapter bundle. A preview cannot satisfy the release check."""

import argparse
from datetime import datetime, timedelta
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_evidence(root, champion):
    """Validate archived M0 and final test summaries without running another evaluation."""
    results = root / "results"
    names = [champion["m0_test"], champion["test"]]
    require(names[0] != names[1], "Expected separate M0 and final runs")
    ledger = (results / "TEST_LEDGER.md").read_text()
    runs = []
    for name in names:
        require(re.fullmatch(r"[\w-][\w.-]*", name)
                and re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])", ledger),
                "Missing locked evaluation")
        run = json.loads((results / f"{name}.summary.json").read_text())
        require(run["name"] == name and run["split"] == "test" and run["prompts"] == 128,
                "Need a full test run")
        require(run["match_mode"] == "semi_strict" and run["audit_misses"] == 40,
                "Check matching and 40-miss audit")
        require(run["samples"] == (1 if run["temp"] == 0 else 32), "Wrong sample count")
        for key in ("gem@1", "valid@1", "deepcut+@1", "invented@1"):
            value, low, high = run[key]
            require(0 <= low <= value <= high <= 1, f"Invalid confidence interval for {key}")
        runs.append(run)
    baseline, final = runs
    start, end = (datetime.fromisoformat(run["date"]) for run in runs)
    require(start.tzinfo and end.tzinfo and end - start >= timedelta(days=7),
            "M0 and final tests must be at least seven days apart")
    require(baseline["adapter_sha256"] == digest(root / "adapters/q7b4_rft_list_it100/adapters.safetensors"),
            "Wrong M0 checkpoint")
    require(champion["promoted_on_val"] is True, "No validation promotion")
    require(re.fullmatch(r"[a-f0-9]{40}", champion["revision"]) and final["revision"] == champion["revision"]
            and final["adapter_config_sha256"] == digest(root / champion["adapter_path"] / "adapter_config.json")
            and final["prompts_sha256"] == digest(root / "krillion/prompts.py"), "Revision or format mismatch")
    require(final["adapter_sha256"] == digest(root / champion["adapter_path"] / "adapters.safetensors")
            and final["base_model"] == champion["base_model"] and final["decoding"] == champion["decoding"]
            and final["temp"] == champion["decoding"]["temp"], "Tested model mismatch")
    require(final["gem@1"][0] >= .05 and final["gem@1"][1] > .01, "Gem target not met")
    for key in ("valid@1", "deepcut+@1"):
        require(final[key][0] >= baseline[key][0], f"{key} regressed")
    require(final["invented@1"][0] <= baseline["invented@1"][0], "Invention rate regressed")
    require(0 < final["max_seconds"] <= 20, "Latency exceeds budget")
    return {key: final[key] for key in ("name", "gem@1", "valid@1", "deepcut+@1", "invented@1", "max_seconds")}


FILES = ("adapter/adapters.safetensors", "adapter/adapter_config.json", "prompts.py", "play.py",
         "requirements.txt", "README.md")


def build(root, preview=False):
    if preview:
        model = {"base_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                 "adapter_path": "adapters/q7b4_rft_list_it100",
                 "decoding": {"style": "list", "temp": 0.0, "top_p": 0.95, "max_tokens": 80}}
    else:
        model = json.loads((root / "results/CHAMPION.json").read_text())
    evidence = None if preview else test_evidence(root, model)
    from huggingface_hub import snapshot_download
    base = snapshot_download(model["base_model"], revision=model.get("revision"), local_files_only=True)
    info = {"base_model": model["base_model"], "revision": Path(base).name,
            "decoding": model["decoding"], "preview": preview, "test_evidence": evidence}
    dest = root / "releases" / ("preview" if preview else model["test"])
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "adapter").mkdir()
    for name in ("adapters.safetensors", "adapter_config.json"):
        shutil.copyfile(root / model["adapter_path"] / name, dest / "adapter" / name)
    shutil.copyfile(root / "krillion/prompts.py", dest / "prompts.py")
    shutil.copyfile(Path(__file__).with_name("play.py"), dest / "play.py")
    (dest / "requirements.txt").write_text("".join(
        f"{pkg}=={importlib.metadata.version(pkg)}\n" for pkg in ("mlx", "mlx-lm", "huggingface-hub")))
    status = "Preview only. No M3 claim." if preview else "Private release candidate. Awaiting review."
    (dest / "README.md").write_text(
        f"# Krillion local adapter\n\n{status} Do not redistribute.\n\n"
        f"Requires Python 3.12 on Apple Silicon and cached {info['base_model']} at {info['revision']}. "
        'Run `python play.py "Name an animal with a shell."` with the listed dependencies. '
        "The first generated answer is returned. Loading time is excluded from latency. "
        "Outputs may be invented. See manifest.json for decoding settings and evaluation evidence.\n")
    info["files"] = {name: digest(dest / name) for name in FILES}
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return dest


def verify(root):
    model = json.loads((root / "results/CHAMPION.json").read_text())
    evidence = test_evidence(root, model)
    dest = root / "releases" / model["test"]
    info = json.loads((dest / "manifest.json").read_text())
    require(info["preview"] is False and info["test_evidence"] == evidence, "Missing M3 evidence")
    require(info["base_model"] == model["base_model"] and info["decoding"] == model["decoding"]
            and info["revision"] == model["revision"], "Model configuration changed")
    require(info["files"] == {name: digest(dest / name) for name in FILES}, "Bundle checksum mismatch")
    require(digest(dest / "prompts.py") == digest(root / "krillion/prompts.py")
            and digest(dest / "play.py") == digest(Path(__file__).with_name("play.py")),
            "Inference code changed")
    for name in ("adapter_config.json", "adapters.safetensors"):
        require(digest(dest / "adapter" / name) == digest(root / model["adapter_path"] / name),
                "Adapter changed")
    smoke = json.loads((dest / "smoke.json").read_text())
    require(smoke["manifest_sha256"] == digest(dest / "manifest.json") and len(smoke["seconds"]) == 4
            and all(math.isfinite(s) and 0 < s <= 20 for s in smoke["seconds"]), "Invalid reload check")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preview", "build", "verify"])
    args = parser.parse_args()
    root = Path.cwd()
    print(verify(root) if args.action == "verify" else build(root, preview=args.action == "preview"))
