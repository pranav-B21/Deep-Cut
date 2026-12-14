"""Evaluate frozen, ordinary replay, and HER choices on the same 84 dev pools."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import subprocess

import numpy as np

from krillion.data import ROOT
from krillion.her import features, predict, GOALS
from krillion.match import SheetMatcher, normalize
from scripts.dev_control import load_dev, summarize
from scripts.her_train import RESULTS, load_pools


def evaluate(pools, sheets, selections, mode):
    """All choices are fixed before the matcher reads any labels."""
    scores = {}
    for i, row in enumerate(pools):
        matcher = SheetMatcher(sheets[row["key"]])
        scores[row["key"]] = np.array([
            hit[2] if (hit := matcher.lookup(a, mode=mode)) else 0 for a in row["answers"]
        ])
    availability = {k: {"valid": float(v.max() > 0), "deepcut": float(v.max() >= 85),
                        "gem": float(v.max() == 100)} for k, v in scores.items()}
    report = {"coverage": summarize(availability)}
    raw = {}
    for arm, choices in selections.items():
        if choices.shape != (len(pools), len(GOALS)):
            raise ValueError("Missing choices")
        report[arm] = {}
        raw[arm] = {}
        selected = [[normalize(r["answers"][j]) for j in actions]
                    for r, actions in zip(pools, choices, strict=True)]
        report[arm]["changed_by_goal"] = sum(len(set(s)) > 1 for s in selected)
        for g, goal in enumerate(GOALS):
            values = {}
            for row, indices in zip(pools, choices, strict=True):
                key = row["key"]
                p = int(scores[key][indices[g]])
                values[key] = {"valid@1": int(p > 0), "deepcut+@1": int(p >= 85),
                               "gem@1": int(p == 100), "points": p}
            raw[arm][goal] = values
            metrics = summarize(values)
            counts = Counter(s[g] for s in selected)
            metric = ("valid@1", "deepcut+@1", "gem@1")[g]
            possible = sum(v[goal] for v in availability.values())
            hits = sum(v[metric] for v in values.values())
            metrics.update(unique_answers=len(counts), max_repeats=max(counts.values()),
                           hits=hits, available=int(possible), conversion=hits/possible if possible else None)
            report[arm][goal] = metrics
    report["her_minus_ordinary"] = {
        g: summarize(raw["her"][g], raw["ordinary"][g]) for g in GOALS
    }
    primary = Counter((raw["her"]["deepcut"][k]["deepcut+@1"] -
                       raw["ordinary"]["deepcut"][k]["deepcut+@1"]) for k in scores)
    report["deepcut_gained_lost"] = [primary[1], primary[-1]]
    return report


def frozen_choices(pools, info):
    """Constrain greedy generation to one of 32 single-token option labels."""
    import mlx.core as mx
    from mlx_lm import load, batch_generate
    adapter = ROOT / info["adapter"]
    if hashlib.sha256((adapter / "adapters.safetensors").read_bytes()).hexdigest() != info["adapter_sha256"]:
        raise ValueError("Candidate generator adapter has changed")
    model, tok = load(info["base_model"], adapter_path=str(adapter))
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ012345")
    ids = [tok.encode(label, add_special_tokens=False) for label in labels]
    if not all(len(t) == 1 for t in ids):
        raise ValueError("Option labels must be single tokens")
    allowed = mx.array([t[0] for t in ids])
    def choose(logits):
        return allowed[mx.argmax(logits[..., allowed], axis=-1)]

    instructions = [
        "Pick the most reliably valid answer.",
        "Pick a real, uncommon answer that meets every constraint and would score a Deep Cut.",
        "Pick the one quirky, memorable, valid answer that an editor would choose as a gem.",
    ]
    result = []
    for start in range(0, len(pools), 4):
        prompts = []
        for row in pools[start:start+4]:
            options = "\n".join(f"{label}. {a}" for label, a in zip(labels, row["answers"], strict=True))
            for instruction in instructions:
                messages = [{"role": "system", "content": "Play Krillion. " + instruction +
                             " Return only the option label."},
                            {"role": "user", "content": row["prompt"] + "\n" + options}]
                prompts.append(tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False))
        output = batch_generate(model, tok, prompts, max_tokens=1, sampler=choose,
                                prefill_batch_size=4, completion_batch_size=12)
        result.extend(labels.index(t) for t in output.texts)
        if start % 16 == 0:
            print("Frozen choices", len(result)//3, flush=True)
        mx.clear_cache()
    return np.array(result).reshape(len(pools), len(GOALS))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--fit", required=True)
    args = ap.parse_args()
    if not all(s.replace("_", "").isalnum() for s in (args.pool, args.name, args.fit)):
        ap.error("Use alphanumeric names")
    path = RESULTS / f"{args.name}.summary.json"
    trace = RESULTS / f"{args.name}.jsonl"
    if path.exists() or trace.exists():
        ap.error("Use a fresh run name")
    keys, prompts, sheets = load_dev(None, 0)
    pools, info = load_pools(args.pool, "dev", keys, dict(zip(keys, prompts, strict=True)))
    train = json.loads((RESULTS / f"{args.fit}.summary.json").read_text())
    train_info = json.loads((RESULTS / (train["pool"] + ".summary.json")).read_text())
    if train["prompts"] != 62 or train["split"] != "train" or any(
        train_info[k] != info[k] for k in ("adapter_sha256", "base_model", "samples", "temp", "style", "seed")
    ):
        ap.error("Unmatched training and evaluation setup")
    x = np.stack([features(p) for p in pools])
    actions = {}
    for arm in ("ordinary", "her"):
        weights = ROOT / "adapters" / args.fit / f"{arm}.npz"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != train["arms"][arm]["sha256"]:
            raise ValueError("Weights changed")
        with np.load(weights) as params:
            actions[arm] = predict(params, x).argmax(axis=1)
    actions["frozen"] = frozen_choices(pools, info)
    with trace.open("x") as out:
        for i,k in enumerate(keys):
            out.write(json.dumps(dict(key=k, **{a: v[i].tolist() for a,v in actions.items()})) + "\n")
    report = dict(name=args.name, kind="her_selector_eval", split="dev", prompts=len(keys),
                  date=datetime.now().astimezone().isoformat(timespec="seconds"),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  pool=args.pool, fit=args.fit, base_model=info["base_model"], adapter=info["adapter"],
                  seed=info["seed"], goals=GOALS)
    for mode in ("semi_strict", "strict"):
        report[mode] = evaluate(pools, sheets, actions, mode)
    report["sensitivity"] = []
    for offset, seed in enumerate(train.get("sensitivity_seeds", []), 1):
        alternate = {}
        for arm in ("ordinary", "her"):
            with np.load(ROOT / "adapters" / args.fit / f"{arm}_plus{offset}.npz") as params:
                alternate[arm] = predict(params, x).argmax(axis=1)
        m = evaluate(pools, sheets, alternate, "semi_strict")
        report["sensitivity"].append(dict(seed=seed, ordinary=m["ordinary"]["deepcut"]["hits"],
                                          her=m["her"]["deepcut"]["hits"],
                                          delta=m["her_minus_ordinary"]["deepcut"]))
    delta = report["semi_strict"]["her_minus_ordinary"]["deepcut"]
    report["distill"] = delta["deepcut+@1"][1] > 0 and delta["valid@1"][0] >= -.02
    with path.open("x") as out:
        json.dump(report, out, indent=2)
    with (RESULTS / "LEDGER.jsonl").open("a") as out:
        out.write(json.dumps(report) + "\n")
    print("Paired primary comparison", delta, "distill", report["distill"])


if __name__ == "__main__":
    main()
