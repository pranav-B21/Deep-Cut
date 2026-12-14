"""Train matched ordinary and hindsight replay selectors on fixed training candidate sets."""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import subprocess

import numpy as np

from krillion.data import ROOT
from krillion.her import GOALS, collect, features, fit, predict
from krillion.match import normalize
from scripts.her_collect import DRAWS, training_data, recall

RESULTS = ROOT / "results"


def load_pools(name, split, keys, prompts):
    info = json.loads((RESULTS / f"{name}.summary.json").read_text())
    path = RESULTS / f"{name}.jsonl"
    if info["split"] != split or info["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Candidate provenance mismatch")
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    if [r["key"] for r in rows] != list(keys) or len(set(keys)) != len(keys):
        raise ValueError("Expected exactly the requested split in canonical order")
    for row in rows:
        if row["prompt"] != prompts[row["key"]] or len(row["answers"]) != DRAWS or len(row["logp"]) != DRAWS:
            raise ValueError("Unexpected prompt or candidate count")
    return rows, info


def stats(events, pools):
    return {GOALS[g]: {
        "episodes": sum(e.goal == g for e in events),
        "successes": sum(e.goal == g and e.reward for e in events),
        "unique_successes": len({(e.pool, normalize(pools[e.pool]["answers"][e.action]))
                                 for e in events if e.goal == g and e.reward}),
    } for g in range(len(GOALS))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, choices=[4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not all(s.replace("_", "").isalnum() for s in (args.pool, args.name)):
        parser.error("Use alphanumeric names")
    dest = ROOT / "adapters" / args.name
    report = RESULTS / f"{args.name}.summary.json"
    if dest.exists() or report.exists():
        parser.error("Choose a fresh run name")
    keys, prompts, sheets = training_data()
    pools, source = load_pools(args.pool, "train", keys[:args.limit], prompts)
    counts = {mode: sum(recall(r["answers"], sheets[r["key"]], mode) for r in pools)
              for mode in ("strict", "semi_strict")}
    if not args.limit and 10 * counts["semi_strict"] < len(pools):
        parser.error(f"Insufficient train gem recall: {counts} / {len(pools)}")
    originals = collect(pools, sheets, args.seed)
    hindsight = [r for e in originals if (r := e.hindsight()) is not None]
    if not hindsight:
        parser.error("No lower-tier achievements to replay")
    x = np.stack([features(p) for p in pools])
    config = dict(steps=300, batch_size=64, lr=0.003, seed=args.seed)
    summary = dict(name=args.name, kind="her_selector_train", split="train", prompts=len(pools),
                   base_model=source["base_model"], adapter=source["adapter"],
                   date=datetime.now().astimezone().isoformat(timespec="seconds"),
                   commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   pool=args.pool, config=config, sensitivity_seeds=list(range(args.seed+1, args.seed+5)),
                   gem_prompts=counts, originals=stats(originals, pools),
                   relabeled=stats(hindsight, pools), arms={})
    dest.mkdir(parents=True)
    with (dest / "episodes.jsonl").open("x") as out:
        for e in originals:
            pool = pools[e.pool]
            h = e.hindsight()
            event = dict(asdict(e), key=pool["key"], answer=pool["answers"][e.action],
                         reward=e.reward, replay_goal=h.goal if h else None)
            out.write(json.dumps(event) + "\n")
    for arm in ("ordinary", "her"):
        params, losses = fit(x, originals, hindsight, her=arm == "her", **config)
        path = dest / f"{arm}.npz"
        np.savez(path, **params)
        with np.load(path) as saved:
            np.testing.assert_allclose(predict(params, x), predict(saved, x))
        # Sensitivity seeds vary the optimizer batches and initialization only.
        for offset in range(1, 5):
            repeat, _ = fit(x, originals, hindsight, her=arm == "her",
                            **dict(config, seed=args.seed + offset))
            np.savez(dest / f"{arm}_plus{offset}.npz", **repeat)
        summary["arms"][arm] = dict(loss_first_20=float(np.mean(losses[:20])),
                                    loss_last_20=float(np.mean(losses[-20:])),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with report.open("x") as out:
        json.dump(summary, out, indent=2)
    with (RESULTS / "LEDGER.jsonl").open("a") as out:
        out.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
