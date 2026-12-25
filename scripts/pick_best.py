"""How much a model could gain by choosing among its own answers, on the 84 dev prompts (dev only, greedy).

  python scripts/pick_best.py --model rft_dc_first=adapters/rft_dc_first_it100 --model base_7b= [--limit 4]
  python scripts/pick_best.py --score-only   # rebuild summary.json and REPORT.md from saved outputs

Each model answers directly with lists of 3 to 16 answers, then with the think-then-pick prompt, one prompt at a time so
the latency is real. Outputs go to results/pick_best/NAME.outputs.jsonl and are never overwritten; a rerun skips
finished runs. Plan and gate: agents/plans/pick-best-answer.md, piece 1.
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from math import comb

import numpy as np

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize
from krillion.prompts import clean_output, parse_final_list, parse_think
from scripts.dev_control import DEFAULT_MODEL, load_dev, summarize

OUT = ROOT / "results" / "pick_best"
SIZES = [3, 5, 8, 12, 16]
SETTINGS = [f"list{n}" for n in SIZES] + ["think"]
FOLLOW_UPS = ["subcat8", "subcat16"]  # only with --settings
THINK_TOKENS = 400
LIMIT_SECONDS = 20.0
GATE_POINTS = 0.10
MIN_SHEET = 1000  # a miss on a smaller sheet is unknown, not wrong (GOAL.md)
RETRIES = 5
# Committed 32-sample dev runs (list prompt, temp 0.7): the same number of independent first answers.
SAMPLES = {"base_7b": "k61_base84", "rft_dc_first": "rft_dc_first_it100_dev84"}


def size(setting):
    return int(setting.lstrip("abcdefghijklmnopqrstuvwxyz"))


def max_tokens(setting):
    if setting == "think":
        return THINK_TOKENS
    return max(80, (30 if setting.startswith("subcat") else 20) * size(setting))


def distinct(answers):
    """Drop repeats. An answer in another script normalizes to nothing but still counts as a (wrong) guess."""
    seen = {}
    for answer in answers:
        seen.setdefault(normalize(answer) or answer, answer)
    return list(seen.values())


def read_output(text, setting):
    """(submitted answers, all listed answers, candidate fit labels)"""
    if setting == "think":
        candidates, submitted = parse_think(text)
        submitted = distinct(submitted)
        return submitted, distinct(submitted + [c[0] for c in candidates]), candidates
    answers = parse_final_list(text)
    if setting.startswith("subcat"):
        answers = [a for a in (clean_output(line.split("|")[0]) for line in answers) if a]
    listed = distinct(answers)[:size(setting)]
    return listed, listed, []


def score_output(text, setting, sheet):
    matcher = SheetMatcher(sheet)
    points = lambda answer: (matcher.lookup(answer, mode="semi_strict") or (None, None, 0))[2]
    submitted, listed, candidates = read_output(text, setting)
    tries, pool = [points(a) for a in submitted[:RETRIES]], [points(a) for a in listed]
    first = tries[0] if tries else 0
    row = {
        "gem@1": float(first == 100),
        "valid@1": float(first > 0),
        "deepcut+@1": float(first >= 85),
        "best_deepcut+": float(max(pool, default=0) >= 85),
        "random_deepcut+": float(np.mean([p >= 85 for p in pool])) if pool else 0.0,
        "retry_points": float(next((p for p in tries if p), 0)),
        "submitted": float(bool(submitted)),
        "listed": len(pool),
        "listed_valid": sum(p > 0 for p in pool),
        "listed_deepcut+": sum(p >= 85 for p in pool),
        "fit_yes_valid": 0, "fit_yes": 0, "fit_valid": 0, "fit_labeled": 0,
    }
    if len(sheet) >= MIN_SHEET:
        for answer, fits, _ in candidates:
            valid = points(answer) > 0
            row["fit_yes_valid"] += fits and valid
            row["fit_yes"] += fits
            row["fit_valid"] += valid
            row["fit_labeled"] += 1
    return row


def ratio(rows, top, bottom):
    """Pooled sum(top) / sum(bottom), with a 95% bootstrap interval over prompts. None if nothing to count."""
    a, b = (np.array([r[f] for r in rows.values()], float) for f in (top, bottom))
    if not b.sum():
        return None
    indices = np.random.default_rng(0).integers(len(a), size=(5000, len(a)))
    tops, bottoms = a[indices].sum(1), b[indices].sum(1)
    draws = tops[bottoms > 0] / bottoms[bottoms > 0]
    return [float(a.sum() / b.sum()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def difference(rows, field, against, other):
    return summarize({k: {"d": r[field]} for k, r in rows.items()},
                     {k: {"d": r[other]} for k, r in against.items()})["d"]


def summarize_run(rows, outputs, deployed):
    """deployed is the same model's list5 rows, the prompt it was trained on, or None if that wasn't run."""
    seconds = [o["seconds"] for o in outputs]
    fields = ["gem@1", "valid@1", "deepcut+@1", "best_deepcut+", "random_deepcut+", "retry_points", "submitted", "listed"]
    out = {
        "metrics": summarize({k: {f: r[f] for f in fields} for k, r in rows.items()}),
        "best_minus_first": difference(rows, "best_deepcut+", rows, "deepcut+@1"),
        "listed_valid_rate": ratio(rows, "listed_valid", "listed"),
        "listed_deepcut_rate": ratio(rows, "listed_deepcut+", "listed"),
        "pick_accuracy": ratio(rows, "deepcut+@1", "best_deepcut+"),
        "random_pick_accuracy": ratio(rows, "random_deepcut+", "best_deepcut+"),
        "fit_precision": ratio(rows, "fit_yes_valid", "fit_yes"),
        "fit_recall": ratio(rows, "fit_yes_valid", "fit_valid"),
        "fit_base_rate": ratio(rows, "fit_valid", "fit_labeled"),
        "fit_labeled": sum(r["fit_labeled"] for r in rows.values()),
        "mean_seconds": float(np.mean(seconds)),
        "max_seconds": float(np.max(seconds)),
        "hit_token_cap": sum(o["tokens"] >= o["max_tokens"] for o in outputs),
    }
    if deployed is not None:
        out["best_minus_list5_first"] = difference(rows, "best_deepcut+", deployed, "deepcut+@1")
        for f in ("valid@1", "deepcut+@1", "retry_points"):
            out[f"{f}_minus_list5"] = difference(rows, f, deployed, f)
    room = out.get("best_minus_list5_first")
    out["gate"] = None if room is None else bool(room[0] >= GATE_POINTS and out["max_seconds"] <= LIMIT_SECONDS)
    return out


def sample_coverage(by_prompt, n):
    """Chance that n of a prompt's 32 saved first answers include a Deep Cut or better, averaged over prompts."""
    rows = {k: {"c": 1 - comb(32 - round(r["deepcut+@1"] * 32), n) / comb(32, n)} for k, r in by_prompt.items()}
    return summarize(rows)["c"]


def generate_runs(models, settings, out, limit):
    from mlx_lm import load

    from krillion.generation import generate

    keys, prompts, _ = load_dev(limit, 0)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for model_name, adapter in models:
        todo = [s for s in settings if not (out / f"{model_name}_{s}.outputs.jsonl").exists()]
        if not todo:
            continue
        sha = None
        if adapter:
            with (ROOT / adapter / "adapters.safetensors").open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
        model, tokenizer = load(DEFAULT_MODEL, adapter_path=str(ROOT / adapter) if adapter else None)
        generate(model, tokenizer, prompts[:1], "list", 1, 0.0, 8)  # warm up, so compiling isn't timed
        for setting in todo:
            cap, rows = max_tokens(setting), []
            for key, prompt in zip(keys, prompts, strict=True):
                started = time.monotonic()
                style = {"style": "think"} if setting == "think" else {
                    "style": setting.rstrip("0123456789"), "max_guesses": size(setting)}
                [[(text, _)]] = generate(model, tokenizer, [prompt], n=1, temp=0.0, max_tokens=cap, **style)
                rows.append({
                    "key": key, "prompt": prompt, "text": text, "seconds": round(time.monotonic() - started, 3),
                    "tokens": len(tokenizer.encode(text, add_special_tokens=False)), "max_tokens": cap,
                    "model": model_name, "setting": setting, "adapter": adapter or None, "adapter_sha256": sha,
                    "base_model": DEFAULT_MODEL, "commit": commit,
                    "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                })
            out.mkdir(parents=True, exist_ok=True)
            with (out / f"{model_name}_{setting}.outputs.jsonl").open("x") as stream:
                stream.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{model_name} {setting}: {len(rows)} prompts, max {max(r['seconds'] for r in rows):.1f} s", flush=True)
            if limit:
                print(rows[0]["prompt"], rows[0]["text"], sep="\n", flush=True)


def load_runs(out):
    runs = {}
    for path in sorted(out.glob("*.outputs.jsonl")):
        outputs = [json.loads(line) for line in path.read_text().splitlines()]
        runs[outputs[0]["model"], outputs[0]["setting"]] = outputs
    return dict(sorted(runs.items(), key=lambda kv: (kv[0][0], (SETTINGS + FOLLOW_UPS).index(kv[0][1]))))


def pct(value, sign=False):
    if value is None:
        return "-"
    form = "{:+.1f}" if sign else "{:.1f}"
    return f"{form.format(100 * value[0])} [{100 * value[1]:.1f}, {100 * value[2]:.1f}]"


def report(runs, controls):
    n = len(next(iter(runs.values()))["by_prompt"])
    lines = [
        "# Choosing among the model's own answers (dev)", "",
        f"{n} dev prompts, greedy, `semi_strict`, one prompt at a time. Percentages with 95% bootstrap intervals over prompts. "
        "`best` is a perfect chooser and `random` a uniform pick, both from every answer the output listed. More answers "
        "raise `best` by luck alone. Misses include real answers the public sheet spells differently.", "",
        "| model | setting | listed | first deepcut+ | best deepcut+ | best - list5 first | best - own first | random | on sheet per answer "
        "| first valid | retry points | max s | gate |", "|" + "---|" * 13,
    ]
    for (model, setting), r in runs.items():
        m = r["metrics"]
        lines.append(
            f"| `{model}` | {setting} | {m['listed'][0]:.1f} | {pct(m['deepcut+@1'])} | {pct(m['best_deepcut+'])} "
            f"| {pct(r.get('best_minus_list5_first'), True)} | {pct(r['best_minus_first'], True)} | {pct(m['random_deepcut+'])} "
            f"| {pct(r['listed_valid_rate'])} | {pct(m['valid@1'])} | {m['retry_points'][0]:.1f} | {r['max_seconds']:.1f} "
            f"| { {True: 'pass', False: 'fail', None: '-'}[r['gate']] } |")
    lines += ["", f"Gate: best - list5 first is at least {100 * GATE_POINTS:.0f} points and every prompt took at most "
              f"{LIMIT_SECONDS:.0f} s. Several sizes are tried, so one narrow pass is weak evidence.", ""]
    if controls:
        lines += ["## Same number of independent samples", "",
                  "Chance that n first answers drawn at temp 0.7 include a Deep Cut or better, from committed 32-sample runs. "
                  "Draws can repeat an answer; list answers can't.", "",
                  "| model | " + " | ".join(f"n={n}" for n in SIZES) + " |", "|" + "---|" * (len(SIZES) + 1)]
        lines += [f"| `{model}` | " + " | ".join(pct(c[str(n)]) for n in SIZES) + " |" for model, c in controls.items()] + [""]
    thinks = {model: r for (model, setting), r in runs.items() if setting == "think"}
    if thinks:
        lines += ["## Untrained think-then-pick", "",
                  f"Pick accuracy: submitted a Deep Cut or better when one was listed. Rule check: sheets of {MIN_SHEET:,}+ answers only.", "",
                  "| model | submitted anything | pick accuracy | random pick | fits precision | fits recall | candidates on sheet "
                  "| deepcut+@1 vs list5 | valid@1 vs list5 | hit token cap |", "|" + "---|" * 10]
        lines += [
            f"| `{model}` | {pct(r['metrics']['submitted'])} | {pct(r['pick_accuracy'])} | {pct(r['random_pick_accuracy'])} "
            f"| {pct(r['fit_precision'])} | {pct(r['fit_recall'])} | {pct(r['fit_base_rate'])} (n={r['fit_labeled']}) "
            f"| {pct(r.get('deepcut+@1_minus_list5'), True)} | {pct(r.get('valid@1_minus_list5'), True)} | {r['hit_token_cap']} |"
            for model, r in thinks.items()] + [""]
    subcats = {run: r for run, r in runs.items() if "best_deepcut+_minus_same_size_list" in r}
    if subcats:
        lines += ["## One subcategory per answer, against the plain list of the same size", "",
                  "| model | setting | best deepcut+ | first deepcut+ | first valid |", "|" + "---|" * 5]
        lines += [f"| `{model}` | {setting} | " + " | ".join(
            pct(r[f"{f}_minus_same_size_list"], True) for f in ("best_deepcut+", "deepcut+@1", "valid@1")) + " |"
            for (model, setting), r in subcats.items()] + [""]
    return "\n".join(lines)


def score_runs(out, limit):
    keys, _, sheets = load_dev(limit, 0)
    saved, rows, runs = load_runs(out), {}, {}
    if not saved:
        raise SystemExit(f"No outputs in {out}")
    for run, outputs in saved.items():
        if [o["key"] for o in outputs] != keys:
            raise ValueError(f"{run} doesn't cover the dev prompts")
        rows[run] = {o["key"]: score_output(o["text"], run[1], sheets[o["key"]]) for o in outputs}
    for (model, setting), outputs in saved.items():
        summary = summarize_run(rows[model, setting], outputs, rows.get((model, "list5")))
        same_size = rows.get((model, f"list{size(setting)}")) if setting.startswith("subcat") else None
        if same_size:
            for f in ("best_deepcut+", "deepcut+@1", "valid@1", "listed"):
                summary[f"{f}_minus_same_size_list"] = difference(rows[model, setting], f, same_size, f)
        runs[model, setting] = summary | {f: outputs[0][f] for f in ("adapter", "adapter_sha256", "commit", "date")} | {
            "by_prompt": rows[model, setting]}
    controls = {}
    for model, name in SAMPLES.items():
        if not limit and any(run[0] == model for run in runs):
            by_prompt = json.loads((ROOT / "results" / f"{name}.summary.json").read_text())["by_prompt"]
            controls[model] = {str(n): sample_coverage(by_prompt, n) for n in SIZES}
    text = report(runs, controls)
    (out / "REPORT.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"split": "dev", "match_mode": "semi_strict", "temp": 0.0, "base_model": DEFAULT_MODEL,
         "independent_samples": controls, "runs": {f"{m}_{s}": r for (m, s), r in runs.items()}}, indent=1))
    print(text)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", default=[], metavar="NAME=ADAPTER", help="empty ADAPTER for the base model")
    parser.add_argument("--settings", default=",".join(SETTINGS), help="comma-separated; also: " + ", ".join(FOLLOW_UPS))
    parser.add_argument("--limit", type=int, help="try a few prompts; writes to results/pick_best/smoke instead")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if unknown := set(args.settings.split(",")) - set(SETTINGS + FOLLOW_UPS):
        parser.error(f"unknown settings: {unknown}")
    if not args.score_only and not args.model:
        parser.error("name at least one --model, or use --score-only")
    out = OUT / "smoke" if args.limit else OUT
    if not args.score_only:
        models = [spec.partition("=")[::2] for spec in args.model]
        generate_runs(models, args.settings.split(","), out, args.limit)
    runs = score_runs(out, args.limit)
    slow = [f"{m}_{s}" for (m, s), r in runs.items() if r["max_seconds"] > LIMIT_SECONDS]
    if args.limit and slow:
        raise SystemExit(f"Over the {LIMIT_SECONDS:.0f} s limit: {', '.join(slow)}")


if __name__ == "__main__":
    main()
