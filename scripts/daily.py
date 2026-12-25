"""Test the tracked models on every new day of Krillion prompts and update the trend.

  python scripts/daily.py                # download, answer days not yet answered, rewrite results/daily/REPORT.md
  python scripts/daily.py --report-only  # rebuild the report from saved answers

Models and decoding are in configs/daily.json. Answers are append-only in results/daily/answers.jsonl and are rescored
against the newest counts on every run. A changed model needs a new name; it is then tested on all past days too, so it
can be compared with older models on the same prompts. This is for tracking: promotion still goes through val (GOAL.md).
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path

from krillion.daily import METRICS, MIN_CI_DAYS, compare, day_bootstrap, load_daily, player_uncommon, score_rows
from krillion.data import ROOT, load_splits
from krillion.prompts import list_messages, messages

BASE = "https://raw.githubusercontent.com/Microhx/krillion-answers/main/data/"
# Separate from data/raw/krillion-answers.jsonl.gz, which training and the frozen splits read.
SOURCE = ROOT / "data" / "raw" / "daily" / "krillion-answers.jsonl.gz"
OUT = ROOT / "results" / "daily"
ALIASES = ROOT / "data" / "daily_aliases.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refresh():
    with urllib.request.urlopen(BASE + "manifest.json", timeout=60) as response:
        expected = json.loads(response.read())["files"]["jsonl_gz"]["sha256"]
    if SOURCE.exists() and digest(SOURCE) == expected:
        return
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    part = SOURCE.with_suffix(".part")
    urllib.request.urlretrieve(BASE + "krillion-answers.jsonl.gz", part)
    if digest(part) != expected:
        part.unlink()
        raise SystemExit("Download doesn't match the manifest; kept the previous file")
    part.replace(SOURCE)


def load_answers(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def fingerprint(spec, decoding, root=ROOT):
    """Everything that decides the model's answer. Raises FileNotFoundError if the adapter isn't here."""
    style = decoding["style"]
    chat = list_messages("") if style == "list" else messages("", style)
    adapter = digest(Path(root, spec["adapter"], "adapters.safetensors")) if spec["adapter"] else None
    blob = json.dumps([spec["model"], adapter, decoding, chat], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def pending(name, spec, print_id, saved, prompts):
    """Scorable prompts this model still has to answer, by day. Refuses a reused name or a day it trained on."""
    mine = [r for r in saved if r["name"] == name]
    if any(r["fingerprint"] != print_id for r in mine):
        raise SystemExit(f"{name} changed since its earlier answers. Give the changed model a new name in the config.")
    done = {r["key"] for r in mine}
    days = {}
    for key, p in prompts.items():
        if p.excluded or key in done:
            continue
        if spec["trained_through"] and p.date <= spec["trained_through"]:
            raise SystemExit(f"{name} was trained through {spec['trained_through']}, so {p.date} isn't held out for it")
        days.setdefault(p.date, []).append(p)
    return days


def answer_days(name, spec, decoding, print_id, days, path):
    from mlx_lm import load

    from krillion.generation import generate
    from scripts.dev_control import extract_first_guess

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    model, tokenizer = load(spec["model"], adapter_path=str(ROOT / spec["adapter"]) if spec["adapter"] else None)
    for date, day in days.items():
        outputs = generate(model, tokenizer, [p.prompt for p in day], decoding["style"], 1, decoding["temp"],
                           decoding["max_tokens"])
        now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        with path.open("a") as stream:
            for p, [(text, _)] in zip(day, outputs, strict=True):
                stream.write(json.dumps({
                    "key": p.key, "name": name, "answer": extract_first_guess(text, decoding["style"]), "raw": text,
                    "fingerprint": print_id, "answered_at": now, "commit": commit}) + "\n")
        print(f"{name}: answered {date} ({len(day)} prompts)", flush=True)


def pct(value, signed=False):
    mean, ci = value
    f = (lambda x: f"{100 * x:+.1f}") if signed else (lambda x: f"{100 * x:.1f}")
    return f(mean) + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else " (no CI yet)")


def render(scores, prompts, baseline, decoding, unchecked=0):
    newest = max(p.date for p in prompts.values())
    excluded = Counter(p.excluded for p in prompts.values() if p.excluded)
    lines = [
        "# Daily held-out tracking", "",
        f"Newest day in the data: {newest}. {len(prompts)} prompts since Dec 1, of which {excluded['thin']} are left "
        f"out for too few submissions and {excluded['train_overlap']} for overlapping a training sheet. "
        f"Decoding: `{json.dumps(decoding)}`.", "",
        "`found@1`: the first answer is one players also gave (absent means unknown, not invented). `uncommon@1`: found, "
        "and under 0.5% of submissions. Neither is comparable with `valid@1` or `deepcut+@1` on dev, val or test. "
        f"Differences are paired on the same prompts; 95% CIs resample days and need {MIN_CI_DAYS} days. An interval "
        "that includes 0 is noise.", "",
        f"Unmatched answers not yet checked for other spellings: {unchecked} (each scores a model low if it's "
        "really a match; see `data/daily_aliases.json`).", "",
    ]
    for metric in METRICS:
        lines += [f"## {metric} (%)", "", f"| model | days | prompts | {metric} | vs `{baseline}` |", "|---|---|---|---|---|"]
        for name, r in compare(scores, baseline, metric).items():
            delta = pct(r["delta"], signed=True) if r["delta"] else "-"
            lines.append(f"| `{name}` | {r['days']} | {r['prompts']} | {pct(r['mean'])} | {delta} |")
        if metric == "uncommon@1":
            answered = {k for rows in scores.values() for k in rows}
            players = day_bootstrap({k: player_uncommon(prompts[k]) for k in sorted(answered)})
            lines += ["", f"Average player submission on these prompts: {pct(players)}. This flatters players, whose "
                      "rejected guesses don't seem to be in the data."]
        lines.append("")
    names = list(scores)
    weeks = sorted({dt.date.fromisoformat(k[:10]).isocalendar()[:2] for rows in scores.values() for k in rows})
    lines += ["## By week (found@1 / uncommon@1, %)", "",
              "Prompts differ in difficulty, so compare models within a week, not one week with the next.", "",
              "| week of | " + " | ".join(f"`{n}`" for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    for year, week in weeks:
        cells = []
        for name in names:
            rows = [r for k, r in scores[name].items() if dt.date.fromisoformat(k[:10]).isocalendar()[:2] == (year, week)]
            cells.append(" / ".join(f"{100 * sum(r[m] for r in rows) / len(rows):.0f}" for m in METRICS)
                         + f" (n={len(rows)})" if rows else "-")
        lines.append(f"| {dt.date.fromisocalendar(year, week, 1)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "daily.json")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report-only", action="store_true", help="no download and no model runs")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--since", default="", help="skip unanswered days before this date (YYYY-MM-DD)")
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    decoding = config["decoding"]
    if not (args.no_download or args.report_only):
        refresh()
    prompts = load_daily(SOURCE, load_splits()["train"], json.loads(ALIASES.read_text()))
    newest = max(p.date for p in prompts.values())
    age = (dt.datetime.now(dt.timezone.utc).date() - dt.date.fromisoformat(newest)).days
    print(f"Newest day in the data: {newest} ({age} days ago)")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "answers.jsonl"
    failed = []
    if not args.report_only:
        for name, spec in config["models"].items():
            try:
                print_id = fingerprint(spec, decoding)
            except FileNotFoundError as error:
                print(f"{name}: skipped, {error.filename} not found")
                failed.append(name)
                continue
            days = pending(name, spec, print_id, load_answers(path), prompts)
            days = {d: day for d, day in days.items() if d >= args.since}
            if days:
                answer_days(name, spec, decoding, print_id, days, path)
            else:
                print(f"{name}: no new days")

    saved = load_answers(path)
    scores = score_rows(saved, prompts)
    if not scores:
        raise SystemExit("No scored answers yet")
    unchecked = {(r["key"], r["answer"]) for r in saved if r["key"] in scores.get(r["name"], {})
                 and not scores[r["name"]][r["key"]]["found@1"] and r["answer"] not in prompts[r["key"]].aliases}
    report = render(scores, prompts, config["baseline"], decoding, len(unchecked))
    (args.out / "REPORT.md").write_text(report)
    print("\n" + report)
    last = max(k for rows in scores.values() for k in rows)[:10]
    print(f"Answers for {last}:")
    for r in sorted((r for r in saved if r["key"].startswith(last)), key=lambda r: r["key"]):
        hit = scores[r["name"]].get(r["key"])
        if hit:
            share = f"{100 * hit['share']:.2f}% of submissions" if hit["found@1"] else "not among submissions"
            print(f"  {prompts[r['key']].prompt[:60]:60} {r['name']:14} {r['answer'][:40]} ({share})")
    if failed:
        raise SystemExit(f"Not run, adapter missing: {', '.join(failed)}")


if __name__ == "__main__":
    main()
