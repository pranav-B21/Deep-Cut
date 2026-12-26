"""Test the tracked models on every new day of Krillion prompts and update the trend.

  python scripts/daily.py                # download, answer days not yet answered, rewrite results/daily/REPORT.md
  python scripts/daily.py --report-only  # rebuild the report from saved answers
  python scripts/daily.py --review       # go through answers no player gave, then rebuild the report

Every run also writes results/daily/view.html, a local page with each prompt, answer and verdict.

Models and decoding are in configs/daily.json. Answers are append-only in results/daily/answers.jsonl and are rescored
against the newest counts on every run. A changed model needs a new name; it is then tested on all past days too, so it
can be compared with older models on the same prompts. This is for tracking: promotion still goes through val (GOAL.md).
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

from krillion.daily import (LABELS, METRICS, MIN_CI_DAYS, compare, day_bootstrap, load_daily, player_uncommon,
                            read_responses, score_rows, suggestions)
from krillion.daily_view import render_page
from krillion.data import ROOT, load_splits
from krillion.prompts import list_messages, messages

BASE = "https://raw.githubusercontent.com/Microhx/krillion-answers/main/data/"
# Separate from data/raw/krillion-answers.jsonl.gz, which training and the frozen splits read.
SOURCE = ROOT / "data" / "raw" / "daily" / "krillion-answers.jsonl.gz"
# From this day on, player counts come from here instead: one file per game day, still updated.
RESPONSES_URL = "https://raw.githubusercontent.com/shosamane/krillion-responses/main/data/"
RESPONSES_START = dt.date(2026, 12, 15)
RESPONSES = SOURCE.parent / "responses"
RECHECK_DAYS = 7  # a saved day can still be replaced by a fuller count
OUT = ROOT / "results" / "daily"
REVIEWS = ROOT / "data" / "daily_reviews.json"
DONE = SOURCE.with_name("last_run")
GPU_JOBS = r"mlx_lm|scripts/(evaluate|dev_control|grpo_train|dpo_train|gem_rank|gem_rank_lm|prepare_rft|eval_agent|sample_pool|daily)\.py"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refresh():
    if not SOURCE.exists():
        refresh_answers()
    refresh_responses(dt.datetime.now(ZoneInfo("America/New_York")).date())


def refresh_answers():
    """The training sheets and the Dec 1-14 counts. Neither changes any more, so one download is enough."""
    with urllib.request.urlopen(BASE + "manifest.json", timeout=60) as response:
        expected = json.loads(response.read())["files"]["jsonl_gz"]["sha256"]
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    part = SOURCE.with_suffix(".part")
    urllib.request.urlretrieve(BASE + "krillion-answers.jsonl.gz", part)
    if digest(part) != expected:
        part.unlink()
        raise SystemExit("Download doesn't match the manifest")
    part.replace(SOURCE)


def refresh_responses(today):
    """Fetch finished game days we don't have, and recent ones that changed. Days nobody published are skipped."""
    RESPONSES.mkdir(parents=True, exist_ok=True)
    etag_file = RESPONSES / "etags.json"
    etags = json.loads(etag_file.read_text()) if etag_file.exists() else {}
    for i in range((today - RESPONSES_START).days):
        day = RESPONSES_START + dt.timedelta(days=i)
        path = RESPONSES / f"krillion_{day}.zip"
        if path.exists() and (today - day).days > RECHECK_DAYS:
            continue
        request = urllib.request.Request(RESPONSES_URL + path.name)
        if path.exists() and path.name in etags:
            request.add_header("If-None-Match", etags[path.name])
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body, etag = response.read(), response.headers["ETag"]
        except urllib.error.HTTPError as error:
            if error.code in (304, 404):
                continue
            raise
        part = RESPONSES / "part" / path.name
        part.parent.mkdir(exist_ok=True)
        part.write_bytes(body)
        read_responses(part)  # raises if the file is damaged or holds another day
        part.replace(path)
        etags[path.name] = etag
        etag_file.write_text(json.dumps(etags, indent=1))


def response_files():
    return sorted(RESPONSES.glob("krillion_*.zip"))


def run_token(config):
    """Changes when the downloaded data or the tracked models change."""
    return "".join(digest(p) for p in [SOURCE, *response_files(), config])


def missing_days(prompts):
    """Days inside the covered range that no source has."""
    have = {dt.date.fromisoformat(p.date) for p in prompts.values()}
    return [str(d) for i in range((max(have) - min(have)).days) if (d := min(have) + dt.timedelta(days=i)) not in have]


def busy():
    """Why a scheduled run should wait for the next hour, or None."""
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if branch != "main":
        return f"on branch {branch or 'detached'}, not main"
    pids = subprocess.run(["pgrep", "-f", GPU_JOBS], capture_output=True, text=True).stdout.split()
    if set(pids) - {str(os.getpid())}:
        return "another model job is running"
    return None


def notify():
    subprocess.run(["/usr/bin/osascript", "-e", 'display notification "Open results/daily/view.html to see the answers." '
                    'with title "New Krillion results"'], timeout=15)


def unreviewed(saved, scores, prompts):
    """(key, answer) for misses nobody has reviewed yet, without saying which model gave them."""
    return sorted({(r["key"], r["answer"]) for r in saved if r["key"] in scores.get(r["name"], {})
                   and not scores[r["name"]][r["key"]]["found@1"] and r["answer"] not in prompts[r["key"]].reviews})


def review(todo, prompts, path, ask=input):
    """Record a match or a label for each miss, saving after every answer."""
    reviews = json.loads(path.read_text())
    labels = ", ".join(f"{c.lower()} = {t}" for c, t in LABELS.items())
    print(f"{len(todo)} answers to review. Pick a number if it's the same answer in other words. Otherwise: {labels}. "
          "q quits, Enter skips.")
    for key, answer in todo:
        options = suggestions(prompts[key], answer)
        print(f"\n{prompts[key].prompt}\n  Model said: {answer}")
        for i, option in enumerate(options, 1):
            print(f"    {i}. {option}")
        while True:
            reply = ask("> ").strip().upper()
            if reply in ("", "Q") or reply in LABELS or (reply.isdigit() and 1 <= int(reply) <= len(options)):
                break
            print("  Type a number from the list, a letter, Enter or q")
        if reply == "Q":
            break
        if reply:
            entry = {"label": reply} if reply in LABELS else {"match": options[int(reply) - 1]}
            reviews.setdefault(key, {})[answer] = prompts[key].reviews[answer] = entry
            path.write_text(json.dumps(dict(sorted(reviews.items())), indent=1, ensure_ascii=False) + "\n")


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
        f"Days with no data: {', '.join(missing_days(prompts)) or 'none'}. Decoding: `{json.dumps(decoding)}`.", "",
        "`found@1`: the first answer is one players also gave (absent means unknown, not invented). `uncommon@1`: found, "
        "and under 0.5% of submissions. Neither is comparable with `valid@1` or `deepcut+@1` on dev, val or test. "
        f"Differences are paired on the same prompts; 95% CIs resample days and need {MIN_CI_DAYS} days. An interval "
        "that includes 0 is noise.", "",
        f"Unmatched answers not yet checked for other spellings: {unchecked} (each scores a model low if it's "
        "really a match; see `data/daily_reviews.json`).", "",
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
    ap.add_argument("--review", action="store_true", help="review answers no player gave (implies --report-only)")
    ap.add_argument("--scheduled", action="store_true", help="for scripts/daily_schedule.py: stop early if nothing is new")
    ap.add_argument("--since", default="", help="skip unanswered days before this date (YYYY-MM-DD)")
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    decoding = config["decoding"]
    args.report_only = args.report_only or args.review
    if args.scheduled:
        print(f"[{dt.datetime.now():%F %T}] ", end="", flush=True)
        if reason := busy():
            return print(f"Waiting: {reason}")
        try:
            refresh()
        except OSError as error:
            return print(f"Download failed, trying again next time: {error}")
        if DONE.exists() and DONE.read_text() == run_token(args.config):
            return print("Nothing new")
    elif not (args.no_download or args.report_only):
        refresh()
    prompts = load_daily(SOURCE, load_splits()["train"], json.loads(REVIEWS.read_text()),
                         response_files())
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
    if args.review:
        review(unreviewed(saved, scores, prompts), prompts, REVIEWS)
        scores = score_rows(saved, prompts)
    unchecked = unreviewed(saved, scores, prompts)
    report = render(scores, prompts, config["baseline"], decoding, len(unchecked))
    (args.out / "REPORT.md").write_text(report)
    page = args.out / "view.html"
    page.write_text(render_page(saved, scores, prompts))
    print("\n" + report)
    last = max(k for rows in scores.values() for k in rows)[:10]
    print(f"Answers for {last}:")
    for r in sorted((r for r in saved if r["key"].startswith(last)), key=lambda r: r["key"]):
        hit = scores[r["name"]].get(r["key"])
        if hit:
            share = f"{100 * hit['share']:.2f}% of submissions" if hit["found@1"] else "not among submissions"
            print(f"  {prompts[r['key']].prompt[:60]:60} {r['name']:14} {r['answer'][:40]} ({share})")
    print(f"\nEvery prompt and answer: open {page}")
    if unchecked:
        print(f"{len(unchecked)} answers need review: run this script with --review")
    if failed:
        raise SystemExit(f"Not run, adapter missing: {', '.join(failed)}")
    if args.scheduled:
        DONE.write_text(run_token(args.config))
        notify()


if __name__ == "__main__":
    main()
