# Daily held-out tracking (`scripts/daily.py`)

**Idea (the human, Dec 24)** Test the current model on each new day's prompts to follow how much it improves.

**Is it valid?** Yes, as a tracker. Every tracked adapter was trained on days up to Oct 31 at the latest and `GOAL.md`
bars training on December, so each new day is unseen. Measured on the Dec 18 snapshot of the dataset, with limits:

- **No official sheets after Nov 30.** December rows are the answers players submitted, with counts. The dataset's tiers
  there come from submission share (about 94% "krillion"), so the tracker ignores them and reports its own metrics:
  `found@1` (the first answer is one players also gave; absent means unknown) and `uncommon@1` (found, under 0.5% of
  submissions). Don't compare either with `valid@1` or `deepcut+@1`, and never call them gem metrics.
- **New days don't arrive every day.** On Dec 25 the newest day was Dec 18. The script answers whatever days are
  missing, so a gap fills in when the source updates.
- **Some prompts can't be scored.** Of 126 prompts from Dec 1-18, 3 had under 1,000 submissions (one had 2) and 12
  share at least half their answers with a training sheet. That leaves 111, about 6 a day.
- **One day says almost nothing.** Using the greedy dev runs `dcfirst_greedy_dev84` and `ctrl_greedy_dev84`, 7 prompts
  give a 95% interval of about ±36 points on validity, and ±38 on the difference between the two models. Detecting a
  10-point validity gain (80% power) takes about 200 prompts, a bit over a month.

**Method** All models in `configs/daily.json` answer the same prompts with the same greedy decoding. The untouched 7B
is the fixed baseline, and the report gives paired differences from it with CIs that resample whole days. Compare
models on the same days; a raw line over time mostly shows which days were easy. A new model gets a new name and is run
on every past day as well, so its comparison starts with all of December. The script refuses a name whose adapter,
decoding or prompt changed, and refuses days inside a model's `trained_through` date.

**Rules** This is for tracking, not promotion (val) or milestones (test). Picking models by this score turns it into
another dev set. Don't train on any day from Dec 1 on.

## Run it

Needs the Mac with the adapters and MLX, from the main checkout, where `adapters/` is:

```bash
python scripts/daily.py                # download, answer missing days, rewrite results/daily/REPORT.md
python scripts/daily.py --report-only  # rescore saved answers only
```

To run every day at 9:00, add this to `crontab -e` (cron skips days when the Mac is asleep; the next run catches up):

```
0 9 * * * cd /Users/pranavbelligundu/Documents/GitHub/krillion-bot && PYTHONPATH=. .venv/bin/python scripts/daily.py >> results/daily.log 2>&1
```

Commit `results/daily/answers.jsonl` and `REPORT.md`; the downloaded data stays in the ignored `data/raw/daily/`. The
original `data/raw/krillion-answers.jsonl.gz` is never touched.

## Result

Not run with the real models yet: this was built in a cloud session without the adapters or the 7B weights. The first
run on the Mac answers 111 prompts per model.
