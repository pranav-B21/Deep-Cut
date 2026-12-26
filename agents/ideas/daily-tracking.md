# Daily held-out tracking (`scripts/daily.py`)

**Idea (the human, Dec 24)** Test the current model on each new day's prompts to follow how much it improves.

**Is it valid?** Yes, as a tracker. Every tracked adapter was trained on days up to Oct 31 at the latest and `GOAL.md`
bars training on December, so each new day is unseen. Measured on the Dec 18 snapshot of the dataset, with limits:

- **We have no official sheets after Nov 30.** The game has them, our sources don't. December rows are the answers players submitted, with counts. The dataset's tiers
  there come from submission share (about 94% "krillion"), so the tracker ignores them and reports its own metrics:
  `found@1` (the first answer is one players also gave; absent means unknown) and `uncommon@1` (found, under 0.5% of
  submissions). Don't compare either with `valid@1` or `deepcut+@1`, and never call them gem metrics.
- **New days don't arrive every day.** On Dec 26 the newest day was Dec 23. The script answers whatever days are
  missing, so a gap fills in when the source updates.
- **Some prompts can't be scored** (figures from the first source, see "Data"). Of 126 prompts from Dec 1-18, 3 had under 1,000 submissions (one had 2) and 12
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

Each run also writes `results/daily/view.html`: every prompt, each model's answer and its verdict, with filters. It quotes
prompts and player answers, so it is gitignored (the repo is public).

To run whenever there is new data, use `python scripts/daily_schedule.py install` (also `status`, `uninstall`). A launchd job
checks for new or changed days every hour and only loads models if the data or `configs/daily.json` changed. It waits if
the checkout isn't on `main` or another model job is running, and shows a notification after new results. It never
commits. The log is `results/daily.log`.

Commit `results/daily/answers.jsonl` and `REPORT.md`; the downloaded data stays in the ignored `data/raw/daily/`. The
original `data/raw/krillion-answers.jsonl.gz` is never touched.

## Data

Dec 1-14 comes from Microhx/krillion-answers, which stopped at Dec 18. From Dec 15 the counts come from
shosamane/krillion-responses ([comparison](../krillion-game.md#the-dataset-we-use)), chosen by the human on Dec 26. The script
downloads finished days only, checks the last 7 for fuller counts, and lists any day nobody published in the report.
Training files are untouched. Dec 1-14 counts are less complete, so compare models within a day, not one half of December
with the other.

## Spelling matches

`semi_strict` misses real matches such as "Prince Zuko" for "Zuko". `data/daily_reviews.json` records every reviewed miss
as a match with the sheet's spelling, or a label: R real and fits, W breaks the prompt, I invented, F bad format, U
unsure. `python scripts/daily.py --review` walks through new misses without naming the model. Accept a match only when both name the same thing: "Fennec
fox" is "Fennec", but "Gold Miner" isn't "Miner", and a guess that breaks the prompt's rule stays a miss. The report counts misses not checked yet.

## Rescored on the fuller counts (Dec 26, same 111 prompts and answers)

| model | found@1 | uncommon@1 | uncommon@1 vs 7B |
|---|---|---|---|
| `base_7b` | 61.3 | 24.3 | |
| `champion_m0` | 70.3 | 27.0 | +2.7 [-7.1, +11.6] |
| `rft_dc_first` | 64.9 | 37.8 | +13.5 [+0.9, +24.1] |

Players: 37.0. Small moves, same picture: the gain's interval now just clears 0, so still call it borderline. All unmatched
Dec 15-18 answers were compared again with the fuller lists, which added one spelling match (for the champion). The three
thin Dec 17 prompts are now scorable, and Dec 19-23 adds 31, so 34 prompts wait for the next run on the Mac. One Dec 15
prompt reads "physically retracts" in the new source; the saved answers were to "retracts".

## Result (Dec 24, 111 prompts from Dec 1-18)

Greedy, paired against the untouched 7B. "Before" is without the spelling matches; 32 of 144 distinct misses matched,
which changed 13 answers for the 7B, 13 for the champion and 9 for `rft_dc_first`.

| model | found@1 before | found@1 | uncommon@1 before | uncommon@1 | uncommon@1 vs 7B |
|---|---|---|---|---|---|
| `base_7b` | 49.5 | 61.3 | 18.9 | 23.4 | |
| `champion_m0` | 57.7 | 69.4 | 20.7 | 25.2 | +1.8 [-8.0, +10.5] |
| `rft_dc_first` | 55.0 | 63.1 | 31.5 | 36.0 | +12.6 [+0.0, +23.8] |

`rft_dc_first`'s rarity gain is the same size as before, but its interval now touches 0, so it is borderline. The
average player submission is uncommon 36.9% of the time, level with `rft_dc_first` (-0.9 [-11.2, +10.6]) and above the
other two. Players' rejected guesses don't seem to be in the data, so that flatters players. Among matched answers
only, `rft_dc_first` is uncommon 57.1% of the time against 37.9% for players on the same prompts (+19.3 [+7.0, +33.1]).

Why answers had no match (distinct from the spelling matches above):

| model | breaks the prompt | invented | bad format | real, fits | unsure |
|---|---|---|---|---|---|
| `base_7b` | 20 | 8 | 3 | 5 | 7 |
| `champion_m0` | 16 | 3 | 0 | 6 | 9 |
| `rft_dc_first` | 22 | 4 | 0 | 5 | 10 |

Limits: one agent made the spelling calls and labels from memory, without looking answers up, and it had already seen `rft_dc_first`'s misses under its name before the
pooled check. Several misses break the prompt's rule (Settlers of Catan as a game without dice), which points at rule
following as the next thing to train.
