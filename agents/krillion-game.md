# Krillion: rules, scoring and what we know about the answer sheets

This is the reference for facts and assumptions about the game itself. Other docs should link here instead of
restating rules. When a claim here changes, update it here first, then fix the docs that depend on it (listed at
the end).

Every claim is labeled by where it comes from:

| Label | Meaning |
|---|---|
| Official | Stated by krillion.io or its developer in their own words. We have none yet (see "Open questions"). |
| Secondhand | Reported by press, Wikipedia or fan sites, sometimes relaying the developer. Unverified. |
| Measured | Checked in our own data (`data/raw/krillion-answers.jsonl.gz`) or results, with the date and how. |
| Assumption | Something our code, metrics or rules depend on. Say what breaks if it's wrong. |

Last updated 2026-12-17.

## The game

| Fact | Label | Source |
|---|---|---|
| A daily "dive" has 7 prompts, such as "Name a pasta dish". | Measured | 137 of 138 official days have 7 prompts; one has 6 |
| Each prompt gives you 25 seconds. | Secondhand | Wikipedia, fan sites |
| Any accepted answer scores; rarer answers score more. | Secondhand | Wikipedia, PC Guide |
| A miss doesn't end the turn. You can retry until the clock runs out. | Secondhand | Krillion Today ("no echo. try again") |
| Other modes are Puffer Party (multiplayer), Unlimited (paid) and Themed Packs. Noillirk rewards the most common answer. | Secondhand | Wikipedia |
| The game launched July 15, 2026 and is made by a solo developer who goes by "kp". | Secondhand | Wikipedia, Particle |

### Tiers and points

| Tier | Data label | Points |
|---|---|---|
| Plankton | `plankton` | 10 |
| Too Clever | `tooclever` | 15 |
| Schooler | `schooler` | 30 |
| Rare | `rare` | 60 |
| Deep Cut | `deepcut` | 85 |
| One in a Krillion (the "gem") | `krillion` | 100 |

The points are Measured: every row in our data has exactly these tier and score pairs. Too Clever is
Secondhand: Wikipedia describes it as the "go-to obscure pick that isn't actually that obscure", a trap answer worth
less than Schooler. Fan sites also list dive verdicts by total score (Plankton 0-150 up to One in a Krillion 450+),
Secondhand and unverified.

## How sheets and tiers are made

Everything in this section is Secondhand. No official statement has been read directly.

- Tiers are set before anyone plays. They aren't computed from how many players gave an answer. (PC Guide, relaying
  the developer's Reddit Q&A.)
- Many answers are scored mechanically from "familiarity databases that measure how frequently words or names appear
  in written content". The rest get "a combination of AI assistance and manual review". (PC Guide; Wikipedia says
  rarity is "usually determined by how frequently an answer appears in reading and writing".)
- Sheets for prompts with very many possible answers are compiled with LLM help plus manual passes, and Wikipedia
  says valid answers are sometimes unrecognized for that reason.

What this means for us:
- Deep Cut is probably close to "low corpus frequency". That has never been checked in our data (see "Open
  questions").
- A real answer missing from a sheet can be a gap in an LLM-compiled list, not an invention. This fits our audits:
  21 of 40 audited dev misses of the 7B RFT were real answers absent from the sheet (logbook, Dec 13).

An earlier version of `CLAUDE.md` said tiers come from player counts. That was wrong for the official data, and
`GOAL.md` ("Corrections to CLAUDE.md") corrected it on Dec 13.

## The gem (One in a Krillion)

| Fact | Label | Source |
|---|---|---|
| The gem is hand-picked for "fun factor" while still obscure. It isn't simply the rarest answer. | Secondhand | PC Guide (developer via Reddit), Krillion Today, Wikipedia |
| A prompt has 0 to 3 gems, usually 1. | Secondhand | Wikipedia |
| Of 965 official prompts, 734 have 1 gem, 213 have 2, 1 has 3 and 17 have none. 1,163 gems in all. | Measured | Raw data, Dec 17 |
| Gems are shorter than other answers on the same sheet (median 10 vs 13 characters on dev). | Measured | Logbook, Dec 14 |
| Word frequency, length and small embeddings don't pick out the gem: a shallow probe ranked it first on 0 of 61 val prompts. | Measured | Logbook entry 013 |
| Example gems: Strandbeest, Chukudu, Herzogenaurach, "Sausage Rolls for Everyone", Prancercise. | Measured / Secondhand | Our sheets; PC Guide daily lists |

The gem pays 100 against 85 for a Deep Cut, so for game score it matters little. It's the north star in `GOAL.md`
because it's hard, not because it's worth many points.

## Matching: aliases and autocorrect

| Fact | Label | Source |
|---|---|---|
| The game accepts hidden aliases that the published sheets don't list. | Secondhand | Word Finder, Krillion Today |
| Autocorrect tolerates "a letter or two" of typos. A cited example: "sea monkey" is accepted as "sea donkey", an alias of the Threebanded Sheephead. | Secondhand | Krillion Today, quoting an FAQ we haven't seen |
| The developer may have made autocorrect less lenient over time. | Secondhand | Wikipedia (citation needed) |

Our emulation is `SheetMatcher` in `krillion/match.py` (Assumption: it approximates the game, and it undercounts
valid answers because it lacks the hidden aliases). Its modes:

| Mode | What it accepts | Used for |
|---|---|---|
| `strict` | Exact match after normalization | Training rewards where gaming fuzzy matches is a risk |
| `semi_strict` | Plus singular/plural variants and short forms ("X (Y)" → "X", "A: B" → "A") | All `GOAL.md` metrics |
| `fuzzy` | Plus 1 edit from 5 characters, 2 edits from 12 | Older runs; accepts some inventions ("Murexography" → "Museography") |

Scorer history (Measured, Dec 14): until Dec 17, `scripts/evaluate.py` scored first answers with fuzzy matching
whatever `--match-mode` said, while `scripts/dev_control.py` uses `semi_strict`. Since Dec 17 an explicit
`--match-mode` applies to every `evaluate.py` metric; with no flag it keeps the old mix (first answers fuzzy, lists
strict) so old runs reproduce. Pass `--match-mode semi_strict` for `GOAL.md` metrics. Earlier `evaluate.py` runs,
including those that passed `semi_strict`, have fuzzy first-answer numbers: compare runs only within one scorer.

Because of the missing aliases, a miss rate is an upper bound on invention. Read invention from hand audits
(`CLAUDE.md`, "Audit labels"; label `A` is a valid answer the sheet spells differently).

## The dataset we use

Source: [Microhx/krillion-answers](https://github.com/Microhx/krillion-answers). Read its DATA-NOTICE.md before
publishing anything derived from it. Don't commit raw data or sheets.

Measured on the local copy, Dec 17:
- 2.75 million rows. Daily mode has 965 prompts from 2026-07-16 to 2026-11-30. A few thousand rows come from other
  modes (unlimited, movies, sports, geography), and `krillion/data.py` drops them.
- The local copy has no rows after Nov 30 and no `source` field. `GOAL.md` says rows from Dec 1 on carry
  `source: popularity`, with tiers the dataset derives from player counts. Those are not the game's tiers: never
  use them as gem labels or train on them. The 1,163 official gems above are all there will be in this dataset. The
  game still has official tiers for December; only this dataset stopped collecting them (see below).

Checked Dec 24 (Measured):
- Prompts are real. All 21 prompts for Dec 10, 14 and 17 match PC Guide's daily articles. Of 966 prompts from Jul 16 to
  Nov 30 in StruggleYang/krillion-dataset, 939 have the same text as ours once punctuation and case are ignored; the rest
  look like rewordings, e.g. "a pet supply" vs "a supply or product meant for pets". Both datasets say they come from
  the game's public reveal data, so this is not proof that the answers are right.
- The source is one volunteer's unofficial scrape. It was last generated on Dec 18 at 07:36 UTC, while the game had
  reached dive 162 (Dec 24). Some December prompts were captured after only a handful of submissions.

Other sources, checked Dec 26 (Measured unless noted):
- [shosamane/krillion-responses](https://github.com/shosamane/krillion-responses) saves the game's own public answer
  counts, one file per game day from Dec 15, near midnight Eastern when its job runs on time. `scripts/daily.py` uses it from Dec 15. For
  Dec 15-18 it contains every answer in krillion-answers, with far more submissions (6.9 million against 2 on one Dec
  17 prompt). Dec 15 is a partial day (12:23 PM Eastern). No tiers, and no license stated, so don't republish it.
- [imdehydrated/krillion-dataset](https://github.com/imdehydrated/krillion-dataset) has official tier totals through Dec 25
  but at most 10 answers per tier, and lacks Dec 10 and 14. Not used.
- In its samples for Dec 19-23, 94% of Deep Cut answers had under 0.5% of submissions, but so did 83% of Rare and
  40% of Schooler ones. So `uncommon@1` is a loose stand-in for tiers.

Early sheets are partial, and the tier mix shifts with sheet size:

| Month | Prompts | Median sheet size | Deep Cut | Rare | Schooler | Plankton | Too Clever | Gem |
|---|---|---|---|---|---|---|---|---|
| Jul | 111 | 58 | 39.7% | 28.4% | 21.3% | 6.7% | 2.3% | 1.7% |
| Aug | 217 | 69 | 59.6% | 22.2% | 11.9% | 3.7% | 1.5% | 1.1% |
| Sep | 210 | 255 | 84.8% | 10.4% | 3.5% | 1.0% | <0.1% | 0.3% |
| Oct | 217 | 589 | 90.9% | 7.2% | 1.5% | 0.3% | <0.1% | 0.1% |
| Nov | 210 | 2,472 | 96.4% | 3.1% | 0.4% | 0.1% | <0.1% | <0.1% |

Shares are of accepted answers in that month. Too Clever appears on 329 prompts, nearly all before September.

Consequences that our rules rely on:
- An answer missing from a small sheet is unknown, not invalid. `GOAL.md` lets a "not on the sheet" penalty use
  only sheets with at least 1,000 answers.
- Validity depends on sheet size: the untouched 7B is valid 53% of the time on dev sheets under 500 answers and 70%
  above 5,000 (Measured, logbook Dec 14). Compare validity only on the same prompts.
- On held-out sheets about 96% of accepted answers are Deep Cut, so any obscure valid answer usually scores 85.
- Splits are clean: no dev, val or test prompt repeats a train prompt, and no held-out gem appears on a train sheet
  (Measured, Dec 14). The split rules are in `GOAL.md` and `data/splits.json`.

## Assumptions our metrics and rules make

| Assumption | Where | If it's wrong |
|---|---|---|
| The first answer is the submission; up to 4 more count only as retries after misses | `GOAL.md` deliverable, `game_score` | The retry rule is Secondhand. If misses cost time or points, `game_score` overstates list models |
| `semi_strict` matching is close enough to the game's autocorrect | All `GOAL.md` metrics | Validity and Deep Cut rates shift together for all runs; comparisons mostly hold |
| Tiers on official sheets are the game's real tiers, fixed per prompt | Every tier-based metric and reward | If sheets were edited after publication, labels for early days may be stale |
| The gem is an editorial pick, so rarity alone won't find it | `GOAL.md` research agenda | If gems were simply the rarest answers, rarity training would be aimed correctly |

## Open questions

- Read an official statement. The developer's Reddit Q&A
  (r/Krillion/comments/1wefalx, "Krillion dev answers your questions") couldn't be fetched on Dec 17; the PC Guide
  summary is all we have.
- Check whether word frequency predicts tier on our train sheets, using `wordfreq` Zipf scores by tier. If it does,
  it could score answers on small sheets where absence means unknown. Offline resources like this are allowed at
  training time.
- Do sheets change after a day is published (new aliases, re-tiering)? Our copy is a snapshot.
- What is the real alias list? An estimate is possible from audit label `A` rates.

## Other tools and datasets

None of these fine-tune a model, and none reports a score or hit rate (checked Dec 17).
- [krillion-helper](https://github.com/YourAverageCow/krillion-helper): a userscript that asks any model for rare
  answers, filters out invented answers with an optional second pass, and learns from the tier the game reveals.
- [krillionbot](https://github.com/chrys5/krillionbot): plays Puffer Party from a saved answer bank and only falls
  back to an LLM.
- [StruggleYang/krillion-dataset](https://github.com/StruggleYang/krillion-dataset): CC BY 4.0, per-tier counts but
  only up to 10 sample answers per tier, so not a full-sheet replacement.

## Sources

- [Wikipedia: Krillion](https://en.wikipedia.org/wiki/Krillion) (read Dec 17)
- [PC Guide, Dec 14 dive 152](https://www.pcguide.com/news/todays-krillion-prompts-answers-including-one-in-a-krillion-for-december-14-dive-152/), relaying the developer's Reddit Q&A
- [Krillion Today: how Krillion works](https://krilliontoday.com/how-krillion-ai-works) (fan site, not affiliated)
- [Particle: Krillion AI-scored trivia](https://particle.news/story/krillion-ai-scored-daily-trivia-game-draws-millions) (news summary)
- [Word Finder: Krillion answers](https://www.thewordfinder.com/misc-solvers/krillion-answers/)
- Not about krillion.io: [playkrilliongame.com](https://playkrilliongame.com/is-krillion-ai) is a separate
  Krillion-inspired game with its own rules (Wikidata questions, Study Dive). Don't cite it for krillion.io.

## Docs that rely on this one

`CLAUDE.md` (Game facts), `GOAL.md` (Corrections, Gem labels are finite, Early train sheets are partial),
`README.md`, `agents/overview.md` (section 2), `agents/research.md`, `agents/plans/README.md`,
`agents/plans/evaluation.md`, `agents/plans/rl.md`, `agents/plans/goal-conditioned-rl.md`,
`agents/plans/wiki-tool-agent.md`, `agents/plans/knowledge-base-player.md`, `agents/plans/reasoning-traces.md`,
`agents/plans/steering-vector.md`, `writeup/blog-draft.md`.
