# Pick the best answer: brainstorm, check, choose, and recover from a miss

Asked for by the human on Dec 25: the model should think through k possible answers, choose the rarest one that still
fits the prompt, and learn from a miss by going less rare or rarer. This doc is the master plan. It extends
[reasoning-traces.md](reasoning-traces.md) (trace format, STaR relabeling, latency) with a rule check, a rarity estimate
and a retry order.

Status, Dec 25: pieces 1 and 2 done, both gates passed. Next: pieces 3 and 4, in one thread, as designed below.

## Already tried: `pick_v1` (Dec 18, uncommitted on the Mac)

Reported by the signal-study thread from saved summaries in `.worktrees/krill-pick` (`agents/ideas/pick.md`,
`scripts/prepare_pick.py`, `results/pick_v1_*`); not rechecked here. Three matched 7B LoRAs trained on the control's own
verified samples. Dev, 84 prompts, temp 0.7, 32 samples:

| Model | `deepcut+@1` | vs direct |
|---|---|---|
| Answer directly | 9.1% | |
| List 3, then pick | 8.9% | -0.2 [-2.4, 1.8] |
| List 3, check fit and rarity, then pick | 8.1% | -1.0 [-2.8, 0.8] |

- Greedy gave 10.7% for all three. Checking lowered `valid@1` by 4.7 [-7.6, -1.7] against picking.
- Picking did learn something: it submitted a Deep Cut 8.8% of the time against 6.6% for a uniform choice from its own list
  (+2.1 [1.1, 3.3]). But only 15.4% of lists held a Deep Cut, so even perfect choosing would stop there.
- **What changes:** coverage comes before choosing. Don't repeat a 3-candidate design, and treat the written fit check
  as unproven, since it cost validity. No 40-miss audit was found for these runs.

## Why this is worth doing

The model often writes a better answer than the one it submits. Each saved daily answer is a list of up to 5, and only
the first is scored. Rescoring all 5 on the 111 prompts of Dec 1-18:

| Uncommon and accepted (`uncommon@1`, %) | first answer | first accepted answer in its list | best answer in its list |
|---|---|---|---|
| `base_7b` | 23.4 | 34.2 (+10.8 [6.2, 15.7]) | 58.6 (+35.1 [26.4, 44.2]) |
| `champion_m0` | 25.2 | 36.9 (+11.7 [5.5, 18.9]) | 55.0 (+29.7 [22.2, 36.8]) |
| `rft_dc_first` | 36.0 | 50.5 (+14.4 [7.3, 22.3]) | 65.8 (+29.7 [21.3, 38.3]) |

- Uncommon among players is much easier than an official Deep Cut, so this table overstates the room on dev.
- The last column is a perfect chooser, a ceiling no model will reach. Five guesses also beat one by luck, so read
  it as room to improve, not a forecast. A random pick from `rft_dc_first`'s list scores 26.8, below its first answer.
- When `rft_dc_first`'s first answer misses, a later one is accepted on 33 of 41 prompts. So the retry matters.
- Method: `parse_final_list`, first 5 distinct answers, `score_answer` and the hand-checked spellings from PR 4. Only
  first answers had spellings checked, so later ones are undercounted. Intervals resample days. This is a diagnosis on
  December days: don't tune or choose models on it. Piece 1 repeats it on dev with real tiers.

Earlier tries at choosing (E, rare-DC) changed which answer came first in *training* and left Deep Cut+@1 at 10-12%.
The untested part is letting the model see its own candidates before it commits.

## Distillation was tried too, and it widens coverage

From the inventory in `agents/ideas/dec18-local-experiments.md` (merged, PR 6). Training on Opus 5.5 answers (`distill-opus`, Dec 18) didn't
raise Deep Cut+@1 over the control's 10.2% in any of four checkpoints (A at 100 steps: -1.2 [-4.9, 2.1]). But A at 100 steps
reached a Deep Cut somewhere in 32 samples on 54 of 84 dev prompts, against the control's 40 (+16.7 points [4.8, 27.4]).

It knows more and still says the common thing first, which is the gap choosing is meant to close. **Leading hypothesis:** build the
chooser on `distill_a_it100` instead of the control. Untested. Piece 1 therefore measures its long lists as well.

## Piece 1 result: one list of 8 holds enough to choose from

From `agents/ideas/pick-best-coverage.md` (PR 8). 84 dev prompts, greedy, `deepcut+` in %:

| | list-of-5 first answer | best of 5 | best of 8 | best of 16 |
|---|---|---|---|---|
| `rft_dc_first` | 13.1 | 26.2 | 31.0 (+17.9 [9.5, 26.2]) | 33.3 |
| untouched 7B | 8.3 | 21.4 | 21.4 | 31.0 |
| `distill_a_it100` | 11.9 | 21.4 | 22.6 | 22.6 |

- **Decision:** `rft_dc_first` with 8 candidates. It takes at most 1.8 s, and 16 adds only +2.4 [-2.4, 7.1].
- `distill_a_it100`, the leading hypothesis above, is dropped: its extra coverage shows only across separate samples, and
  within one list it repeats itself.
- Untrained thinking doesn't choose better (-3.6 [-10.7, 3.6]), and its written rule check carries almost no information.
- "Best" is a perfect chooser's ceiling. The best simple rule in piece 2 gained about 2 points, so expect a small part of it.

## Design for pieces 3 and 4 (set Dec 25, before running)

**Honest candidate lists.** `rft_dc_first` was trained on most dev-train prompts, and piece 2 showed such a model replays its
training answers (first answer accepted 94% there against 32% on unseen prompts). A chooser trained on those lists would
rarely see a wrong candidate. So split the dev-train prompts in two, train the `rft_dc_first` recipe on each half, and sample
lists of 8 only for the half each model never saw.

**Arms**, same prompts, final answers, order of answers and training settings:

| Arm | Output |
|---|---|
| Direct | The pick, then the fallbacks |
| Pick | 8 candidates in shuffled order inside `<think>`, then the same pick and fallbacks |
| Check, only if Pick fails its gate on choosing rather than coverage | As Pick, with a fits/doesn't-fit label per candidate and at least 30% wrong candidates |

- **Pick:** the best tier on the sheet; ties go to the lowest word frequency among candidates repeated across lists.
  **Fallbacks:** the other accepted candidates, most repeated first.
- Skip prompts with no accepted candidate. Report how many examples each arm gets, and how many contain a wrong candidate.
- **Primary comparison:** Pick minus Direct on `deepcut+@1`, dev, temp 0.7, 32 samples, one checkpoint fixed beforehand.
  Greedy, `rft_dc_first` and the retry score are reported next to it. Audit 40 misses of each arm.

## Piece 2 result: choosing buys acceptance, less so rarity

From `agents/ideas/choice-signals.md` (merged, PR 6), on dev-train prompts the sampled adapter never trained on:

- **Coverage:** a Deep Cut or better is among 18% of prompts' first 3 distinct candidates, 36% at 8 and 52% at 16. These pool
  independent samples, so one long list may cover less. Piece 1 measures that.
- **Repetition predicts acceptance, weakly.** AUC 0.57 [0.51, 0.64] on the 24 prompts with large sheets, so gate 2 passes
  narrowly. Nothing predicts Deep Cuts well.
- **Rule for training examples:** among accepted candidates take the best tier, then the lowest word frequency among those
  seen in at least 4 of 16 lists. The frequency part gives +15.0 accepted [12.8, 17.2] but only +2.1 `deepcut+@1`
  [0.9, 3.4] over the model's own first answer, and the latter is within noise on large sheets.
- **Fallback order:** most repeated first (+9.5 accepted on the next guess [8.0, 11.1]).
- **`fits: no` examples:** only off-sheet answers seen once, on sheets of 1,000+ answers; about 840 usable.

So piece 3 needs lists of 8 or more and far more wrong candidates than `pick_v1` had (67). Expect acceptance to move before
`deepcut+@1`. The untested `fit_v1` set (`.worktrees/krill-fit`) targets rule-breaking and is a candidate for the same GPU
session.

## What "rare" and "a miss" mean

- **Rare.** On official sheets, the secondhand reports in [krillion-game.md](../krillion-game.md) say tiers are preset
  from how familiar an answer is, not computed from the percentage of players. December's data does have player
  percentages, and those may not be used for training. Both reward uncommon answers, so the plan trains on official
  tiers and also reports `uncommon@1`.
- **Too rare** means the game doesn't accept it. That scores nothing, so the target is the rarest answer the model is
  confident is accepted. Real but unlisted answers fail too.
- **Retry.** Secondhand sources say a rejected guess can be retried until the 25 seconds run out. No source we found
  says an accepted common answer can be replaced, so we assume it can't.

| What happened | What the model should do | Where it learns it |
|---|---|---|
| First answer rejected | Go less rare: next guess is one it is surer of | Order of the answers after the first (same prompt) |
| Accepted but common | Nothing left to do on this prompt; go rarer next time | Training examples where a rarer valid candidate was available |
| Accepted and rare | Keep | Training examples as they are |

The retry order is written up front in one output, because the model isn't told about misses mid-answer. The first answer
stays the headline score (`GOAL.md`); the retry score is secondary.

## Design

One generation from one model. `GOAL.md` allows a `<think>` block, but no outside chooser, tools or best-of-N, so the
choosing has to happen inside the block, within 20 s.

```
<think>
Rule: <what the answer must satisfy>
Candidates:
- <answer> | fits: yes/no | common/uncommon/rare
(6-8 of these)
</think>
<answer>
<pick: rarest candidate that fits>
<fallback: surer>
<fallback: surest>
</answer>
```

Training labels come from official train sheets only:
- `fits: yes` if on the sheet. `fits: no` only if missing from a sheet with at least 1,000 answers. On smaller sheets a
  miss is unknown, so leave the candidate out.
- Rarity from the tier: Plankton, Too Clever and Schooler are common, Rare is uncommon, Deep Cut and gem are rare.
- Candidates are the model's own samples, never sheet answers it didn't produce. Training on unknown answers taught
  invention every time (`sft_high`, both DPO runs).

## Pieces

| # | Piece | Kind | Depends on | Hands back |
|---|---|---|---|---|
| 1 | Measure the room on dev and test the untrained think-then-pick prompt | Code, then one Mac run | nothing | Candidate, pick and retry scores for prompt-only thinking vs answering directly; a reusable scorer |
| 2 | Find which signals say "accepted" and "rare" | Research, CPU | nothing (the Mac's sample pool helps) | How well sample frequency, word frequency and combinations predict acceptance and tier; a rule for choosing and for ordering fallbacks |
| 3 | Build training examples from the model's own samples | Code | 1 (format, scorer), 2 (rule) | Trace dataset and a direct-answer control with the same final answers |
| 4 | Train both and compare on dev | Mac GPU | 3 | Paired results, 40-miss audit, latency |
| 5 | Learn from misses: sample from the trained model, relabel, retrain | Mac GPU | 4 passes | Round 2 result; stop at the first round that doesn't help |
| 6 | Val, then add to daily tracking | Mac GPU | 4 or 5 passes | Promotion decision under `GOAL.md` |

Daily tracking, its data source and its schedule belong to the daily-tracking thread, not this plan.

## Metrics (dev, `semi_strict`, paired bootstrap over prompts)

- **Headline:** `deepcut+@1`. **Guardrails:** `valid@1`, invention and wrong-answer rates from a 40-miss audit, at most
  20 s per prompt.
- **Coverage:** share of prompts with a Deep Cut or better among the candidates.
- **Pick accuracy:** when one is there, how often the model submits it; compared with a random pick from its candidates.
- **Rule check:** precision and recall of `fits`, on sheets with at least 1,000 answers.
- **Retry score:** points of the first accepted answer among the submitted ones.

## Gates (set before running)

| After | Continue if | Otherwise |
|---|---|---|
| 1 | On dev, at some list size that fits in 20 s, the best listed answer beats the same model's first answer in today's list-of-5 format by at least 10 points of `deepcut+`. A fixed reference, because a longer list can weaken its own first answer (`pick_v1` with 3 candidates: about 6) | The limit is getting candidates into one list. Try the unrun `krill-explore` prompts; don't repeat plain distillation, which has failed on the first answer |
| 2 | Some signal beats chance at predicting acceptance among the model's own candidates | Train on sheet labels alone and drop the fallback order rule |
| 4 | The trace model beats the direct-answer control on `deepcut+@1`, paired CI excluding 0, `valid@1` at most 2 points lower | If only retries improve, keep the fallback order without the trace. If coverage is fine but pick accuracy is near random, stop and report |

The untrained prompt failing in piece 1 doesn't stop the plan; it is the baseline that training has to beat.

## Risks

- **Rarity pressure turns into invention.** The project's most repeated failure. Every target is the model's own
  accepted sample, and the audit is required before calling a win.
- **Few negatives.** Only 62 dev-train prompts have sheets of at least 1,000 answers, so the rule check has little to
  learn from. Report how many examples it gets.
- **Checking is closed-book.** The model can't catch what it wrongly believes.
- **Small dev set.** 84 prompts; differences of a few points are noise.
