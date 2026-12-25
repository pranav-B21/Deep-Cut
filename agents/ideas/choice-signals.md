# What predicts that the model's own answer is accepted, and rare? (Dec 25, CPU only)

Piece 2 of the pick-best-answer plan (`agents/plans/pick-best-answer.md`, PR 5). Asked for by the human on Dec 25.

## Verdict

- **How often the model repeats an answer predicts acceptance, not rarity.** On prompts it never trained on, answers
  that appear in 1 of 16 lists are accepted 16% of the time, 2-3 lists 46%, 4-7 lists 58%, 13 or more 72%.
- **No signal finds Deep Cuts well.** The best simple rule adds 2.1 points of Deep Cut+@1 [0.9, 3.4] over the model's own
  first answer. The same rule adds 15 points of acceptance and 6 game points. Choosing mostly buys safety.
- **The model's first answer is worse than a random pick from its own list on unseen prompts:** accepted 31.9% against
  36.5% (difference 4.7 [3.4, 6.0]), with the same Deep Cut rate. Training it to lead with rare answers made it lead
  with risky ones.
- **Candidate coverage is the tighter limit.** With 3 candidates, only 18% of unseen prompts have a Deep Cut on the
  list; with 8, 36%; with 16, 52%.
- **A trained think-then-pick model already exists and didn't help** (`pick_v1`, Dec 18, uncommitted until now; below).

## Recommended rule

Sampling 16 lists isn't allowed at inference, so this is a rule for building training examples, not for play.

1. **Pick:** among the candidates the sheet accepts, the rarest word frequency (`phrase_zipf`) seen in **at least 4 of 16**
   lists. If none qualifies, the most repeated one. When tiers are known, use the tier first and Zipf only for ties.
2. **Fallback order:** the remaining candidates, **most repeated first**. After a rejected first answer, that makes the
   next guess accepted 45.8% of the time instead of 36.3% (+9.5 [8.0, 11.1]). So "go less rare after a miss" is right for
   the next guess. If the player has time for the whole list, the order hardly matters: total retry points change
   by −0.8 [−1.3, −0.4].
3. **`fits: no` labels:** use off-sheet answers seen in **only 1 of 16** lists, on sheets of 1,000+ answers. Hand-review
   anything repeated. Off-sheet answers the model repeats are often right (table below).

The threshold of 4 came from this data; 2, 4 and 8 give about the same result. Gate for piece 2 ("some signal beats chance at
predicting acceptance"): **passed**, but only just on frequency alone in the strictest slice (AUC 0.57 [0.51, 0.64]).

## Numbers

Data: 657 dev-train prompts, 16 lists each at temp 1.0 from `rft_clean657_it100`; up to 5 distinct answers per list,
`semi_strict` match. 95% intervals resample prompts. Combined models are logistic, 5-fold by prompt. AUC is the mean
within-prompt AUC: 0.5 is chance, below 0.5 means lower values are better.

**Read the "unseen" columns.** The sampled adapter was trained on 317 of these prompts and replays those lists: its
first answer is accepted 94% of the time there. The 340 unseen prompts are the honest test, though they lean hard,
because a prompt was left out of that training when the base model had fewer than 2 accepted answers.

| Signal | Accepted, unseen, sheets ≥1,000 (24 prompts) | Accepted, unseen, all sheets* (340) | Accepted, trained, sheets ≥1,000 (38) | Deep Cut+ if accepted, unseen (all sheets) |
|---|---|---|---|---|
| times sampled (of 16) | 0.571 [0.507, 0.635] | 0.648 [0.634, 0.663] | 0.755 [0.720, 0.792] | 0.442 [0.409, 0.475] |
| position in list | 0.581 [0.527, 0.630] | 0.588 [0.574, 0.602] | 0.383 [0.331, 0.435] | 0.419 [0.383, 0.455] |
| word frequency (Zipf) | 0.617 [0.551, 0.679] | 0.651 [0.633, 0.667] | 0.609 [0.550, 0.666] | 0.336 [0.297, 0.374] |
| Zipf + length | 0.623 [0.569, 0.679] | 0.710 [0.693, 0.727] | 0.689 [0.637, 0.738] | 0.673 [0.634, 0.712] |
| everything | 0.666 [0.591, 0.736] | 0.759 [0.743, 0.775] | 0.860 [0.830, 0.888] | 0.678 [0.639, 0.714] |

*On small sheets a missing answer is unknown and is scored here as not accepted. Use this column to compare signals and
rules, not as a true acceptance rate. The ≥1,000 column follows the project rule but has 24 prompts.

- Common words are more often accepted and less often Deep Cuts. Safety and rarity pull against each other.
- Later items are accepted *more* often on unseen prompts.

### Choosing inside one list, unseen prompts (%, difference from the model's own first answer)

| Rule | Accepted, all sheets | Deep Cut+@1, all sheets | Points@1, all sheets | Points@1, sheets ≥1,000 |
|---|---|---|---|---|
| own first answer | 31.9 | 7.6 | 14.8 | 12.0 |
| random | +4.7 [3.4, 6.0] | −0.7 [−1.6, 0.1] | +1.4 [0.5, 2.2] | +0.6 [−1.9, 3.0] |
| most repeated | +16.7 [14.7, 18.9] | +0.6 [−0.4, 1.6] | +5.5 [4.3, 6.8] | +3.0 [0.4, 6.1] |
| lowest Zipf, no filter | −3.6 [−5.4, −1.8] | 0.0 [−1.2, 1.3] | −0.4 [−1.6, 0.8] | −0.4 [−4.3, 3.8] |
| **lowest Zipf, seen in ≥4 lists** | **+15.0 [12.8, 17.2]** | **+2.1 [0.9, 3.4]** | **+6.3 [5.1, 7.5]** | **+4.5 [1.3, 8.1]** |
| logistic, expected points | +19.6 [17.5, 21.7] | +1.3 [0.3, 2.5] | +7.2 [5.9, 8.5] | +3.0 [0.0, 5.9] |
| logistic, only what one list shows | +13.9 [12.0, 15.9] | −0.4 [−1.5, 0.7] | +4.0 [2.9, 5.2] | +0.7 [−2.5, 3.7] |
| perfect chooser | +31.6 [29.6, 33.5] | +11.3 [9.7, 12.9] | +19.3 [17.9, 20.7] | +15.4 [11.3, 19.7] |

- About ten rules were compared, so a 2-point gain is a lead, not a finding. On the 24 large-sheet prompts it is
  +1.3 [−1.3, 4.7], within noise.
- Frequency comes from the prompt's other 15 lists, so a list never votes for itself.
- "Only what one list shows" (position, Zipf, length) improves acceptance but not Deep Cuts.

### Coverage: is there anything good to choose? (unseen, all sheets, % of prompts)

| Distinct candidates read | 1 | 3 | 5 | 8 | 12 | 16 | 24 | all (median 33) |
|---|---|---|---|---|---|---|---|---|
| any accepted | 32 | 63 | 75 | 84 | 90 | 94 | 97 | 99 |
| a Deep Cut or better | 8 | 18 | 27 | 36 | 45 | 52 | 60 | 68 |

These candidates come from independent samples; one long list may cover less. Missing answers count as misses, so small
sheets understate both rows. On the 24 large-sheet prompts the second row is close (17, 24, 34, 45, 52 at 3 to 16).

### Training examples available

| | Count |
|---|---|
| accepted candidates (`fits: yes`) | 4,991 on 652 prompts, 1,541 of them Deep Cut or better |
| prompts with both a Deep Cut+ and a commoner accepted candidate | 487 |
| off-sheet candidates on 62 sheets ≥1,000 (`fits: no`) | 1,064; 967 seen once |
| estimated truly wrong or invented, after the audit | about 900, of which about 400 are real answers to the wrong question |

Audit of 82 off-sheet answers, labeled by an agent from general knowledge without looking them up
(`results/choice_signals_train657.audit.jsonl`):

| Times sampled | n | actually fits (A or F) | wrong (W) | invented (I) |
|---|---|---|---|---|
| 1 | 30 | 4 (13%) | 11 | 15 |
| 2-3 | 30 | 9 (30%) | 17 | 4 |
| 4+ (all 22) | 22 | 8 (36%) | 13 | 1 |

Repeated mistakes are mostly rule-breaking, not invention: "Echidna" for an animal ending in Y, "ears" for a body part people
have more than two of. Repetition can't catch these.

## `pick_v1`: the think-then-pick experiment already run on Dec 18

Found in the local worktree `.worktrees/krill-pick` (Codex, with its own idea note `pick.md`); never committed. Three
matched 7B LoRAs trained on 766 examples from this same pool: answer directly; list 3 candidates, then pick; list,
label each candidate, then pick. Dev, 84 prompts, one run each.

| Run | Decoding | valid@1 | Deep Cut+@1 | Deep Cut+ on its list |
|---|---|---|---|---|
| `pick_v1_direct_dev84` | temp 0.7, 32 samples | 43.9 [38.8, 49.3] | 9.1 [5.8, 13.1] | - |
| `pick_v1_pick_dev84` | same | 46.8 [41.1, 52.4] | 8.9 [6.0, 12.4] | 15.4 |
| `pick_v1_check_dev84` | same | 42.1 [36.8, 47.5] | 8.1 [5.6, 11.2] | 15.5 |
| `pick_v1_direct_greedy_dev84` | greedy | 61.9 [52.4, 71.4] | 10.7 [4.8, 17.9] | - |
| `pick_v1_pick_greedy_dev84` | greedy | 66.7 [57.1, 76.2] | 10.7 [4.8, 17.9] | 14.3 |
| `pick_v1_check_greedy_dev84` | greedy | 66.7 [56.0, 76.2] | 10.7 [4.8, 17.9] | 16.7 |

- Paired at temp 0.7, Deep Cut+@1: pick − direct −0.2 [−2.4, 1.8]; check − direct −1.0 [−2.8, 0.8]. Check − pick on
  valid@1: −4.7 [−7.6, −1.7].
- **Its picks are risky, not good.** From its own lists, `pick` submits an accepted answer 47.5% of the time; a random
  item from the same lists would be accepted 58.8%. It gets 2.2 points more Deep Cuts than random and the same game
  points.
- **Our rule on the same lists**, with the cutoff fixed beforehand at a quarter of the prompt's other generations:
  accepted +24.1 [19.2, 28.7], points +4.3 [1.9, 6.7], Deep Cut+@1 −1.2 [−3.5, 1.3]. It beats the model's choice on
  safety and points, not on the headline metric.
- **Its written checks carry little information.** Of 1,765 candidates it labeled "deep", 11% were Deep Cuts and 64%
  weren't on the sheet (15% and 62% on sheets ≥1,000). It wrote "reject" on 95 of about 7,800 candidates, while
  43% were off-sheet. Only 67 of its 766 training examples contained a wrong answer.

The other Dec 18 experiments are listed in [dec18-local-experiments.md](dec18-local-experiments.md).
Two related sets have data but no results that we could find, and no adapter under those names in `adapters/`:
- `pick_gap_v1`: the same 766 rows with 84 lower-tier targets swapped for Deep Cuts (619 → 703).
  It tests teacher answers only where the 7B never found one (`gap-distill.md`).
- `fit_v1` (`.worktrees/krill-fit`, `constraint-fit.md`): tests whether choosing between a right answer and a real but
  wrong one teaches the prompt's rule. 77 exercises on 40 prompts. This targets the repeated rule-breaking above.

## What this means for the plan

1. **Don't repeat `pick_v1` with 3 candidates.** Aim for 8 or more, and check first that one generation can produce 8
   distinct candidates at the coverage above.
2. **Give the check step real negatives.** About 840 off-sheet answers seen once should be truly wrong. `pick_v1` had 67
   examples with one.
3. **Expect choosing to raise acceptance and game points first.** A perfect chooser adds 11 points of Deep Cut+@1 on unseen
   lists; the best signal found 2 of them. Moving the headline metric needs wider coverage or more knowledge.
4. **Consider running `fit_v1`.** It is built and aimed at the main error type.

## Literature the notes miss

Read as abstracts only, except where noted; the arXiv pages for the first were rate-limited here.

| Paper | Finding | Bearing |
|---|---|---|
| [Knowing Is Not Choosing](https://arxiv.org/abs/2609.33142) (Sep 2026) | Producing a right answer, ranking it and choosing it are separate abilities. Asking the model "is this true?" ranked a question's candidates better than likelihood (AUROC +0.08 to +0.12 in Gemma, Qwen3 and Llama), most where a common answer dominates | The closest match to our problem. **Untested here:** P(True) as a label source for candidates. Needs a GPU run |
| [SELF-[IN]CORRECT](https://arxiv.org/abs/2404.04298) (2024) | Models aren't reliably better at choosing among their own answers than at answering | Matches `pick_v1` |
| [Sample Frequencies Are Not Probabilities](https://arxiv.org/abs/2612.13423) (Dec 2026) | For set-valued outputs, frequency is overconfident, and the best cutoff was below one half in 192 of 246 cases | Supports a low cutoff such as 4 of 16 |
| [Reaching Beyond the Mode](https://arxiv.org/abs/2603.24844) (Mar 2026) | RL trains several candidate answers with confidences in one pass; better coverage and calibration than single-answer training | The one-generation version of our design. RL is still gated in `GOAL.md` |
| [Learning to Reason Across Parallel Samples](https://arxiv.org/abs/2506.09014) (2025, web summary) | A small model trained to read 5 samples and answer beat majority vote by 5-6 points on math | Choosing can be learned, but with a separate model, which `GOAL.md` bars |
| [Overwhelmed by Choice](https://arxiv.org/abs/2609.32809) (Sep 2026) | Accuracy drops as candidates increase, and early candidates are hard to overturn | A cost of longer lists; shuffle candidate order in training |

None of these rewards rare answers, so they inform the acceptance half only.

## Reproduce

Needs the pool from the Mac (`data/sft/pools/`, gitignored). Runs in seconds on CPU.

```bash
export PYTHONPATH=.
P=data/sft/pools/rft_clean657_it100_train657.jsonl; T=data/sft/rft_clean657/train.jsonl
python scripts/choice_signals.py $P --name NAME [--trained-on $T --subset unseen] [--min-sheet 1]
python scripts/choice_followup.py --name NAME --pool $P --trained-on $T --draws DRAWS.jsonl ...
```

Runs: `choice_signals_train657`, `choice_signals_trained`, `choice_signals_unseen`, `choice_signals_unseen_allsheets`,
`choice_followup`. Rules were set on dev-train; dev was used only to score the fixed rules on `pick_v1`'s saved lists. Val,
test and December were not used.
