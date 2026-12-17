# Training a model that submits the gem first

**Recommendation · 2026-12-12** — First measure whether the model ever
generates the gem. If it does, test whether training on its own strongest
answers moves the gem to first place. If it rarely does, compare the
knowledge of available base models before spending more on reward training.

## Where the evidence starts

The [training audit](logbook.md) found 36 of the 84 current dev prompts
in the historical adapter's training file. Keep that adapter for the M0
baseline. For recipe selection, start from the untouched base and the 339
filtered training examples. Of those, 32 have a normalized exact gem match
in first position. This counts supervision, not generalization. Repeating
those examples increases their weight without adding independent prompts.

## What transfers from games

| Evidence | Experiment for Krillion | Limitation |
| --- | --- | --- |
| The [OpenEnv Wordle tutorial](https://github.com/openenv/OpenEnv/blob/main/docs/source/tutorials/wordle-grpo.md) reports 0/30 wins for Qwen3-1.7B, 10/30 after supervised training and 20/30 after adding GRPO. | Check first-answer formatting and validity after supervised warmup. Defer GRPO until training gem recall meets the [10% prerequisite](../GOAL.md). | The 30 words came from the same 156-word pool used for training. The authors report a single run per stage and later changed penalties and turn limits. Wordle also supplies feedback between guesses. |
| [Anthony, Tian and Barber](https://arxiv.org/abs/1705.08439) alternated tree search and imitation in Hex. Their expert iteration method outperformed REINFORCE in their experiments. | Sample multiple candidates on training prompts, keep verified high-tier answers, train the next adapter to produce them directly, then repeat only if dev improves. | Hex has executable rules. Krillion sheets miss real answers. An absent answer on a small sheet supplies no negative evidence. |
| [Ruoss et al.](https://arxiv.org/abs/2402.04494) supervised transformers with Stockfish evaluations and demonstrated strong chess play without explicit search at deployment. | Compare a single-answer target against list training on the same retained examples. Keep the input, base, optimizer budget and evaluation settings fixed. | Chess provides legal moves and billions of annotations. Krillion requires open-ended generation from sparse editorial labels. Restrict scoring and selection to training. |

Two language-model studies inform the comparison. [Gekhman et al.](https://arxiv.org/abs/2405.05904)
observed greater hallucination as their closed-book QA models learned
unfamiliar facts. Track invention separately when adding gems the model
never sampled. [Rafailov et al.](https://arxiv.org/abs/2305.18290) trained
on preferred and rejected completions with a direct preference objective.
Test same-prompt gem versus Deep Cut pairs where both answers are accepted.
Their evaluations concerned language preferences, so the transfer to
editorial gem prediction is an open question. What is known about how gems are picked is in
[krillion-game.md](krillion-game.md#the-gem-one-in-a-krillion).

## Decide what to keep training

1. **Measure the clean control.** Smoke-test four prompts, then compare
   the untouched model and clean adapter on all 84 dev prompts. Keep
   temperature, seed, prompt format, generation budget and matcher fixed.
   A greedy run measures one answer. Measure recall separately using 32
   independent samples per prompt. Never select the best answer at inference.
2. **Separate generation from selection.** Report gem@1, gem_recall@32
   and gem rank together. If gems appear in samples but seldom come first,
   compare the list control with a single-answer adapter trained on the
   first accepted target of each clean list. If recall is near zero, first
   compare base models within the 20-second limit. A rank gain alone
   cannot establish first-answer success.
3. **Follow the winner.** Estimate paired differences by resampling prompts,
   keeping all samples for a prompt together. Save the exact checkpoint
   and replicate a promising change with a second seed. Revert one change
   at a time to identify its effect. If validity or Deep Cut rate drops,
   or the 40-miss audit shows increased invention, address that regression
   before scaling. After three failed attempts, document the failure and
   change direction.
4. **Promote under the [standing protocol](../GOAL.md).** Retrain the
   selected recipe on all train prompts, then compare on validation. Use
   test only for authorized locked evaluations. Package one local model
   only after checking its first submissions, guardrails and latency.
   Keep research search, answer sheets and reranking out of inference.
