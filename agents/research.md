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

## Methods from the literature · 2026-12-18

Web research on Dec 17-18 for methods that raised accuracy on tasks shaped like Krillion: list questions about
real entities, factual precision, and rare but correct answers. Nobody has published results on Krillion itself;
the public bots prompt an LLM at play time and report no scores
([krillion-game.md](krillion-game.md#other-tools-and-datasets)). Every gain below comes from another task, so treat
each as a hypothesis until it moves dev metrics here. Results already in this repo are noted where they bear on a
method.

### Stop invention

| Evidence | Experiment for Krillion | Limitation |
| --- | --- | --- |
| [Tian et al.](https://arxiv.org/abs/2311.08401) (ICLR 2024) ran DPO on the model's own samples ranked by factuality, with one variant using the model's own confidence instead of retrieval. It beat standard RLHF on factual accuracy and added to factuality-focused decoding. | DPO on V pairs only (own valid ≻ own invented), with no rarity or gem pairs. Validity is the target; Deep Cut+@1 just has to hold. | Untested in isolation here. `dpo_valid_gem_v1` had only 145 V pairs among 1,309, and its R pairs pushed toward "stranger" (validity −29.8, [ideas/dpo-valid-gem.md](ideas/dpo-valid-gem.md)). A V-only run needs an early stop on validity. |
| [Dhuliawala et al.](https://arxiv.org/abs/2309.11495) (ACL Findings 2024): Chain-of-Verification drafts answers, asks check questions, answers them independently, then revises. Tested on Wikidata list questions close to Krillion prompts. A secondary summary says precision more than doubled; check the paper's tables. | A trained `<think>` that names a candidate, checks it ("is this a real X?") and switches if unsure. Fold into [plans/reasoning-traces.md](plans/reasoning-traces.md), and keep traces whose check replaced an invented answer. | Must fit 20 s per prompt. Checking itself is closed-book, so it can't catch what the model wrongly believes. |
| [Gekhman et al.](https://arxiv.org/abs/2405.05904) found hallucination rises linearly as unknown facts get learned. [KnownPatch](https://arxiv.org/html/2511.02626v1) mixes known facts in late in training and reduces it; [Kaplan, Gekhman et al.](https://arxiv.org/html/2604.15574) treat it as forgetting. | Any data the model didn't generate itself (sheet answers, Wikipedia additions, frontier answers) gets mixed with its own verified answers, especially late in training. | Consistent with every result here: RFT on own answers is the only method that raised Deep Cut+@1 without invention. |

### Pull away from common answers

| Evidence | Experiment for Krillion | Limitation |
| --- | --- | --- |
| [Min-p sampling](https://arxiv.org/abs/2407.01082) (ICLR 2025) truncates relative to the top token's probability, so high temperature stays coherent. Gains in quality and diversity at high temperature; human raters preferred it. | Eval-only sweep on `rft_clean657`: temperature × min-p on dev first answers. The deployment decoding settings are ours to choose. | `dev_control.py` has `--temp` but no min-p flag yet. A sweep tunes on dev, so confirm the pick on val before promotion. |
| [Verbalized Sampling](https://arxiv.org/abs/2510.01171) (ICML 2026): asking for K answers with probabilities undoes mode collapse, 1.6-2.1x more diverse in creative writing at no loss of accuracy. | Widen the RFT sample pool on train prompts by asking the model for 5 rare answers with probabilities, then filter by sheet as usual. Pairs with next-steps candidate 2 (rarity-weighted expert iteration). | Prompting only, so not allowed at inference. Its value here is more distinct valid Deep Cuts per prompt. |
| [Artificial Hivemind](https://arxiv.org/abs/2510.22954) and [NoveltyBench](https://arxiv.org/abs/2504.05228): instruction-tuned models converge on the same answers, within and across models, and larger models in a family are often less diverse. | Explains why untouched models' first answers are mostly common. Measure distinct valid answers per prompt alongside Deep Cut+@1. | Diagnosis only. |
| [DARLING](https://arxiv.org/abs/2509.02534), [Pass@k training](https://arxiv.org/abs/2508.10751) and [SetPO](https://arxiv.org/html/2602.01062) reward semantic diversity across the sampled group inside GRPO. Better quality and novelty than quality-only RL, and less mode collapse. [Yu](https://arxiv.org/abs/2511.16231) argues pass@k gives a vanishing training signal and is better as a measure. | If RL restarts, add a group diversity term to the first-answer reward. It addresses the GRPO v1 collapse to one common guess ([plans/rl.md](plans/rl.md)). | RL is still gated in `GOAL.md`. Only useful once the model samples valid Deep Cuts often. |

### Add knowledge

| Evidence | Experiment for Krillion | Limitation |
| --- | --- | --- |
| [Kandpal et al.](https://arxiv.org/abs/2211.08411): accuracy tracks how often an entity appears in pretraining data; the long tail needs far more scale or retrieval. | Sets expectations: a 7B won't reliably know gems. Matches the frontier ceiling (5 of 84 dev gems from memory). | |
| [Yue et al.](https://arxiv.org/abs/2504.13837): RL raised pass@1 but narrowed coverage, while distillation from a stronger teacher added abilities. | Frontier distillation at training time is now allowed (`GOAL.md`, Dec 18). Keep only teacher answers that match train sheets, and prefer ones the student gives non-trivial probability. Mix them with the student's own valid answers, per Gekhman above. | Teacher answers the student doesn't know are unknown facts, the `sft_high` risk. Audit invention on every run. |
| [EntiGraph](https://arxiv.org/abs/2409.07431) (ICLR 2025) expands a small corpus into a large synthetic corpus about how its entities relate. Accuracy rose log-linearly with synthetic tokens; plain paraphrasing plateaued. | The only published route found that adds knowledge without the model inventing. A frontier teacher could write the corpus from our Wikipedia lists (`configs/wiki_lists.json`). | Hundreds of millions of tokens for their gains. A multi-day job on this machine. |
| [Li et al.](https://arxiv.org/abs/2210.15097), contrastive decoding: favor what a big model knows and a small one doesn't. A follow-up found it slightly hurts factual recall. | Skip. | Needs two models at inference, which `GOAL.md` forbids anyway. |

### Gem taste

[Creative Preference Optimization](https://arxiv.org/html/2505.14442v2) trained for novelty and surprise and beat SFT
and DPO; [CreativityNeuro](https://arxiv.org/pdf/2607.01433) edits weights for originality, close to
[plans/steering-vector.md](plans/steering-vector.md). Neither tests a "satisfying obscure fact". Preference pressure
toward novelty is what made `dpo_valid_gem_v1` invent, so don't try these before validity holds.

### Order to try

1. Min-p and temperature sweep on the control. Eval only, under an hour of GPU.
2. Frontier distillation filtered by train sheets and mixed with own answers, now that `GOAL.md` allows it.
3. Verification inside `<think>`, as part of the reasoning-traces plan.
4. Verbalized Sampling to widen RFT pools for rarity-weighted expert iteration.
5. A small V-only factuality DPO with an early stop on validity.
6. Later: group-diversity RL once RL is allowed; EntiGraph-style continued pretraining.
