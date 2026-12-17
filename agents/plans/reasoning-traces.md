# Reasoning traces (`<think>` before the answer)

Train the model to write a short structured `<think>` block before it answers: list the obvious answers to avoid,
brainstorm real candidates, pick one. Then it writes the pick as its submission. This is `GOAL.md` agenda item 5. The
idea note is [ideas/reasoning.md](../ideas/reasoning.md); this plan fills in its method.

Status, Dec 13: not started. `GOAL.md` holds items 3-6 until the feasibility gate (agenda item 2) has a result.

## Why

Direct generation commits to one answer token by token. The model's samples cover more than its first answer does:
the untouched 7B with the gem prompt put the gem in its 32 samples on 1.2% of dev prompts, but in first place only
0.11% of the time (`q7b_base_gem_dev84`). A trace that lists ten candidates gets some of that sample coverage inside
a single generation. `GOAL.md` allows this: the model may reason in a `<think>` block, as long as the whole answer
takes ≤ 20 s and nothing outside the model picks among candidates.

The hard part is the pick. Brainstorming gets candidates on the page; choosing the gem among them needs the taste
that every method so far has lacked. The plan measures the two steps separately.

## Trace format

Short and fixed, so each part can be scored:

```
<think>
Obvious: Kim Kardashian, Taylor Swift, Beyoncé
Candidates: <8-10 real answers, least common last>
Pick: <one of the candidates>
</think>
<the pick, exactly>
```

`parse_final_list` already strips a `<think>` block, and an unclosed `<think>` strips everything after it, so a trace
that runs out of tokens submits nothing and scores as invalid. Add one test that a `Pick:` line inside the block is
never read as the submission.

## Metrics

The `GOAL.md` metrics on dev (gem@1, gem_recall@32, valid@1, Deep Cut+@1, invented@1 from a 40-miss audit), plus:

| Metric | Definition | Why |
|---|---|---|
| Candidate gem recall | Share of prompts where the gem appears on any `Candidates` line across the 32 samples | Moves before gem@1 does; shows whether the brainstorm reaches the gem |
| Candidate validity | Share of candidates on the sheet, on sheets with ≥ 1,000 answers | Catches traces full of invented names |
| Pick accuracy | Share of traces where the pick is the highest-tier valid candidate in its own list | Measures the choosing step alone |
| Latency and trace length | Max seconds per prompt and tokens in `<think>` | The 20 s limit |

Gem rank is defined with thinking disabled, so it doesn't measure this method. Use candidate gem recall as the
continuous signal instead.

## Hypothesis, expected effect, cost

- **Hypothesis.** A trained brainstorm-then-pick trace raises gem@1 and Deep Cut+@1 over a direct-answer model trained
  on the same final answers, without lowering valid@1.
- **Expected effect.** Candidate gem recall near the base model's gem_recall@32 (1.2% for the 7B); gem@1 above 0.11%
  only if pick accuracy is well above chance. On the 7B, Deep Cut+@1 is the likelier gain, since Deep Cuts are 96.5%
  of accepted answers on held-out sheets ([krillion-game.md](../krillion-game.md#the-dataset-we-use)) and the brainstorm will hit them often. The gem gain depends on the gate's
  base model.
- **Cost.** The Dec 4 RFT sampling produced about 24,000 short answers in 85 minutes on the 7B. Traces are about 10x
  longer, so 657 prompts x 16 traces is roughly 5-6 GPU hours; cut to 8 traces per prompt if the 8-prompt timing
  says so. Training is 1-2 hours, and dev evaluation about 1 hour per checkpoint, because each sample is longer.

## Method

1. **Token budget (4 prompts).** Measure decode speed for the base the gate picks (the 7B if the gate fails, with
   the human's agreement). Cap `<think>` at half of what 20 s allows, so the slowest prompt still fits. The 7B answers
   in about 1 s today with no trace.
2. **Seed traces.** Prompt the base, few-shot with two worked examples written from dev-train prompts (never dev), to
   write the format above on all 657 dev-train prompts, 16 samples at temp 0.8. A larger local model may write them
   instead (`GOAL.md` allows distillation from local open models); Qwen3-30B-A3B-Instruct-2507 is the cached option.
   Qwen3-14B's own thinking mode writes long free-form traces, so prompt it into the short format rather than
   training on its native ones.
3. **Score every trace** against the sheet with `semi_strict`: the final answer's tier, each candidate's validity,
   and whether the gem appears among the candidates.
4. **Filter.** Keep a trace if its final answer is a gem or Deep Cut and the pick is the highest-tier valid candidate
   in its list. On sheets with ≥ 1,000 answers, also drop traces where more than 2 candidates miss the sheet. On
   smaller sheets, a missing candidate is unknown and doesn't count against the trace (`GOAL.md` data rule).
5. **Relabel gems the model brainstormed but didn't pick.** When a trace lists the gem as a candidate and picks
   something else, change the pick and the final answer to the gem. This follows STaR's rationalization step
   ([arXiv 2203.14465](https://arxiv.org/abs/2203.14465)). It trains the choosing step on gems the model itself
   produced, unlike [sft.md](sft.md)'s `sft_high`, which taught gems the model didn't know and made it invent. Count
   these and report them; they're likely few.
6. **Train two adapters** with the same settings as the list RFT (LoRA rank 16, 16 layers, lr 5e-5, save every 25):
   - the trace adapter, on the filtered traces;
   - a direct-answer control on the same final answers with the `<think>` block removed. This is the comparison that
     shows whether the trace itself helps.
7. **Evaluate on dev,** both adapters at temp 0.7 with 32 samples, paired with `--against`. Max tokens must cover the
   trace; check that no sample hits the cap without closing `</think>`.
8. **Second round (expert iteration),** only if round 1 improves dev: sample traces from the trained adapter on
   dev-train, filter the same way, retrain from the base. Stop as soon as a round fails to improve dev.

## Decision rules (set before running)

| Result on dev | Next |
|---|---|
| Trace adapter beats the direct control on gem@1 or Deep Cut+@1 (paired CI excludes 0), guardrails within 2 points, max latency < 20 s | Promotion candidate. Run round 2 |
| Candidate gem recall clearly above the base's gem_recall@32 but pick accuracy near chance | The brainstorm works and the pick doesn't. Train the pick step with DPO ([preference-tuning.md](preference-tuning.md)) on gem-vs-candidate pairs from the model's own traces |
| Candidate gem recall no higher than the base's gem_recall@32 | The trace adds no coverage. Stop; it can't produce gems the model can't sample |
| Valid@1 or invention gets worse | Tighten the candidate filter in step 4 before anything else |

## What to watch

- **Invented candidates.** A trace that lists ten candidates gives ten chances to invent. Step 4's filter only sees
  sheets with ≥ 1,000 answers, and dev-train has just 62 of those. Read invention from the 40-miss audit.
- **Language drift.** The 7B drifted into Chinese in 8.6% of base list completions; longer generations give it more
  room to drift. Count drifted traces.
- **Only the first answer counts.** A trace may make lists better without changing the first answer. Don't report
  list metrics as progress on this goal.
- **The `Obvious` line could teach avoidance of valid answers.** If valid@1 falls, drop that line and retrain.
- **The few-shot examples set the style.** Write them from dev-train prompts with gems the model is likely to know,
  and keep them fixed across runs.
