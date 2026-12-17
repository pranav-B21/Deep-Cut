# Steering vector toward gems

Add a fixed vector to the model's residual stream at one layer while it generates. The vector is a mean activation
difference between two kinds of answers to the same prompts, for example gems minus same-sheet Deep Cuts. Nothing is
trained by gradient descent. The idea has been on the "Later" list since the Nov 30 plan
([`next_steps.md`](../next_steps.md)) and was never started.

Status, Dec 13: not started. Base model: `Qwen2.5-7B-Instruct-4bit` (28 layers), with the gem prompt. If the
feasibility gate in [bigger-models.md](bigger-models.md) picks a larger base, repeat the sweep on it; layer and
scale choices don't carry over between models.

## Why try it

- Prompting already moves the 7B toward rare answers. The obscure prompt raised points per valid guess from 22 to
  49 on val, but validity fell from 72% to 33% ([base-models.md](base-models.md)). A vector built only from valid
  answers might shift rarity without that cost. This is the hypothesis to test, not a known result.
- The shallow-feature probe (word frequency, length, capitalization, MiniLM embeddings) ranked the gem first for 0 of
  61 val prompts ([evaluation.md](evaluation.md)). That says gem-ness isn't on the surface of the string. It doesn't
  say whether the 7B represents it internally. A linear probe on the 7B's own activations tests that directly, and it
  costs minutes.
- The base 7B already ranks the gem above chance (median percentile 34.6%, `q7b_base_gem_rank84`) but almost never
  generates it. Steering acts on the same log-probabilities that gem rank measures.

## Is a steered model an allowed deliverable?

A constant vector added at layer L is the same as a bias on that layer's output, so it's a weight edit, not a tool or
reranker. But Qwen2.5's MLX layers have no bias at that point, so running it takes a small patch to the loaded
model, not a plain adapter. **Ask the human before treating a steered model as a `GOAL.md` deliverable.** Either way,
step 5 below can turn a working vector into an ordinary LoRA adapter.

## Hypothesis, expected effect, cost

- **Hypothesis.** The 7B's residual stream has a direction that separates gems from same-sheet Deep Cuts. Adding it
  during generation raises the gem's log-probability (better gem rank) without lowering validity.
- **Expected effect.** A probe that ranks gems better than log-probability does on held-out prompts. Then a steered
  model with a lower median gem percentile than the unsteered gem prompt (34.6%), valid@1 within 2 points of its
  41.1%. Gem@1 is unlikely to move measurably from 0.11%; gem rank is the metric that can show an effect.
- **Cost.** Activation extraction is one forward pass per answer. `gem_rank.py` scored about 39 answers per second on
  the 7B (34,188 answers in 877 s), so 17,000 answers take under 10 minutes. The probe is CPU only. The steering sweep
  is about an hour with a reduced candidate cap, and the final dev runs take about 25 minutes per configuration.
  About 3 GPU hours in total, plus a day of code and analysis.

## Data

All from the 657 dev-train prompts (Jul 16-Oct 17), never dev, val or test. They hold 827 gems on 640 prompts.

- **Vector prompts:** the first 557 dev-train prompts by date. Vectors and probes are fit on these.
- **Tuning prompts:** the last 100 dev-train prompts by date, which have the larger sheets. Layer, scale and vector
  choices are made here, so dev stays clean for the final comparison. These are train-split prompts, so no number from
  them is reported as a result.
- **Answer sets per prompt:** every gem, up to 20 Deep Cuts and up to 10 common answers (Plankton, Schooler), sampled
  with a fixed seed. Each is placed in the deployment format (gem system prompt, user prompt, assistant answer).
- **Invented answers** for the validity direction: sample 32 answers from the 7B on the 62 dev-train prompts whose
  sheet has at least 1,000 answers. `GOAL.md` allows treating absence as a negative only on sheets that large.
  Misses there are mostly invented or wrong; hand-check 20 before using them.

## Method

### Stage 0: probe (does the 7B represent gem-ness?)

1. Run each answer through the 7B. Save the residual stream at layers 4, 8, 12, 16, 20 and 24, averaged over the
   answer's tokens. About 17,000 answers x 6 layers x 3,584 values in fp16 is about 730 MB; keep it in `adapters/`
   (gitignored).
2. Fit a logistic regression per layer, gem vs Deep Cut, on the vector prompts.
3. On the tuning prompts, rank each gem among the same up-to-512 sheet answers `gem_rank.py` uses (cap 512, seed 0)
   by probe score. Compare its median gem percentile with log-probability rank on the same candidates, paired by
   prompt. Also try log-probability plus probe score.

The probe is a diagnostic. Using it to pick answers at inference would be a separate reranker, which `GOAL.md`
forbids.

### Stage 1: vectors

From the saved activations, at each layer, with every difference taken within a prompt and then averaged over prompts
so the topic cancels out:

| Vector | Contrast | Purpose |
|---|---|---|
| `v_gem` | gem minus Deep Cut on the same sheet | The editorial "taste" direction |
| `v_rare` | Deep Cut minus common answers on the same sheet | Rarity; serves Deep Cut+, not the gem target |
| `v_real` | the model's own valid answers minus its own invented ones | Validity; added alongside the others, or used to project invention out of them |

Optional control: the gem-prompt activation minus the plain-prompt activation at the last prompt token. If that
vector does as well as `v_gem`, the answer contrasts add nothing beyond the prompt.

### Stage 2: sweep on the tuning prompts

Add `c x v` at every position from the start of the assistant turn, at layer L.

- Grid: L in {8, 12, 16, 20}, c in {1, 2, 4, 8} for `v_gem`, and for `v_gem + v_real`. That's 32 gem-rank runs on 100
  prompts at cap 128, about 4 minutes each on the 7B.
- For the best 4 configurations by median gem percentile, run `dev_control.py` with 8 samples at temp 0.7 on the
  same prompts and drop any that lose more than 2 points of valid@1 or drift into Chinese more than unsteered.

### Stage 3: dev

The best 1-2 configurations on all 84 dev prompts, paired against the unsteered gem prompt:
`gem_rank.py --style gem --against q7b_base_gem_rank84` and
`dev_control.py --style gem --temp 0.7 --samples 32 --against q7b_base_gem_dev84`, then a 40-miss invention audit.
Every run goes in `results/LEDGER.jsonl`.

### Stage 4: on top of the champion

If Stage 3 passes, repeat Stage 3 with the vector applied to the RFT champion. Recompute the vector with the adapter
loaded, since the adapter changes the activations.

### Stage 5: turn the vector into weights

Sample from the steered model on the dev-train prompts, keep answers on the sheet, and train an ordinary LoRA adapter
on them, as in [rejection-sampling.md](rejection-sampling.md). The adapter needs no patch at inference, and filtering
to valid answers removes anything the vector made up.

## Code needed

Kept to what the runs need (`GOAL.md`: no more infrastructure work).

- `scripts/steer_vectors.py`: builds the answer sets, extracts activations, fits the probe, writes vectors to
  `adapters/steer/<name>.npz`.
- `--steer PATH --steer-layer L --steer-scale C` in `gem_rank.py` and `dev_control.py`, plus `--keys FILE` to run on
  the tuning prompts. The hook replaces `model.model.layers[L]` with a wrapper that returns
  `block(x, mask, cache) + c * v`. `Qwen2Model` loops over `self.pipeline_layers`; check that the wrapper is the
  module that actually runs.
- A test that a zero vector leaves gem-rank scores unchanged on 4 prompts.

## Decision rules (set before running)

| Result | Next |
|---|---|
| Probe ranks gems no better than log-probability at any layer (paired CI includes 0) | Drop `v_gem`. `v_rare` doesn't serve the gem target; run it only if the human wants a Deep Cut+ result |
| Probe beats log-probability, but no steering configuration improves gem rank on the tuning prompts | The direction is readable but not usable for steering at this layer and scale. Log it and stop |
| A configuration improves dev gem rank vs the unsteered gem prompt (paired CI excludes 0), valid@1 within 2 points, invention no higher | Promotion candidate under the `GOAL.md` gem-rank rule. Go to Stages 4-5 |
| Gem rank improves but valid@1 or invention gets worse | Add `v_real` or lower c; counts as an attempt |

Three failed configurations in a row on dev end the track (`GOAL.md` operating rule 4).

## What to watch

- Gem rank scores fixed strings, so it can improve while generation breaks. Never read gem rank without the sampled
  valid@1 run beside it.
- 827 gems is a small set for estimating a 3,584-dimensional direction, and many are gems the 7B doesn't know.
  `v_gem` could end up encoding "sounds quirky" rather than "is a real quirky answer", which is the
  [sft.md](sft.md) failure again. The invention audit is the check.
- Early dev-train sheets are partial (median 58 answers in July; tier mix by month in
  [krillion-game.md](../krillion-game.md#the-dataset-we-use)), so a July "Deep Cut" sample is thin. If the probe
  is unstable, refit on September-October prompts only.
- The 7B drifts into Chinese at high temperature (3.6% of completions with the obscure prompt at temp 1.0). Large
  scales may make that worse.

## Background

- Activation addition: steering with the activation difference between a pair of prompts
  ([arXiv 2308.10248](https://arxiv.org/abs/2308.10248)).
- Contrastive activation addition: averaging differences over many contrast pairs and adding the result at every
  position after the prompt ([arXiv 2312.06681](https://arxiv.org/abs/2312.06681)). Stage 1 follows this setup.
- Inference-time intervention: shifting activations along probe-found directions for truthfulness
  ([arXiv 2306.03341](https://arxiv.org/abs/2306.03341)). The closest precedent for `v_real`.
