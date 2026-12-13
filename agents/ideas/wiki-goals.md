# Goal-conditioned exploration of Wikipedia titles

Hypothesis before running the model on Dec 13 — Qwen2.5-7B-Instruct-4bit can
use its current evidence and a requested outcome (valid, Deep Cut+, gem) to
choose the next title search. Targeting Deep Cut+ should increase Deep Cut+
hits versus a fixed search with the same answer prompt. Track first-answer
validity, points and gems for every goal. Compare identical seeds on dev only
with paired 95% prompt bootstrap intervals. Use no adapter, no training, no
answer feedback. Run a four-prompt smoke test before the 84-prompt evaluation.
Allow several minutes for the public list cache and local inference.

## Design

This is a two-step search policy using a frozen model. A manually specified topic
map assigns a starting Wikipedia page to each development prompt. The policy
never receives sheet entries, scores, or other prompts' answers. All search
results come from a disk cache of Wikipedia links. Links can include incidental
mentions, and the first API page contains at most 500 links. Pages and fallback
search results can change if the cache is rebuilt.

The model sees the goal and prompt. With search, it sees up to eight randomly
sampled unique titles. After seeing those titles, the adaptive policy picks
which kind of name to explore. The three policies share the same final
instruction and use greedy decoding.

| Policy | Information at answer time | Model calls |
|---|---|---:|
| Direct | Goal and prompt | 1 |
| Fixed | Goal, prompt and a seeded random sample of up to 20 titles | 1 |
| Adaptive | Goal, prompt, the same first eight titles and up to 12 more prioritized by its search action | 2 |

The action selects a band of English word frequencies on the Zipf scale.
Familiar means at least 3.8, uncommon means 2.0 to under 3.8, and obscure means
below 2.0 including missing entries. This proxy measures language frequency.
It cannot determine the editorial tier or verify relevance. Sampling is
without replacement. When a band is short, unused titles fill its remaining
slots in the seeded order. A malformed action falls back to the fixed draw.
The model may answer from memory even if it saw titles. The adaptive policy
gets the same title budget as fixed search and pays for one extra model call.

Use the project environment from this worktree. Omit `--fetch` to stay
offline, or include it to populate a new cache. Use fresh run names.

```bash
python -m scripts.eval_wiki_goals --name goals_check4 --limit 4
python -m scripts.eval_wiki_goals --name goals_dev84
```

Only the first answer is scored with the existing semi-strict matcher.
An unmatched answer earns zero. Bootstrap intervals resample the same
prompts for both policies 5,000 times. Each cell has one greedy answer per
prompt. The four-prompt pilot overlaps the full run and contributes no extra
observations. Comparisons outside the prespecified primary outcome are
exploratory. This study uses no reinforcement learning or weight updates.

## Exploratory diagnostic

After the first 24 prompts showed the same search action for every gem goal,
add a planner-only ablation. Hide the eight initial titles but keep the goal,
question, action choices, model and decoding fixed. Count changed actions on
paired prompts. Record invalid planner outputs separately. No new final
answers are generated. This checks whether the model responds to seeing
titles, without determining whether it reasons well about those titles.

## Results on 84 dev prompts

Runs `wiki_goals_pilot4` and `wiki_goals_q7b_dev84` used commit `46735c6`,
seed 0 and Qwen2.5-7B-Instruct-4bit with no adapter. All 756 final responses
were nonempty. Each goal was tested under all three search policies.

| Goal | Policy | Valid | Deep Cut+ | Mean points |
|---|---|---:|---:|---:|
| Valid | Direct | 53 | 0 | 11.1 |
| Valid | Fixed | 47 | 5 | 17.8 |
| Valid | Adaptive | 49 | 6 | 17.9 |
| Deep Cut+ | Direct | 46 | 3 | 17.6 |
| Deep Cut+ | Fixed | 52 | 12 | 30.1 |
| Deep Cut+ | Adaptive | 49 | 10 | 26.3 |
| Gem | Direct | 35 | 3 | 15.8 |
| Gem | Fixed | 40 | 10 | 24.4 |
| Gem | Adaptive | 38 | 9 | 21.1 |

Each count is out of 84. All nine conditions scored zero gems. Changing
the goal changed the planner action on 79 prompts and the adaptive final
answer on 73. One malformed action under the valid goal fell back to fixed
search. Under the gem goal the model asked for the most obscure band on
81 prompts. The more ambitious goal did not translate into better answers.

### Primary comparison

For the Deep Cut goal, adaptive search gained four hits and lost six
versus fixed search. The paired difference in Deep Cut+ rate was −2.4
percentage points (95% CI −9.5 to +4.8). Mean points changed by −3.8
(−10.0 to +2.6). The evidence does not establish an advantage for
choosing the frequency band. Against direct answering, adaptive search
gained 8.3 percentage points (+1.2 to +16.7) and fixed search gained
10.7 (+2.4 to +19.0). The latter two comparisons are exploratory.

### Where the search helped

With the Deep Cut goal, adaptive search exposed at least one exact
normalized Deep Cut+ title on 38 prompts versus 29 with fixed search.
That is +10.7 points (+1.2 to +20.2). The model submitted such a title
on only 9 and 8 prompts respectively. Picking among retrieved candidates
deserves separate testing. Across the entire page pools 66 prompts had
an exact Deep Cut+ and only four had an exact gem. The union of all three
frequency actions and the initial draw exposed an exact gem on only one
prompt. This limits retrieval, although the model can still answer from
memory.

An exact-match sensitivity check gave 3 direct, 8 fixed and 9 adaptive
Deep Cut+ hits. The official semi-strict rule credited several shortened
answers. For instance, it credited “Risk” as a longer title containing a
number. Under strict matching the adaptive versus fixed difference was
+1.2 percentage points (−4.8 to +7.1). Neither match rule establishes a
winner. Never compare these first-answer rates directly with the older
16-prompt best-of-five validation results.

### Response to initial evidence

The planner-only follow-up hid all eight initial titles. With the goal and
question otherwise fixed, the action differed on 31 of 84 Deep Cut prompts,
3 of 84 gem prompts and 19 of 83 valid prompts where both replies parsed.
Under the gem goal the model always requested the most obscure band with
titles hidden, and did so 81 times with titles visible. This suggests that
the gem instruction often overwhelmed the evidence. The diagnostic only
measures changed actions. It cannot establish that the changes were useful.

To repeat the diagnostic on a fresh full run with its local traces and cache,
use `python -m scripts.wiki_goal_diagnostics --run goals_dev84`. The initial
CPU attempt was stopped for speed when the GPU became available. The GPU
run completed and verified that the cache reproduced all evaluated titles.

[Scores](../../results/wiki_goals_q7b_dev84.summary.json) ·
[Search diagnostics](../../results/wiki_goals_q7b_dev84.diagnostics.json)
