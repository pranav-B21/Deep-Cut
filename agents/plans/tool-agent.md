# Tool and retrieval agent (Wikipedia)

A model that searches a local Wikipedia tool during play, checks candidates, then answers. Out of scope under
`GOAL.md`, which allows nothing but the model at inference. `GOAL.md` does allow `WikiToolBox` at training time
to build or filter training data. This doc replaces phases 2-5 of `RL_PLAN_Optimized.md` and step 5 of
`RL_PLAN.md`, both deleted on Dec 13 (originals: `git show c3c9092:agents/RL_PLAN_Optimized.md`).

## Plan (`RL_PLAN_Optimized.md`, Dec 4, Cursor)

The premise: Krillion tiers are editorial, and the 100-point gem is a designated, satisfying obscure find. A
designated gem should be learnable if the problem is split into retrieval of real long-tail candidates plus
ranking for editorial taste. `GOAL.md` later adopted the editorial-tiers correction. Examples from the train and
val sheets:

| Prompt | Gem (100) | Too Clever (15) on the same sheet |
|---|---|---|
| Holiday in Oct-Dec | Night of the Radishes | |
| Music release format | Bone music | |
| Branded fast-food menu item | Hula Burger | |
| Piece of armor | Codpiece | Gambeson, Sabaton |
| Simpsons character | Gabbo | Troy McClure |
| Animal native to South America | Olinguito | |
| Substance the human body produces | Lubricin | |

The scoring sources were [krillion.games](https://krillion.games/krillion-scoring),
[DailyPlay](https://dailyplay.org/krillion/scoring/), [KrillionTools](https://krilliontools.com/tiers) and the
[krillion.game guide](https://krillion.game/guide). Entry 013 later found these are tribute sites for krillion.io,
so their rules are second-hand. The plan's training target was Qwen3-4B or Qwen3-8B, which support thinking and
tool calls natively.

Multi-turn format (tool responses are masked out of the loss):

```text
<think>Oct-Dec holiday. Avoid Christmas, Halloween, Diwali. Too Clever traps: Boxing Day, Kwanzaa.</think>
<tool_call>{"name": "wiki_list", "arguments": {"title": "List of observances set by the Gregorian calendar", "sort_by": "obscure"}}</tool_call>
<tool_response>...</tool_response>
<think>Night of the Radishes, Dec 23, Oaxaca. Real and memorable. Check familiarity.</think>
<tool_call>{"name": "check_familiarity", "arguments": {"candidates": ["Night of the Radishes", "Krampusnacht", "Tió de Nadal"]}}</tool_call>
<tool_response>...</tool_response>
<answer>
- Night of the Radishes
- Tió de Nadal
</answer>
```

Tools, offline and cached:
- `wiki_search(query, k)`: search titles and lead text, with pageview and sitelink buckets as rarity metadata.
- `wiki_list(title, sort_by="obscure")`: items from a `List of ...` or `Category:` page, sorted toward the
  low-pageview tail.
- `wiki_read(title)`: lead and key facts, to check the prompt's constraints.
- `check_familiarity(candidates)`: `wordfreq` Zipf score, pageviews and sitelinks, to filter out Plankton and
  spot Too Clever traps.
- Optional `wikidata_query` for structured constraints.

| Phase | Deliverable | Gate (val, 61 prompts) |
|---|---|---|
| 2 | Tool environment plus a ceiling test with a strong model and base Qwen3-4B/8B, before any training | Strong agent reaches 70% valid, 50% Deep Cut+, some Krillion hits |
| 3 | Cold-start trajectory SFT: rejection-sampled multi-turn trajectories on train prompts that land a Deep Cut or gem, plus "hindsight" trajectories that find the gem's page without naming it first; tool output masked from the loss | Beats the prompted 7B (game pts above 32.2, valid above 65%, Deep Cut+ above 35%) with low invention |
| 4 | Multi-turn Dr. GRPO with uniqueness weighting and observation masking | Better first-guess Deep Cut+, list max and Krillion hits than phase 3 |
| 5 | Editorial gem reranker: pairwise model on train sheets (Krillion over Deep Cut over Too Clever) using lead text, pageviews and Zipf | Higher gem Recall@1 and Recall@5 on val |

Harness options considered:

| Harness | Use |
|---|---|
| Prime Intellect [`verifiers`](https://pypi.org/project/verifiers/) with [`renderers`](https://www.primeintellect.ai/blog/renderers) | Recommended: one environment for eval, teacher rollouts and RL (with Tinker, SkyRL-Agent or prime-rl) |
| [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [VerlTool](https://arxiv.org/html/2509.01055) | Multi-turn search RL on 1-4 cloud GPUs |
| [OpenPipe ART](https://github.com/openpipe/art/) | Local tools on the Mac, training on a remote GPU |
| Local MLX trainer (`scripts/grpo_train.py`) | Free local runs for single-turn and short multi-turn LoRA |

## Experiments

### 1. Tools and environment (Dec 4, Cursor, entry 006)

Built `krillion/tools.py` (`WikiToolBox`, SQLite cache, Wikipedia API, `wordfreq`), `krillion/agent_env.py`
(`KrillionToolEnv`, multi-turn tool parsing, tracks misses that tools did and didn't support) and
`scripts/eval_agent.py`. Smoke check: Coruro (85), Olinguito (100) and Night of the Radishes (100) all fall in the
500-4,000 monthly pageview range, while Latin genus names (under 300 views, Zipf 0) miss common-name sheets.

### 2. Agent evals on 16 val prompts (Dec 4, Cursor, entries 008-010)

| Run | Model | Tool calls per episode | List max | Deep Cut+ | First valid | Unsupported inventions per episode |
|---|---|---|---|---|---|---|
| `q7b_wiki_agent_val16` | 7B + `q7b4_rft_list_it100` | 0 | 0 | | | |
| `q7b_wiki_agent_val16_v2` | 7B + `q7b4_rft_list_it100` | 1.13 | 39.7 [21.6, 59.1] | 31.3% (5/16) | 37.5% | 1.56 |
| `agent_q7b4_base_val16` | 7B base | 3.38 | 3.8 [0, 11.3] | 0% | 6.3% | 0.06 |

- v1 ran no tools: Qwen often left `</tool_call>` unclosed, so calls were never parsed (fixed in entry 009).
- The base 7B explored and verified real entities and almost never invented, but hit the 4-turn limit on 10 of 16
  prompts and left with no guesses.
- Fixes after these runs (entry 010): automatic title resolution in `wiki_list` (9 of 16 calls had guessed
  nonexistent list titles), stripping stray `</think>` text, and a final answer-only turn at the turn limit.
  Nothing was re-run after these fixes.

## What we learned

- With tools, the base 7B nearly stopped inventing (0.06 unsupported guesses per episode), but the harness ran out
  of turns before it answered. The tuned 7B used tools rarely and still invented.
- 16 prompts are too few to judge the ceiling. The phase 2 gate was never measured.

## Not run

- The phase 2 ceiling test with the fixes in place, trajectory SFT, multi-turn RL and the gem reranker. All are
  out of scope while `GOAL.md` forbids tools at inference.
- Still allowed under `GOAL.md`: using `WikiToolBox` at training time, for example to keep real answers that small
  sheets miss when building RFT or preference data.

## Training-only experiment, Dec 13

[prepare_wiki.py](../../scripts/prepare_wiki.py) uses the list retrieval part of
the agent offline. [The hand-written map](../../configs/wiki_lists.json)
assigns 80 public lists to 218 of the 657 training prompts by topic. The
tool resolves approximate page titles and takes the first API page of
links (up to 500 per list). Page links can include incidental mentions.
A normalized exact match on the prompt's editorial sheet establishes
eligibility. An unmatched title is ignored. The model sees only the usual
gem prompt and one canonical answer. No article text, tools, or traces
enter training or gameplay.

On the 218 mapped prompts, the saved 7B samples contained 217 Deep Cuts
and 17 gems. Wikipedia links matched 3,103 Deep Cuts and 81 gems, of which
3,022 and 77 respectively were absent from those samples. The two sources
have very different candidate budgets. These figures measure training
coverage only. They do not estimate a model's accuracy.

To reproduce from the project root with the virtual environment active,
use fresh output paths. Add `--fetch` on an empty cache to request public
lists. In the isolated worktree add
`--source ../../data/sft/q7b4_rft_obscure/train.jsonl` to both commands.

```bash
python -m scripts.prepare_wiki --limit 4 --output data/sft/wiki_check4
python -m scripts.prepare_wiki --output data/sft/wiki_check
```

The output contains two MLX datasets, `control/` and `augmented/`, a
`summary.json` and a separate `evidence.jsonl` recording each candidate's
origin, selection and holdout status. Keep the cache and exports local.
Both datasets reserve the same 10% of eligible model-sampled prompts for
loss monitoring. The separate dev, val and test partitions remain untouched.
The augmented set adds at most two new answers per prompt, prioritizing
gems, then less repeated answers and uncommon word frequencies. A title
can contribute to several prompts.

| Local export | Training rows | Prompts | Deep Cuts | Gems |
|---|---:|---:|---:|---:|
| wiki_v4/control | 561 | 282 | 527 | 34 |
| wiki_v4/augmented | 879 | 365 | 772 | 107 |

104 of the 318 added pairs come from the sovereign-states list. Track
geography separately when interpreting effects. Once the larger-model
feasibility decision in GOAL.md allows tuning, compare the same base,
seed, update count and decoding on dev with both datasets. A third
control with the same number and tiers of extra answers sampled directly
from the same training sheets would isolate the value of Wikipedia filtering.

## Goal-conditioned exploration, Dec 13

[Full experiment and limitations](../ideas/wiki-goals.md) · [Model results](../../results/wiki_goals_q7b_dev84.summary.json)

Tested a frozen base 7B on all 84 dev prompts, varying the goal and letting
it choose the frequency band for a second Wikipedia title draw. This was
a separate research run. The standalone model and its training data did
not change. For the Deep Cut goal, adaptive search returned a qualifying
title on 38 prompts versus 29 with fixed search. The first-answer hit
counts were 10 adaptive, 12 fixed and 3 direct. There was no clear
advantage over fixed search and no gem hits. The current bottleneck for
Deep Cuts is selecting a correct candidate, while gem coverage is sparse
even before selection.
