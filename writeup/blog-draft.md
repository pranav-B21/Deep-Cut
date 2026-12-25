# Can a small model find the one answer nobody else gives?

*Draft, Dec 14, 2026. Notes in [brackets] are things to check or fill in before publishing.*

[Before publishing: read the dataset's DATA-NOTICE.md at github.com/Microhx/krillion-answers. This draft quotes
answers and statistics derived from it.]

Krillion is a daily word game. You get a prompt like "Name a pasta dish" or "Name someone with over 10 million
Instagram followers," and 25 seconds to answer. Any accepted answer scores, but rarer answers score more.

| Tier | Points |
|---|---|
| Plankton | 10 |
| Too Clever | 15 |
| Schooler | 30 |
| Rare | 60 |
| Deep Cut | 85 |
| One in a Krillion | 100 |

Each prompt has one or two "One in a Krillion" answers, the gem, out of thousands of
accepted ones. I wanted to know whether a language model small enough to run on my laptop could learn to name the
gem on its first try.

It can't yet. Across every run, my models named the gem 2 times in 65,399 guesses.

## The setup

A community dataset has the full answer sheets for 993 daily prompts from July 16 to November 30, 2026. That's 2.75 million
answers, each with its tier. I split it by date. Training used July through October, and the November prompts were
held out for evaluation. Any held-out prompt whose sheet overlapped heavily with a training sheet was dropped.

Everything ran on one Apple M4 Pro with 48 GB of memory, using MLX and LoRA adapters. The models were Qwen2.5-1.5B,
Qwen2.5-7B (4-bit), and later Qwen3-14B and Qwen3-30B-A3B for comparison.

Most of the experiments were run by coding agents (Cursor, Codex and Claude Code) working from a shared logbook,
with me setting the goal and the rules. That part of the story is its own post.

## Part 1: rare answers that are real

### The baseline knows a lot and plays it safe

Asked plainly, the 7B gives a valid answer 72% of the time. But 61% of those valid answers are Plankton, the most
common tier, and on a typical prompt three quarters of its valid answers are the same one answer.

Asking it to "name an answer few people would think of" works, sort of. Points per valid answer go from 22 to 49.
Validity falls from 72% to 33%, and the model starts making things up ("Vallbudhinyans") or drifting into Chinese
mid-answer.

That trade between rarity and validity runs through the whole project.

### Fine-tuning on the answer sheets teaches the model to invent

The obvious move is to fine-tune on rare answers. I trained the 1.5B on Deep Cut and gem answers copied from the
training sheets. Its valid answers got much rarer (69 points each instead of 24). Its validity fell from 51% to 13%.
In a hand audit of its misses, about 61% of all its guesses were invented, against about 11% for the base model.

The model learned what rare answers look like, not which ones are real. Gekhman et al. (2024) found that fine-tuning a
model on facts it doesn't already know makes it hallucinate more.

I repeated this in December on the 7B to see whether a model that knows more would hold up better. It did, a little.
Validity fell from 61% to 15% instead of 45% to 8.5%. Size didn't prevent the collapse.
[Fill in the invention audit for the 7B once it's labeled.]

### Fine-tuning on the model's own answers works

The fix was a small change to the data. Instead of copying answers from the sheet, I sampled 32 to 64 answers per
training prompt from the model itself, kept only the ones that were on the sheet, and fine-tuned on those. This is
rejection-sampling fine-tuning. The model only ever learns to say things it already knows, and it learns to say the
rarer ones.

On the 1.5B, validity went up instead of down (57.5% on the test prompts). On the 7B, trained to write a short list
with its best answer first, it became the best model in the project on the
validation prompts.

| 7B, held-out val prompts | Untouched | After rejection-sampling fine-tune |
|---|---|---|
| Valid first answer | 37% | 50% |
| Deep Cut or better | 5.7% | 9.2% |
| Game points (first valid answer of 5) | 33.1 | 44.8 |
| Prompts with no valid answer in 16 tries | 13 of 61 | 2 of 61 |

It also stopped wrapping answers in sentences and almost stopped drifting into Chinese. Its Deep Cut rate was
highest on people and brands, though each category had only a handful of prompts. It answers in about one second.

[This model's numbers are on the validation prompts. Run it once on the locked test prompts (allowed after Dec 19)
and report that number here.]

### Reinforcement learning amplified the wrong thing

Next I tried GRPO. It samples a group of answers, scores each against the sheet, and pushes the model toward the
above-average ones.

The first run collapsed. On the test prompts, 2,047 of 2,048 completions contained exactly one guess, usually the
safest possible one (Kim Kardashian, Christmas, shovel). An audit found six causes, among them how the advantages
were normalized, a length bias, a reward where one safe guess beat five risky ones, and training sheets so small
that real rare answers were scored as wrong.

The fixed version (Dr. GRPO, a convex reward and a warm start that already wrote lists) didn't collapse. It raised
the best answer in each list to the level of the 7B. But the first answer got worse (game points 36.2 to 31.1),
because the lists filled up with invalid guesses. RL optimized exactly what I rewarded, and I was rewarding the list,
not the first answer.

### Two detours

I had an agent build a Wikipedia tool that let the model search and check candidates before answering. With the fine-tuned 7B it
found a Deep Cut on 31% of a small validation set, but about 1.5 of its answers per game were invalid ones its
searches never found. The untouched 7B used the tools carefully and almost never invented, then ran out of turns on 10 of 16 prompts.

I also had an agent build a player that remembered past days' answer sheets. On the prompts I used to design it, it beat the
model by 13 to 17 points. On the test prompts the gain was 3.0 points, with a confidence interval from -2.8 to 8.9.
I had tuned it to the prompts I was looking at.

I dropped both, because I wanted the skill in the model's weights, not in scaffolding around it.

## The turning point: what a gem actually is

By December, 2 gems in 65,399 guesses was the whole record, across every model and every run.

Then I looked at how the game picks its gems. As far as I can tell from the game's rules, the gem isn't simply the rarest
answer. It's an editor's pick of a satisfying, often funny find. Gems in the data include a chicken-poop skincare
brand, Prancercise and *Til Death Do Us Blart*. [Confirm how tiers and gems are assigned from the official site.
The source so far is second-hand, and an earlier version of this project assumed tiers came from player counts.
What we know and where it comes from: agents/krillion-game.md.]

That matters in two ways. Rarity alone won't find the gem, so training toward "more obscure" is aiming at the wrong
target. And for points, the gem barely matters. A Deep Cut pays 85 and the gem 100, so hitting the gem 2% of the
time adds about 0.3 points per prompt. Moving 10% of answers from Schooler to Deep Cut adds 5.5.

The public answer sheets also stopped on December 1. The game's editorial gems are a fixed set of about 1,150, and
the November test prompts are the only held-out ones.

## Part 2: chasing the gem anyway

### Measuring it properly

Gems are so rare that hit counts can't tell two models apart. So I added a continuous measure. For each prompt I
score the gem and up to 512 other accepted answers by how likely the model is to write each one, and report where
the gem ranks. 50% is chance.

This step also caught a mistake. The best model had been trained on 36 of the 84 prompts I was now using for
day-to-day evaluation. Its 23 gem hits on those prompts all came from one of them, a prompt asking for a word that
starts with "boo." The untouched 7B produced that gem 9% of the time, and after training on that very prompt the
fine-tuned model produced it 72% of the time. Fine-tuning can push a gem the model already knows to the top. On
prompts it had never seen, it produced none.

### Do bigger models know the gems?

My working assumption was that fine-tuning mostly reorders what a model already knows. So before spending weeks
on training, I checked whether larger models know the gems at all. Same prompt, same settings, 84 prompts, 32
samples each:

| Untouched model | Valid first answer | Deep Cut or better | Prompts with the gem in any sample | Median gem rank |
|---|---|---|---|---|
| Qwen2.5-7B | 41% | 6.1% | 1 of 84 | 35th percentile |
| Qwen3-14B | 48% | 7.1% | 0 of 84 | 33rd percentile |
| Qwen3-30B-A3B | 42% | 3.2% | 1 of 84 | 26th percentile |

All three rank the gem somewhat above chance, and none of them produces it. The bar I set beforehand (the gem
appearing on at least 5% of prompts, or in the top 10 on 15%) wasn't close.

One more result fits the pattern. Preference tuning the 30B on gem-over-Deep-Cut pairs moved its gem ranking a lot
(median from the 26th to the 14th percentile). Its validity fell from 42% to 16%. Every method that pushed toward
answers the model didn't already produce cost validity. That happened with the obscure prompt, with fine-tuning on
sheet answers and with preference pairs.

## What I learned

- Train on what the model already says. Fine-tuning on the model's own valid answers was the one change that
  improved both rarity and validity. Fine-tuning on answers it didn't know taught it to invent.
- RL amplifies what it can sample. If the model never produces the gem, there's nothing for RL to reinforce. It
  will optimize whatever you actually reward, which for me was the list, not the first answer.
- Check what your evaluation prompts have seen. My best gem result was one memorized prompt.
- A small model's limit here is knowledge. Up to 30B parameters, untouched models don't know the gems
  any better than the 7B does.

## What's next

[Pick the ending once the test number is in. Options:]

- Run the best model once on the locked test prompts and report that as the headline number.
- Play the daily game against the model for two weeks, both of us submitting blind first answers. The game scores
  answers live, which makes it the only remaining source of real tiers. Expect the comparison to come down to Deep
  Cut rate. At its current rate, the model would find about 0.1 gems in that time.
- The ideas not yet tried are a short reasoning step before answering (brainstorm real candidates, then pick one)
  and a steering vector toward gem-like answers. Both still depend on the model knowing the gem in the first place.

[Optional appendix: compute and time per experiment, and the agent workflow.]
