# Culture-specialized models (`culture-specialists`)

**Idea (the human, Dec 25)** Players online say older people and people outside the US score better, which would mean the
game treats US answers as the common ones. Check that. If it holds, test whether a model specialized in one place and
culture (their example: Hindu, Indian, living in Bangalore) scores more.

## Set before running any model (Dec 26)

**Hypotheses**
1. Asking the untouched 7B to answer from an Indian life raises Deep Cut+@1 over the normal list prompt, and an American
   persona doesn't.
2. It costs validity: some answers will be Indian but not fit the prompt, or be real but missing from the sheet.
3. The effect is not special to India. Other non-US places do about as well.
4. A small model trained on the 7B's verified India-persona answers, then asked the normal question, beats the same model
   trained on the same number of verified normal answers.

**Method**
- Persona test: `Qwen2.5-7B-Instruct` Q4_K_M, greedy, list prompt, 84 dev prompts, `semi_strict`, first answer. Conditions: none, India
  (Bangalore, Hindu), US (Ohio, Christian), Nigeria, Japan, a 70-year-old with no place, and "not American". Same sentence
  apart from who the person is. The primary comparison is India minus none on `deepcut+@1`, paired bootstrap.
- Pilot: a small Qwen2.5 on CPU, two LoRA arms that differ only in which verified lists they are trained on.
- Val and test are not used.

**Expected effect** Deep Cut+@1 +3 to +6 points for India, valid@1 down by up to 5. At 84 prompts a difference under about
8 points can't be told from noise.

**Cost** About 30 minutes for the persona test and 2 hours for the pilot, on a 4-core cloud machine. Nothing on the Mac.

**Added after seeing the 84-prompt result, before running the repeat** The 70-year-old persona was the only one whose points per
first answer beat the normal prompt with an interval above 0, out of six tried, so it could be luck. India and the 70-year-old
are repeated on the 253 dev-train prompts from September and October with at least 100 sheet answers. The untouched 7B has never
trained on them. This repeat decides whether either effect is real.

**Repeat result, and one more test set before running it** Neither gain held on the 253 prompts (table below). India lists still
held Deep Cuts the normal list lacked, mostly on prompts with an obvious Indian answer. So one more condition on the same
253 prompts: "give an Indian answer first only if you are certain it fits, otherwise answer normally" (`indiasel`). A second
normal list at temp 0.7 (`none2`) measures how much any second list adds.

## Results (Dec 26)

**Verdict** The game does lean American, but making our current model "Indian" does not score more. Not adopted.

### Is the lean real?

**In the official tiers, yes, clearly.** Deep Cut or better, by city prompt (`scripts/culture/city_tiers.py`; cities matched to GeoNames):

| Prompt's cities | Deep Cut or better |
|---|---|
| US, over 100,000 people | 21% of 348 |
| Canada, over 100,000 | 45% of 76 |
| Europe, over 100,000 | 76% of 764 |
| Asia, over 1 million | 62% of 544 |

On one sheet of cities with 1-10 million people: US 0% of 14, Japan 25% of 12, India 79% of 57, China 100% of 293. India is better known to
the game than China: in the Asia sheet, 37% of Indian cities are Deep Cuts against 79% of Chinese ones.

**Among players, weaker.** In 720 submissions sampled from six December brand prompts, 304 were American, 310 were from elsewhere and 106
couldn't be placed. American answers were uncommon (under 0.5% of submissions) 53% of the time, others 60%, Indian ones 68% (only 31). The
difference between American and other is about 7 points and borderline. Parle-G was among the four most common biscuit answers, so a
famous Indian answer is not rare. One agent made the origin labels from memory.

**Older answers score more, on the one prompt checked.** Of 50 sampled Billboard number ones per tier, songs from before 1980 were 16% of the
three common tiers, 28% of Rare and 56% of Deep Cuts (dated from memory).

**Whether older or non-US players score better is not testable here.** The data has no player age, country or scores. Published
support is opinion: Wikipedia's article reports criticism that the game is American-centric, and so does the Queen's Journal.

### Does a persona help the 7B?

First answer, change from the normal prompt with 95% intervals. The normal prompt scores 16.0 points on dev and 23.3 on the repeat.

| Persona | Points, dev 84 | Points, repeat 253 | Deep Cut+@1, repeat | valid@1, repeat |
|---|---|---|---|---|
| India | +1.7 [-4.2, 7.7] | -4.0 [-8.3, 0.3] | -4.0 [-8.3, 0.4] | -6.7 [-14.2, 0.8] |
| India, only if certain | | -4.3 [-8.7, 0.2] | -3.2 [-7.9, 1.6] | -7.5 [-14.6, -0.4] |
| 70-year-old | +7.7 [2.4, 13.2] | -3.9 [-7.8, 0.0] | -5.1 [-9.5, -1.2] | +2.8 [-4.0, 9.5] |
| US | -0.4 [-5.8, 4.8] | | | |
| Nigeria | -2.1 [-8.0, 4.0] | | | |
| Japan | -0.7 [-7.1, 5.7] | | | |
| Not American | -0.5 [-6.8, 5.9] | | | |

- On dev, India's Deep Cut+@1 was 8.3% against 3.6% (+4.8 [0.0, 10.7]). Only a few of those wins were Indian answers, and the repeat
  went the other way.
- On the 66 repeat prompts with a natural Indian answer (chosen from the wording before looking at their results), India was still no better:
  -7.8 points [-17.5, 1.4].
- As extra candidates, a normal list plus an India list held a Deep Cut on 39.9% of prompts. A normal list plus a second
  normal list held one on 45.1% (-5.1 [-9.9, -0.4]).

### Does training help?

Qwen2.5-1.5B, LoRA, 165 verified lists per arm, 100 steps, dev, temp 0.7, 8 samples. The India arm scored 10.4 points against 15.2 for the matched
normal arm (-4.8 [-8.3, -1.5]) and 1.9% against 5.5% on Deep Cut+@1 (-3.6 [-7.1, -0.4]). The untouched model scored 12.1. Fewer India
examples led with a Deep Cut (53 against 72), which is part of the gap. Both arms overfit, and one small model with one seed is only a pilot.

### Why it fails, and what would work

- **The knowledge exists in patches.** Phone brands (Micromax, Spice, Intex, Lava, Karbonn) all scored 85, and singers and instruments did well.
  Elsewhere the 7B invents Indian-sounding names or forces India where it doesn't belong (Krishna in Super Smash Bros.).
- **Some real Indian answers aren't on the sheets.** The cereal sheet lists finger millet, pearl millet and sorghum but not their Indian names
  (Ragi, Bajra, Jowar), and the strategy board game sheet has no Pachisi. The game's hidden aliases may still accept some of these.
- **Ceiling check.** Claude wrote one Indian answer for each of the 49 dev prompts that allow one, before seeing the sheets: 45% Deep Cut or
  better and 78% accepted. The saved frontier answers with no persona got 39% and 94% on the same prompts. In points that is 56.5 against 64.5
  (-8.0 [-19.0, 2.6]). So even with the knowledge, being Indian everywhere isn't a clear win. The 7B's India persona got 8%.

**Fallbacks** Keep the normal prompt and `rft_dc_first`. For more candidates, sample a second normal list.

**Next, in order**
1. Repeat normal against India on a larger model that knows more (Qwen3-30B-A3B), before any training. Continue only if India adds Deep Cuts beyond a
   second normal list on prompts with a natural Indian answer.
2. If it does, train one general model on verified answers from many cultures, using each only where it was accepted. A single-culture model
   gives up the prompts that have nothing to do with its culture, about three quarters of the repeat set.
3. Real play by people from different places and ages is the only way to test the claim about players.

**Limits** Greedy Q4_K_M in llama.cpp, not the Mac's MLX build, so don't compare levels with older runs. No 40-miss audit was done. `valid@1`
counts real answers missing from the sheet as misses. The persona wording was not tuned. No val or test evaluation was run.
