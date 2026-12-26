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
