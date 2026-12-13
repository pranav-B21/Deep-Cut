# Wikipedia as a training source

Hypothesis: Wikipedia list pages contain editorial Deep Cuts or gems that
the saved 7B rejection samples missed. Verify the title against the prompt's
training sheet before using it. A missing match is unknown. Never train on
tool output, explanations, or unverified guesses.

Use only clean training prompts, with a four-prompt smoke run first. Count
new high-tier answers and new prompts covered over the saved 7B samples.
Keep a source record separate from each single-answer chat example.
A positive result supports a later matched fine-tuning comparison on dev.
It does not establish a gameplay improvement.
