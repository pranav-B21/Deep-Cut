# Goal-conditioned exploration of Wikipedia titles

Hypothesis before running the model on Dec 13 — Qwen2.5-7B-Instruct-4bit can
use its current evidence and a requested outcome (valid, Deep Cut+, gem) to
choose the next title search. Targeting Deep Cut+ should increase Deep Cut+
hits versus a fixed search with the same answer prompt. Track first-answer
validity, points and gems for every goal. Compare identical seeds on dev only
with paired 95% prompt bootstrap intervals. Use no adapter, no training, no
answer feedback. Run a four-prompt smoke test before the 84-prompt evaluation.
Allow several minutes for the public list cache and local inference.
