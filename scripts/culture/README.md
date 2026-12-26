Scripts for [culture-specialists](../../agents/ideas/culture-specialists.md). Run from the repo root with `PYTHONPATH=.`.

- `city_tiers.py`: tier and player share by country for city prompts (needs `geonamescache`).
- `brand_origin.py`: origin of a sample of player answers on six brand prompts, hand labels inside.
- `persona.py OUT dev|train CONDITIONS`: persona lists from a llama.cpp server on port 8099. `score.py FILE BASE` scores them.
- `culture_open.py`: the same, split by whether the prompt has a natural Indian answer.
- `build_pilot.py`, `train_pilot.py DATA OUT STEPS`, `sample_pilot.py OUT NAME N`: the 1.5B pilot (server on port 8098).

Models came from Docker Hub (`ai/qwen2.5`, tags `7B-Q4_K_M` and `1.5B-F16`), which cloud sessions can reach.
