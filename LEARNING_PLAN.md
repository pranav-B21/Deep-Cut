# Plan: a Krillion player that learns the game day by day

## Context

The project goal changed (see `CLAUDE.md` on branch `goal-learn-game`): instead of one-shotting a
Krillion, build a player that (1) learns how the game works from every revealed day and stores it,
(2) gets better as days accumulate, and (3) scores high on a set of prompts when asked (a daily game is
7 prompts, max 700). Krillion stays the long-term target.

Evidence it can work (Nov 1-30 prompts vs all earlier days): an answer's old tier predicts its new tier
with Spearman 0.38 across any prompt, 0.52 within the same category, 0.66 on a related prompt.
83% of later plankton answers were already seen; 9% of Deep Cut answers were. Memory mostly tells the
player what to avoid and which entities are real; the model still has to find new rare answers.

Decisions from the user:
- **Scoring rule:** the game has a timer and you can keep retrying until it ends, so a prompt scores the
  **first accepted answer** among the attempts made. Model this as K attempts (report K = 1, 3, 5).
  Assumption to confirm later: an accepted answer ends the round (you can't trade up).
- **Lessons are stats only** (templated text from counts), no model-written prose.

New data exists: the community dataset's manifest moved from 142 games (Nov 30) to 146 (Dec 4).
Those Dec days are a clean, never-seen holdout.

Best current model: 7B 4-bit + `adapters/q7b4_rft_list_it100` (val game pts 44.8 vs 36.2 for 1.5B).

## Approach

### 0. Worktree setup
Work in `.claude/worktrees/goal-learn-game`. `data/raw/` and `adapters/` are gitignored, so symlink them
from the main checkout (read-only use). Never overwrite the main `data/raw/krillion-answers.jsonl.gz`:
the other session evaluates against it.

### 1. Data by day — `krillion/data.py` (modify)
- `days(sheets) -> list[str]`, `daily_game(sheets, date) -> list[Sheet]` (sorted by round),
  `sheets_before(sheets, date)`.
- `scripts/update_data.py`: download the latest snapshot to `data/raw/snapshots/<generated_at>.jsonl.gz`
  (reuse the sha256 check in `scripts/download.py`), print new days. `load_sheets(path)` already takes a path.

### 2. Knowledge base — `krillion/knowledge.py` (new)
`KnowledgeBase.build(sheets, as_of=date)` uses only sheets with `date < as_of` (asserted).
- **Answer memory:** normalized answer → appearances `(key, category, tier)`.
- **Prompt index:** past prompts with category and answer set, for retrieval.
- **Category profiles:** sheet-size distribution, tier mix, most common answers, Deep Cut rate by simple
  answer features (word count, wordfreq zipf via `krillion/tools.py:phrase_zipf`, offline).
- **Rules:** tier → points learned from data; matcher facts.
- **Playbook:** templated markdown per category from the stats above (stats only, per user).
- **Retrieval at play time** (the new sheet is unknown): (a) same category + prompt-text similarity
  (TF-IDF), (b) candidate overlap: past sheets that contain many of the model's own candidates.
  Pick between them on val by how well they recover the truly related sheets (answer Jaccard).
- **`predict(prompt, category, candidate) -> (p_valid, value_if_valid, reason)`**: back off from related
  prompt → category → global memory → zipf prior. Rule-based first; a small learned ranker later if needed.
- Save to `data/knowledge/<as_of>/` (gitignored: it contains answers; see DATA-NOTICE).

### 3. Knowledge check — `scripts/kb_check.py` (new, no GPU)
For each day D in a range: build the KB from days < D, predict tiers for D's answers that it has seen,
report per day: coverage, Spearman, avoid-list precision (flagged common → actually plankton/schooler).
Also vary history length (last 30 / 60 / all days) to show the KB improves with more data.

### 4. Player — `krillion/player.py` + `scripts/play.py` (new)
- Input: a set of prompts (JSON or text; category optional, inferred from nearest past prompts if missing).
- Candidates: the 7B list fine-tune via `krillion/generation.py:generate` (style `list`) +
  `krillion/prompts.py:parse_final_list`, N samples, deduped by `krillion/match.py:normalize`.
- Order: pick the K candidates and order that maximize expected score of the first accepted answer,
  EV = Σ vᵢ pᵢ Π_{j<i}(1 − pⱼ). Swapping two neighbours changes EV by pᵢpⱼ(vᵢ − vⱼ), so within the chosen
  set the order is value-descending; choose the set by a small search over candidates.
- Output per prompt: ordered answers with p_valid, expected points, and the reason
  (e.g. "plankton on related prompt 2026-10-02#3").

### 5. Walk-forward replay — `scripts/replay.py` (new)
For each day D: KB as of D, play the 7 prompts, score with `SheetMatcher(...).lookup(mode="semi_strict")`
(also strict), log, move on.
- **Cache candidates** per (model, prompt key) under `results/candidates/` so every policy ranks the same pool.
- Policies: model order (frozen baseline), KB re-rank with KB frozen at Oct 31, KB re-rank growing daily,
  sheet oracle (ceiling on the pool).
- Metrics per day and overall: day score /700 at K = 1, 3, 5; first-attempt valid rate; rounds with no
  accepted answer; Deep Cut+ rate; Krillion hits. Bootstrap CIs over prompts and paired differences
  (reuse `scripts/evaluate.py:bootstrap`).
- "Gets better" = growing-KB minus frozen-KB, and its trend over days.
- Play every prompt of a day (real games include repeats); also report results excluding
  `dropped_near_duplicates` from `data/splits.json` for comparability with old runs.
- Days: design on val (Nov 1-10), report on test (Nov 11-30) and on the fresh Dec days.

### 6. Later (not in this milestone)
- Every N days, rebuild the RFT list data with new days and retrain the 7B list fine-tune
  (~1.5 h each). Compare learning curves with and without retraining.
- Wire the Wikipedia tools (`krillion/tools.py`) in as a candidate source.

## Files
- Modify: `krillion/data.py`, `.gitignore` (`data/knowledge/`, `results/candidates/`), `README.md`, `LOGBOOK.md`.
- New: `krillion/knowledge.py`, `krillion/player.py`, `scripts/update_data.py`, `scripts/kb_check.py`,
  `scripts/play.py`, `scripts/replay.py`, `tests/test_knowledge.py`, `tests/test_player.py`.
- Reuse: `load_sheets`, `normalize`, `SheetMatcher`, `generate`, `parse_final_list`, `list_messages`,
  `phrase_zipf`, `bootstrap`.

## Verification
1. `pytest -q`: existing 26+ tests pass, plus new ones:
   - leakage: a KB built `as_of=D` holds nothing from day D or later;
   - EV ordering: brute force over small sets matches the chosen order;
   - predict back-off on synthetic sheets.
2. `python scripts/kb_check.py --start 2026-11-01 --end 2026-11-10`: per-day Spearman around the
   0.4-0.66 measured above, and better with more history.
3. `python scripts/play.py prompts.json` on 7 val prompts prints ordered answers with reasons.
4. `python scripts/replay.py --name replay_val --start 2026-11-01 --end 2026-11-10`: per-day table;
   KB re-rank vs model order on identical candidates, with CIs. Then the test days and Dec days under new names.
5. Logbook entry with numbers and run names.
