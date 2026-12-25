# krillion-bot

Experiments in getting a language model to give **One in a Krillion** answers in
Krillion, the daily game where rarer valid answers score more
(Plankton 10 · Too Clever 15 · Schooler 30 · Rare 60 · Deep Cut 85 · One in a Krillion 100).
Rules, tiers and what we know about the answer sheets: [agents/krillion-game.md](agents/krillion-game.md).

See [Unattended Mac research](#unattended-mac-research) for the Codex iteration loop and controls.

## Status (2026-12-01)

No model here names Krillion-tier answers yet: 2 genuine hits in 8,192 sampled guesses across all runs.
Each prompt has only 1-2 Krillion answers among ~13,000 accepted, so the practical target for now is a
valid Deep Cut (85) on the first guess.

LoRA fine-tuning Qwen2.5-1.5B-Instruct on past answer sheets made its valid answers rarer, but most of its
guesses became invented, so the game score did not improve over simply prompting the base model to be obscure.

| run (128 held-out prompts) | valid guesses | pts per valid guess | game pts (first valid of 5) |
|---|---|---|---|
| base, plain prompt | 51% | 24 | 22.3 |
| base, "be obscure" prompt | 46% | 33 | 27.1 |
| LoRA on all sheet answers | 18% | 56 | 27.8 |
| LoRA on Deep Cut + Krillion answers | 13% | 69 | 22.5 |

Game-score differences are within the 95% bootstrap intervals. Details: [`agents/logbook.md`](agents/logbook.md).
Plans and results by training type: [`agents/plans/README.md`](agents/plans/README.md).

## How it works

1. `scripts/download.py` fetches the community answer dataset
   ([Microhx/krillion-answers](https://github.com/Microhx/krillion-answers); see its DATA-NOTICE.md).
2. `scripts/prepare.py` splits prompts by date (test = Nov 11-30, 2026) and writes LoRA training sets.
3. `mlx_lm.lora -c configs/lora.yaml ...` trains an adapter (Apple Silicon, MLX).
4. `scripts/evaluate.py` samples guesses for test prompts and scores them against the real sheets with
   `SheetMatcher`, which emulates the game's autocorrect.
5. `scripts/compare.py` prints all runs side by side; `scripts/audit_sample.py` dumps misses for hand-labeling.

## Reproduce

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate && uv pip install -e . pytest
python scripts/download.py && python scripts/prepare.py
python scripts/evaluate.py --name base_plain
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_high --adapter-path adapters/sft_high
python scripts/evaluate.py --name sft_high --adapter adapters/sft_high
python scripts/compare.py
```

## Unattended Mac research

The [agent logbook](agents/logbook.md) links the research agenda and
chronological handoffs. Follow the [standing goal](GOAL.md) and
[iteration brief](scripts/iteration_goal.md). The [training research](agents/research.md)
informs which experiments to pursue. The [release checklist](agents/release.md)
describes how to package and verify the winning model locally.
For a single
interactive [Codex Goal](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex),
pause any scheduled worker, wait for it to finish and use
`/goal Create a local branch and worktree for one idea, follow GOAL.md and scripts/iteration_goal.md, document the idea in agents/ideas/, verify it and append the outcome to agents/logbook.md. Never push.`

To schedule ongoing work on macOS, run these commands from the repository
on `rl-plan-optimized` with the local data, models, Python environment and
a ChatGPT-authenticated Codex CLI available. Installing starts a login agent
that edits local experiment worktrees and sends relevant project context to OpenAI.
Runs count toward Codex usage.

Each new idea gets a local `codex/krillion-*` branch based on the committed
`rl-plan-optimized` tip and a worktree in the runner's private `experiments/`
directory. The worker inherits the logbook and links to local inputs.
Before testing, record the hypothesis, expected effect, cost and method.
Each attempt adds evidence and a decision to the same idea note. The
runner collects the note in `agents/ideas/<experiment-id>.md` and appends
the handoff to the end of `agents/logbook.md` in the original checkout.
The same file holds the earlier numbered entries (001-015).
Code and new results stay uncommitted in their own worktree. Use
`git worktree list` to locate experiments, including older attempts.
`CONTINUE` keeps promising checkpoints in their current worktree for
controlled follow-ups. `PROGRESS` requires an explicit pivot decision
before creating a fresh worktree. The worker disables Git transport with
`GIT_ALLOW_PROTOCOL` set to an empty string. Never push.

```bash
.venv/bin/python scripts/iterate.py install
.venv/bin/python scripts/iterate.py status
```

The agent checks power and branch every 30 seconds. It prevents idle sleep
while eligible, allows display sleep and restarts at login or after a crash.
Stay logged in, plugged in and connected with the lid open. It starts at
most once per hour with a 45-minute limit. Unplugging or switching branches
can interrupt work and leave partial edits. Pause before working in the
same files. The status command shows the latest handoff and next eligible
start.

Each `codex exec` call uses workspace-write with automatic approval review,
including for local Metal access. Live web search is enabled for public
research. Up to two subagents may help with research, tests and review.
Only the primary worker runs GPU jobs. Inference uses one offline model.
The brief requests a native Goal when available. The schedule and continuity
use launchd, the logbook and the previous handoff independently of Goal support.
The brief restricts experiments to local resources, prohibits publishing
and separates dev iteration, validation promotion and locked test evaluation.
These research rules are instructions to Codex. Review local changes before committing.

```bash
.venv/bin/python scripts/iterate.py pause      # finish the current run
.venv/bin/python scripts/iterate.py resume     # honor the hourly limit
.venv/bin/python scripts/iterate.py uninstall  # stop immediately and remove the login job
```

Verified local release completion pauses the runner. A milestone review, blocker or
three consecutive execution failures pause the worker and request a local
macOS notification. Check `status` if notifications are disabled. The
private runner copy, brief, schedule, last report, `latest.log` and
`service.log` remain in `~/Library/Application Support/KrillionCodex/`
after uninstall. Reinstall to pick up runner or brief edits. Existing pause
state survives reinstall.
