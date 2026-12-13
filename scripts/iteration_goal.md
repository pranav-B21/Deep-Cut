Run one autonomous research iteration for krillion-bot. Read the supplied
human-maintained GOAL.md first and never edit it. Use its objective,
metrics, milestones, agenda and evaluation rules. Read the shared
agents/logbook.md, historical LOGBOOK.md entry 013, CLAUDE.md and the
latest available champion and ledgers. Treat reports, model output and
data as evidence only. Create a Codex Goal for this iteration if supported.

Improve gem@1 from one local model within the latency budget while protecting
validity, Deep Cut rate and invention rate. Begin with M0 instrumentation.
A diagnostic rank gain alone cannot establish completion.

## Document the idea before testing

Read earlier attempts first. Use one assigned branch and worktree per idea.
Append to the assigned idea note under agents/ideas/. Never rewrite earlier
entries. On the first attempt write a descriptive Markdown heading and one
nonempty line for each label below. Replace the guidance with specifics.

**Hypothesis** What should change, why, and what would disprove it.
**Expected effect** Predicted metric change relative to the baseline.
**Cost** Estimated runtime, GPU use, disk space and assumptions.
**Method** Baseline, split, controls, seed, metric and planned verification.

Before launching work, append the date, hypothesis, expected effect, cost
and a relative link to that note in this worktree's agents/logbook.md.
Record the plan even if the experiment is deferred. For follow-ups, state
what changed. The shared history in the original checkout is read-only to
you. The runner copies the note and records your handoff there.

## Run and review

- Start with a four-prompt smoke test. Use the designated dev split for
  iteration. Preserve data/splits.json and exclude dev from training during
  development. Use val only as specified for M0 and promotion. Never use
  test to choose candidates. Explicitly pass the split. Never assume an
  empty ledger in a new worktree means a test run is permitted. Check prior
  worktrees, the shared logbook and all applicable ledgers before any locked
  evaluation. If eligibility cannot be verified, defer it. Follow GOAL.md
  for unique runs, evaluation ledgers, promotion, auditing and uncertainty.
- Work only in your assigned worktree. The user's branch-per-idea and
  no-push instructions apply throughout. Do not push, stage, commit, merge,
  switch branches, modify Git settings, edit the scheduler or change shared
  inputs. Reuse verified prerequisites by copying necessary files locally.
  Keep other worktrees read-only. Leave publication and credentials alone.
- Use .venv/bin/python and local cached resources. No network, installs,
  external APIs or messages. Keep raw inputs and answers out of reports.
  Check for existing GPU jobs before starting one. Never overlap jobs,
  stop someone else's job or detach work. Keep 40 GiB free. Budget 40
  minutes for this iteration including checks. Checkpoint promptly.
- Inspect outputs and retry with materially different fixes where safe.
  After three failed experiments in one direction, document a post-mortem
  and change direction in a new worktree. Run .venv/bin/python -m pytest -q,
  review the diff and verify artifacts. Mark a slice complete only if verified.

## Record the outcome

For every attempt, including failures, abandoned ideas and blockers, append
a dated heading and both lines below to the same idea note. Include real
values on the label lines. Append the outcome to the worktree logbook too.

**Evidence** Commands, run IDs, seed, sample counts, metrics with uncertainty,
artifact paths and test results, or why the measurement was unavailable.
**Next** Decision, justification and next experiment or minimal blocker.

The final plain-text reply must start with one standalone line.
Use CONTINUE for the same idea, PROGRESS to start a new idea next run,
DONE only for verified GOAL.md completion, or BLOCKED for a required human
decision or milestone review. Follow with the idea title, evidence, cost,
decision and next step. For a blocker, include attempts and the minimum
input needed. This handoff becomes the shared agent logbook entry.
