"""Exercise the unattended loop offline, without contacting Codex or launchd."""

import json
import plistlib
from pathlib import Path
import subprocess

import pytest

from scripts import iterate


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(iterate, "STATE", tmp_path)
    monkeypatch.setattr(iterate, "PLIST", tmp_path / "job.plist")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-inherit")
    (tmp_path / "iteration_goal.md").write_text("Test goal")
    git = ["/usr/bin/git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q", "-b", iterate.BRANCH], check=True)
    subprocess.run([*git, "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                    "commit", "--allow-empty", "-qm", "Local test fixture"], check=True)
    return tmp_path


@pytest.mark.parametrize("battery, charger, expected", [
    ("'Battery Power'", "Yes", False),
    ("'AC Power' InternalBattery discharging", "Yes", False),
    ("'AC Power' InternalBattery charging", "No", False),
    ("'AC Power' InternalBattery charging", "Yes", True),
    ("'AC Power'", "No", True),
])
def test_power(monkeypatch, battery, charger, expected):
    def output(command, *_):
        return battery if command.endswith("pmset") else f'"ExternalConnected" = {charger}'
    monkeypatch.setattr(iterate, "output", output)
    assert iterate.on_ac() is expected


def fake_cli(state, action, *, document=True):
    path = state / "codex"
    path.write_text(f"""#!{iterate.sys.executable}
import os, sys, time
from pathlib import Path
if sys.argv[1:] == ['login', 'status']:
    print("Logged in using ChatGPT", file=sys.stderr)
    sys.exit()
assert 'OPENAI_API_KEY' not in os.environ
assert os.environ['GIT_ALLOW_PROTOCOL'] == ''
assert Path.cwd().parent.name == 'experiments'
assert sys.argv[1:4] == ['--search', 'exec', '--approve-for-me']
assert 'agents.max_concurrent_threads_per_session=2' in sys.argv
assert '--dangerously-bypass-approvals-and-sandbox' not in sys.argv
assert 'forced_login_method="chatgpt"' in sys.argv
report = Path(sys.argv[sys.argv.index('-o') + 1])
prompt = sys.stdin.read()
idea = Path('agents/ideas') / (Path.cwd().name + '.md')
assert str(idea) in prompt
if {document}:
    with idea.open('a') as out:
        out.write('\\n**Hypothesis** Gem likelihood varies.\\n**Method** Rank held-out gems.\\n')
        out.write('**Expected effect** Better rank.\\n**Cost** One short GPU job.\\n')
        out.write('**Evidence** Ran a controlled fixture.\\n**Next** Verify.\\n')
{action}
if {document} and report.exists() and not idea.is_symlink():
    action = dict(CONTINUE="refine", PROGRESS="pivot", DONE="release").get(report.read_text().splitlines()[0])
    with idea.open('a') as out:
        out.write('**Decision** ' + str(action) + '\\n')
""")
    path.chmod(0o700)
    return path


def test_iteration_handoff_and_cadence(state, monkeypatch):
    monkeypatch.setattr(iterate, "verify_release", lambda tree: "fixture")
    clock = [100]
    monkeypatch.setattr(iterate.time, "time", lambda: clock[0])
    cli = fake_cli(state, r"""
assert 'Test goal' in prompt
report.write_text('DONE\nVerified' if 'First step' in prompt else 'PROGRESS\nFirst step')
""")
    iterate.tick(state, cli)
    assert (state / "last.txt").read_text().startswith("PROGRESS")
    clock[0] += 3599
    iterate.tick(state, cli)
    assert not (state / "paused").exists()
    clock[0] += 1
    iterate.tick(state, cli)
    assert (state / "paused").read_text() == "DONE"
    assert "Verified" in (state / "last.txt").read_text()


def test_three_failed_runs_pause_and_alert_once(state, monkeypatch):
    messages = []
    monkeypatch.setattr(iterate, "notify", lambda: messages.append("alert"))
    monkeypatch.setattr(iterate, "INTERVAL", 0)
    cli = fake_cli(state, "sys.exit(1)")
    (state / "pending").write_text("DONE\nstale")
    for _ in range(2):
        iterate.tick(state, cli)
        assert not (state / "paused").exists()
    iterate.tick(state, cli)
    assert messages == ["alert"]
    assert (state / "paused").read_text() == "BLOCKED"
    assert json.loads((state / "schedule.json").read_text())["failures"] == 0


def test_interrupt_on_unplug(state, monkeypatch):
    monkeypatch.setattr(iterate, "POLL", 0.1)
    monkeypatch.setattr(iterate, "on_ac", lambda: False)
    cli = fake_cli(state, "time.sleep(5)")
    assert iterate.run_once(state, cli).startswith("INTERRUPTED")
    assert "INTERRUPTED" in (state / "agents/logbook.md").read_text()


def test_invalid_handoff(state):
    with pytest.raises(RuntimeError, match="Missing iteration status"):
        iterate.run_once(state, fake_cli(state, "report.write_text('maybe')"))
    assert "FAILED" in (state / "agents/logbook.md").read_text()


def test_install_uses_private_copy_and_correct_checkout(tmp_path, state, monkeypatch):
    private = tmp_path / "private"
    monkeypatch.setattr(iterate, "STATE", private)
    monkeypatch.setattr(iterate, "branch", lambda _: iterate.BRANCH)
    monkeypatch.setattr(iterate.shutil, "which", lambda _: "/test/bin/codex")
    calls = []
    monkeypatch.setattr(iterate.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    iterate.install()
    assert calls == [["/bin/launchctl", "bootstrap", iterate.DOMAIN, iterate.PLIST]]
    job = plistlib.loads(iterate.PLIST.read_bytes())
    assert job["KeepAlive"]
    assert job["ProgramArguments"][2:] == [
        str(private / "iterate.py"), "serve", str(Path(iterate.__file__).resolve().parents[1]),
        "/test/bin/codex"]
    assert (private / "iteration_goal.md").is_file()


def test_slow_run_survives_multiple_checks(state, monkeypatch):
    monkeypatch.setattr(iterate, "POLL", 0.05)
    monkeypatch.setattr(iterate, "on_ac", lambda: True)
    cli = fake_cli(state, r"time.sleep(0.2); report.write_text('PROGRESS\nChecked')")
    assert iterate.run_once(state, cli) == "PROGRESS\nChecked"


def test_deadline_stops_hung_run(state, monkeypatch):
    monkeypatch.setattr(iterate, "LIMIT", 0.1)
    monkeypatch.setattr(iterate, "on_ac", lambda: True)
    with pytest.raises(RuntimeError, match="timed out"):
        iterate.run_once(state, fake_cli(state, "time.sleep(5)"))


def test_failed_login_does_not_run_research(state):
    cli = state / "codex"
    cli.write_text("#!/bin/sh\necho 'Logged in with API key'\n")
    cli.chmod(0o700)
    assert iterate.run_once(state, cli).startswith("BLOCKED")
    assert not (state / "latest.log").exists()


def test_repeated_crashes_stop_without_fourth_run(state, monkeypatch):
    (state / "schedule.json").write_text('{"next": 0, "failures": 3}')
    monkeypatch.setattr(iterate, "notify", lambda: None)
    iterate.tick(state, state / "missing")
    assert (state / "paused").read_text() == "BLOCKED"
    assert "unexpectedly" in (state / "last.txt").read_text()


def test_worktree_per_idea_and_no_git_transport(state, monkeypatch):
    monkeypatch.setattr(iterate, "verify_release", lambda tree: "fixture")
    monkeypatch.setattr(iterate, "INTERVAL", 0)
    (state / "agents").mkdir(exist_ok=True)
    (state / "agents/logbook_earlier.md").write_text("Existing research")
    for folder in (".venv", "data/raw", "data/sft/rft", "adapters/baseline"):
        (state / folder).mkdir(parents=True)
    cli = fake_cli(state, r"""
from subprocess import run
assert run(['/usr/bin/git', 'ls-remote', '.'], capture_output=True).returncode != 0
assert Path('adapters/baseline').is_dir()
assert Path('data/raw').is_dir()
if 'Next idea' in prompt:
    assert not Path('first.py').exists()
    assert 'First result' in Path('agents/logbook_earlier.md').read_text()
    report.write_text('DONE\nVerified')
elif Path('first.py').exists():
    Path('agents/logbook_earlier.md').write_text('First result')
    report.write_text('PROGRESS\nNext idea')
else:
    Path('first.py').touch()
    report.write_text('CONTINUE\nKeep working')
""")
    iterate.tick(state, cli)
    first, initial_branch = iterate.experiment(state)
    assert initial_branch.startswith("codex/krillion-")
    assert (first / "first.py").exists()
    iterate.tick(state, cli)
    assert (state / "previous").read_text() == first.name
    iterate.tick(state, cli)
    second, next_branch = iterate.experiment(state)
    assert first != second and initial_branch != next_branch
    assert (state / "paused").read_text() == "DONE"
    assert iterate.branch(state) == iterate.BRANCH
    assert (state / "agents/logbook_earlier.md").read_text() == "Existing research"
    assert not (state / "first.py").exists()
    history = (state / "agents/logbook.md").read_text()
    assert history.count(" · Started · ") == 2
    assert "Keep working" in history and "Next idea" in history and "Verified" in history
    for tree, attempts in ((first, 2), (second, 1)):
        relative = f"ideas/{tree.name}.md"
        assert f"]({relative})" in history
        shared = (state / "agents" / relative).read_text()
        assert shared == (tree / "agents" / relative).read_text()
        assert shared.count("**Evidence**") == attempts
        assert f"codex/krillion-{tree.name}" in shared


def test_missing_new_notes_cannot_finish_or_rotate(state, monkeypatch):
    monkeypatch.setattr(iterate, "INTERVAL", 0)
    iterate.tick(state, fake_cli(state, "report.write_text('CONTINUE')"))
    tree, _ = iterate.experiment(state)
    cli = fake_cli(state, "report.write_text('PROGRESS')", document=False)
    iterate.tick(state, cli)
    assert iterate.experiment(state)[0] == tree
    assert not (state / "previous").exists()
    assert "**Evidence**" in (state / "last.txt").read_text()
    assert "Documentation incomplete" in (state / "agents/logbook.md").read_text()


def test_shared_notes_preserve_existing_history(state):
    book = state / "agents/logbook.md"
    book.parent.mkdir()
    book.write_text("Prior research\n")
    cli = fake_cli(state, "report.write_text('CONTINUE')")
    iterate.run_once(state, cli)
    tree, _ = iterate.experiment(state)
    shared = state / "agents/ideas" / f"{tree.name}.md"
    prior = shared.read_text()
    bad = fake_cli(state, "idea.write_text('replaced'); report.write_text('DONE')")
    with pytest.raises(RuntimeError, match="history changed"):
        iterate.run_once(state, bad)
    assert shared.read_text() == prior
    assert book.read_text().startswith("Prior research\n")


def test_linked_note_is_never_collected(state):
    other = state / "unrelated"
    other.write_text("private text")
    cli = fake_cli(state, f"idea.unlink(); idea.symlink_to({str(other)!r}); report.write_text('DONE')")
    with pytest.raises(RuntimeError, match="linked research note"):
        iterate.run_once(state, cli)
    assert other.read_text() == "private text"
    assert all("private text" not in p.read_text() for p in (state / "agents").rglob("*.md"))


def test_done_requires_actual_release(state):
    cli = fake_cli(state, "report.write_text('DONE\\nLooks good')")
    iterate.tick(state, cli)
    assert "Release not verified" in (state / "last.txt").read_text()
    assert not (state / "paused").exists()
    assert (state / "experiment").exists()


def test_positive_decision_cannot_rotate(state):
    tree, _ = iterate.experiment(state)
    rel = "ideas/example.md"
    iterate.note_path(state, rel).write_text("")
    note = iterate.note_path(tree, rel)
    labels = ("Hypothesis", "Expected effect", "Method", "Cost", "Evidence", "Next")
    note.write_text("".join(f"**{key}** test\n" for key in labels) + "**Decision** replicate\n")
    with pytest.raises(RuntimeError, match="Keep promising work"):
        iterate.collect_note(state, tree, rel, "", "PROGRESS")
