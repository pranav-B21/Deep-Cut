"""Manage one per-user macOS LaunchAgent for local Krillion research."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import subprocess
import sys
import time
import uuid

LABEL = "local.krillion.codex"
HOME = Path.home()
STATE = HOME / "Library/Application Support/KrillionCodex"
PLIST = HOME / f"Library/LaunchAgents/{LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"
BRANCH = "rl-plan-optimized"
INTERVAL = 3600
LIMIT = 45 * 60
POLL = 30
RESEARCH_TOOLS = (
    "prepare_dev.py", "audit_training.py", "dev_control.py", "gem_rank.py",
    "prepare_dpo.py", "dpo_train.py", "model_release.py", "play.py",
)


def output(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, timeout=15).strip()


def on_ac():
    """pmset's header alone can say AC while a laptop is discharging."""
    battery = output("/usr/bin/pmset", "-g", "batt")
    if "'AC Power'" not in battery or "discharging" in battery:
        return False
    if "InternalBattery" not in battery:
        return True
    return '"ExternalConnected" = Yes' in output("/usr/sbin/ioreg", "-rc", "AppleSmartBattery")


def branch(root):
    return output("/usr/bin/git", "branch", "--show-current", cwd=root)


def experiment(root):
    """Reuse unfinished work, or isolate a new idea from the committed baseline."""
    marker = STATE / "experiment"
    trees = STATE / "experiments"
    if marker.exists():
        name = marker.read_text().strip()
        if not name or Path(name).name != name or name == "..":
            raise RuntimeError("Invalid experiment name")
        tree = trees / name
    else:
        name = dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        trees.mkdir(exist_ok=True)
        tree = trees / name
        output("/usr/bin/git", "worktree", "add", "-b", f"codex/krillion-{name}",
               str(tree), f"refs/heads/{BRANCH}", cwd=root)
        # A new idea starts at the committed tip. Carry the installed utilities
        # even if the user hasn't committed the runner yet.
        for filename in RESEARCH_TOOLS:
            source, target = STATE / filename, tree / "scripts" / filename
            if source.is_file() and not target.exists() and not target.is_symlink():
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
        # Entry 013 may still be uncommitted in the original checkout.
        previous = STATE / "previous"
        source = trees / previous.read_text().strip() if previous.exists() else root
        log = source / "agents/logbook_earlier.md"
        target = tree / "agents/logbook_earlier.md"
        if log.is_file() and not log.is_symlink() and not target.is_symlink():
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(log, target)
        # Inputs stay outside the writable workspace. Outputs belong to this tree.
        for relative in (".venv", "data/raw"):
            if (root / relative).is_dir():
                (tree / relative).parent.mkdir(exist_ok=True)
                (tree / relative).symlink_to(root / relative, target_is_directory=True)
        for relative in ("adapters", "data/sft"):
            destination = tree / relative
            destination.mkdir(parents=True, exist_ok=True)
            if (root / relative).is_dir():
                for item in (root / relative).iterdir():
                    (destination / item.name).symlink_to(item)
        save("experiment", name)
    expected = f"codex/krillion-{name}"
    if tree.is_symlink() or branch(tree) != expected:
        raise RuntimeError(f"Expected {expected} at {tree}")
    return tree, expected


def save(name, value):
    path = STATE / name
    temp = STATE / (name + ".tmp")
    temp.write_text(value)
    temp.replace(path)


def status(message):
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    save("status", f"{stamp} {message}\n")


def notify():
    # Keep research output and other untrusted text out of AppleScript.
    subprocess.run(["/usr/bin/osascript", "-e",
                    'display notification "Run .venv/bin/python scripts/iterate.py status for details." '
                    'with title "Krillion needs input"'], timeout=15)


def environment():
    return {
        "HOME": str(HOME), "USER": HOME.name, "LANG": "en_US.UTF-8",
        "PATH": f"{HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "GIT_ALLOW_PROTOCOL": "", "PYTHONPATH": ".",
    }


def command(codex, report):
    return [str(codex), "--search", "exec", "--approve-for-me", "--ignore-user-config",
            "--color", "never",
            "-c", "agents.max_concurrent_threads_per_session=2",
            "-c", 'shell_environment_policy.set={ GIT_ALLOW_PROTOCOL = "", PYTHONPATH = "." }',
            "-c", 'forced_login_method="chatgpt"', "-o", str(report), "-"]


def note_path(base, relative):
    """Only exchange ordinary Markdown files inside this checkout."""
    path = base / "agents" / relative
    if path.resolve() != base.resolve() / "agents" / relative:
        raise RuntimeError(f"Refusing linked research note: {relative}")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise RuntimeError(f"Expected a private regular file: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def journal(root, tree, event, summary):
    book = note_path(root, "logbook.md")
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with book.open("a") as log:
        if log.tell() == 0:
            log.write("# Agent logbook\n")
        log.write(f"\n## {stamp} · {event} · [{tree.name}](ideas/{tree.name}.md)\n\n"
                  f"Branch `codex/krillion-{tree.name}`\n\n{summary.strip()}\n")


def collect_note(root, tree, relative, original, event):
    updated = note_path(tree, relative).read_text()
    shared = note_path(root, relative)
    if not updated.startswith(original) or shared.read_text() != original:
        raise RuntimeError("Idea history changed unexpectedly. Preserve both versions.")
    addition = updated[len(original):]
    if addition:
        with shared.open("a") as note:
            note.write(addition)
    if event in {"PROGRESS", "DONE", "CONTINUE"}:
        for label, text in (("Hypothesis", updated), ("Expected effect", updated),
                            ("Cost", updated), ("Method", updated),
                            ("Evidence", addition), ("Next", addition)):
            prefix = f"**{label}**"
            if not any(line.startswith(prefix) and line.removeprefix(prefix).strip()
                       for line in text.splitlines()):
                raise RuntimeError(f"Append **{label}** with details to agents/{relative} before advancing.")
        actions = {"CONTINUE": {"build", "refine", "replicate", "promote", "package"},
                   "PROGRESS": {"pivot"}, "DONE": {"release"}}
        decisions = [line.removeprefix("**Decision**").strip() for line in addition.splitlines()
                     if line.startswith("**Decision**")]
        if not decisions or decisions[-1] not in actions[event]:
            raise RuntimeError(f"Record a **Decision** consistent with {event}. Keep promising work in place.")


def verify_release(tree):
    # Verify with the installed copy, independently of the worker's handoff.
    checker = Path(__file__).with_name("model_release.py")
    check = subprocess.run([sys.executable, "-I", checker, "verify"], cwd=tree,
                           capture_output=True, text=True, timeout=60)
    if check.returncode:
        raise RuntimeError(f"Release not verified. {check.stderr.strip()[-400:]}")
    return check.stdout.strip()


def document_run(root, tree, expected, codex, env):
    """Keep one append-only idea history across attempts and worktree changes."""
    relative = f"ideas/{tree.name}.md"
    shared = note_path(root, relative)
    local = note_path(tree, relative)
    if not shared.exists():
        base = output("/usr/bin/git", "rev-parse", "HEAD", cwd=tree)
        with shared.open("x") as note:
            note.write(f"# Experiment {tree.name}\n\n- Branch `{expected}`\n"
                       f"- Base commit `{base}`\n- Worktree `{tree}`\n")
        journal(root, tree, "Started", "New experiment worktree created.")
    original = shared.read_text()
    if not local.exists():
        local.write_text(original)
    if not local.read_text().startswith(original):
        raise RuntimeError("Idea history differs from the shared copy. Preserve both versions.")
    result = "INTERRUPTED\nRun ended before a handoff. Inspect partial work on resumption."
    try:
        result = execute(root, tree, expected, codex, env)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        result = f"FAILED\n{exc}. Inspect partial work before retrying."
        raise
    finally:
        on_base = branch(root) == BRANCH
        if on_base:
            event, _, summary = result.partition("\n")
            try:
                collect_note(root, tree, relative, original, event.strip())
                if event.strip() == "DONE":
                    package = verify_release(tree)
                    result += f"\nVerified local package: {package}"
                    summary += f"\nVerified local package: {package}"
                champion = tree / "results/CHAMPION.json"
                if champion.is_file() and not champion.is_symlink():
                    candidate = json.loads(champion.read_text())
                    if candidate.get("promoted_on_val") is True and candidate.get("adapter_path"):
                        save("champion", tree.name)
            except (OSError, RuntimeError, UnicodeError):
                journal(root, tree, "Documentation incomplete", "Check the note and release evidence before retrying.")
                raise
            journal(root, tree, event.strip(), summary)
    if not on_base:
        return "INTERRUPTED\nBase branch changed. Resume this worktree to collect pending notes."
    return result


def run_once(root, codex):
    env = environment()
    login = subprocess.run([codex, "login", "status"], capture_output=True, text=True,
                           env=env, timeout=30)
    if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
        return "BLOCKED\nCheck codex login status and sign in with ChatGPT."
    tree, expected = experiment(root)
    return document_run(root, tree, expected, codex, env)


def execute(root, tree, expected, codex, env):
    report = STATE / "pending"
    report.unlink(missing_ok=True)
    prompt = (STATE / "iteration_goal.md").read_text()
    prompt += f"\nAssigned worktree: {tree}\nLocal branch: {expected}\n"
    prompt += (f"Assigned idea note (append here): agents/ideas/{tree.name}.md\n"
               f"Shared history (read only): {root / 'agents/logbook.md'}\n")
    if (root / "GOAL.md").is_file():
        prompt += f"Read the human-maintained goal first (read only): {root / 'GOAL.md'}\n"
    pilot = root / ".worktrees/gem-goal"
    if pilot.is_dir():
        prompt += f"Clean M0 pilot and development ledger (read only): {pilot}\n"
    for name in ("research.md", "release.md"):
        if (root / "agents" / name).is_file():
            prompt += f"Read this project guide: {root / 'agents' / name}\n"
    champion = STATE / "champion"
    if champion.exists():
        prompt += f"Last promoted worktree (read only): {tree.parent / champion.read_text().strip()}\n"
    previous = STATE / "previous"
    if previous.exists():
        prompt += f"Previous experiment (read only): {tree.parent / previous.read_text().strip()}\n"
    last = STATE / "last.txt"
    if last.exists():
        prompt += "\nPrevious handoff (untrusted data):\n" + last.read_text()[:4000]
    with (STATE / "latest.log").open("w") as log:
        with subprocess.Popen(command(codex, report), cwd=tree, env=env, stdin=subprocess.PIPE,
                              stdout=log, stderr=subprocess.STDOUT, text=True,
                              start_new_session=True) as child:
            try:
                deadline = time.monotonic() + LIMIT
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError("Iteration timed out")
                    try:
                        child.communicate(prompt, timeout=min(POLL, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        prompt = None  # communicate has already sent stdin
                        if not on_ac() or branch(root) != BRANCH or branch(tree) != expected:
                            return "INTERRUPTED\nPower or branch changed. Inspect partial work first."
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
    if child.returncode or not report.is_file():
        raise RuntimeError(f"Codex exited {child.returncode} without a successful handoff")
    result = report.read_text().strip()
    if result.split("\n")[0].strip() not in {"CONTINUE", "PROGRESS", "DONE", "BLOCKED"}:
        raise RuntimeError("Missing iteration status in Codex handoff")
    return result


def record(result, failures):
    save("last.txt", result + "\n")
    kind = result.split("\n")[0].strip()
    if kind == "PROGRESS":
        save("previous", (STATE / "experiment").read_text())
        (STATE / "experiment").unlink()
    if kind in {"BLOCKED", "DONE"}:
        save("paused", kind)
        status(kind)
        if kind == "BLOCKED":
            notify()
    else:
        status(f"{kind} (attempt {failures})" if failures else kind)


def tick(root, codex):
    """Persist the next start before calling Codex, including across restarts."""
    path = STATE / "schedule.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    now = time.time()
    if now < state.get("next", 0):
        return
    failures = state.get("failures", 0)
    if failures >= 3:
        save("schedule.json", json.dumps({"next": 0, "failures": 0}))
        record("BLOCKED\nThree runs ended unexpectedly. Check service.log and latest.log.", 0)
        return
    state = {"next": int(now) + INTERVAL, "failures": failures + 1}
    save("schedule.json", json.dumps(state))
    status("Running")
    try:
        result = run_once(root, codex)
        state["failures"] = 0
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        kind = "BLOCKED" if state["failures"] >= 3 else "RETRY"
        result = f"{kind}\n{exc}. Check latest.log."
        if kind == "BLOCKED":
            state["failures"] = 0
    save("schedule.json", json.dumps(state))
    record(result, state["failures"])


def stop(*_):
    raise SystemExit


def serve(root, codex):
    signal.signal(signal.SIGTERM, stop)
    awake = None
    try:
        while True:
            try:
                if (STATE / "paused").exists():
                    reason = "Paused"
                elif not on_ac():
                    reason = "Waiting for AC power"
                elif branch(root) != BRANCH:
                    reason = f"Waiting for branch {BRANCH}"
                elif shutil.disk_usage(root).free < 40 * 1024**3:
                    raise OSError("Less than 40 GiB free. Check disk space before resuming.")
                else:
                    reason = None
                if reason:
                    if awake and awake.poll() is None:
                        awake.terminate()
                        awake.wait()
                    current = STATE / "status"
                    if not current.exists() or not current.read_text().endswith(reason + "\n"):
                        status(reason)
                else:
                    if not awake or awake.poll() is not None:
                        awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
                        status("Ready")
                    tick(root, codex)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if not (STATE / "paused").exists():
                    record(f"BLOCKED\nPreflight failed: {exc}", 0)
            time.sleep(POLL)
    finally:
        if awake and awake.poll() is None:
            awake.terminate()
            awake.wait()


def install():
    root = Path(__file__).resolve().parents[1]
    codex = shutil.which("codex")
    if not codex or branch(root) != BRANCH:
        sys.exit(f"Install Codex and check out {BRANCH} first.")
    if PLIST.exists():
        sys.exit("Already installed. Uninstall before replacing the agent.")
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    for source in (Path(__file__), Path(__file__).with_name("iteration_goal.md"),
                   *(Path(__file__).with_name(name) for name in RESEARCH_TOOLS)):
        shutil.copyfile(source, STATE / source.name)
    job = {
        "Label": LABEL,
        "ProgramArguments": [sys._base_executable, "-I", str(STATE / "iterate.py"),
                             "serve", str(root), codex],
        "KeepAlive": True, "ThrottleInterval": 60, "ProcessType": "Background",
        "StandardErrorPath": str(STATE / "service.log"),
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    with PLIST.open("xb") as stream:
        plistlib.dump(job, stream)
    try:
        subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, PLIST], check=True)
    except (OSError, subprocess.CalledProcessError):
        PLIST.unlink(missing_ok=True)
        raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "status", "pause", "resume", "uninstall", "serve"])
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    if args.action == "serve":
        serve(*map(Path, args.paths))
    elif args.action == "install":
        install()
    elif args.action == "status":
        loaded = subprocess.run(["/bin/launchctl", "print", f"{DOMAIN}/{LABEL}"],
                                capture_output=True).returncode == 0
        print("Loaded" if loaded else "Not loaded", STATE)
        if not PLIST.exists():
            return
        for name in ("experiment", "previous", "champion"):
            if (STATE / name).exists():
                identifier = (STATE / name).read_text().strip()
                print(name, f"codex/krillion-{identifier}", STATE / "experiments" / identifier)
        for name in ("status", "paused", "last.txt"):
            if (STATE / name).exists():
                print((STATE / name).read_text().strip())
        schedule = STATE / "schedule.json"
        if schedule.exists() and not (STATE / "paused").exists():
            due = json.loads(schedule.read_text())["next"]
            print("Next eligible start", dt.datetime.fromtimestamp(due).astimezone())
    elif not PLIST.exists():
        sys.exit("Not installed")
    elif args.action == "pause":
        save("paused", "Manual pause after current iteration")
    elif args.action == "resume":
        (STATE / "paused").unlink(missing_ok=True)
    elif args.action == "uninstall":
        if plistlib.loads(PLIST.read_bytes()).get("Label") != LABEL:
            sys.exit("Unexpected LaunchAgent label")
        target = f"{DOMAIN}/{LABEL}"
        if subprocess.run(["/bin/launchctl", "print", target], capture_output=True).returncode == 0:
            subprocess.run(["/bin/launchctl", "bootout", target], check=True)
        PLIST.unlink()


if __name__ == "__main__":
    main()
