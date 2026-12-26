"""Point git's branch folders and the project's links at this machine's paths. Used by setup.sh; safe to run again.

usage: python3 fix_paths.py ROOT      (Python 3.9 or newer, standard library only)
"""
import os
import sys
from pathlib import Path

MAC = "/Users/pranavbelligundu/Documents/GitHub/krillion-bot"
root = Path(sys.argv[1]).resolve()

folders = [p.parent for base in (".worktrees", ".claude/worktrees") for p in sorted((root / base).glob("*/.git"))]
for folder in folders:                     # each branch folder and .git name each other by full path
    own = root / ".git/worktrees" / Path((folder / ".git").read_text().split("gitdir: ")[1].strip()).name
    if not own.is_dir():
        sys.exit(f"{folder} has no entry in .git/worktrees")
    (folder / ".git").write_text(f"gitdir: {own}\n")
    (own / "gitdir").write_text(f"{folder}/.git\n")

moved = dead = 0
for base, dirs, files in os.walk(root):
    if Path(base) == root:
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", ".vista")]
    for name in dirs + files:
        link = Path(base, name)
        if not link.is_symlink():
            continue
        to = os.readlink(link)
        if to == MAC or to.startswith(MAC + "/"):
            link.unlink()
            link.symlink_to(str(root) + to[len(MAC):])
            moved += 1
        if not link.exists() and "wandb" not in link.parts:   # W&B's own log links point into the Mac's cache
            print(f"leads nowhere: {link} -> {os.readlink(link)}")
            dead += 1
print(f"{len(folders)} branch folders and {moved} links now point into {root}")
sys.exit(1 if dead else 0)
