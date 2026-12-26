"""Run scripts/daily.py on this Mac whenever the dataset has new data.

  python scripts/daily_schedule.py install    # check every hour, and once right away
  python scripts/daily_schedule.py status     # is it on, and what did it last do
  python scripts/daily_schedule.py uninstall

Each check asks for finished game days we lack and recent ones that changed. Models only load when the data or configs/daily.json changed,
no other model job is running, and this checkout is on main. A check missed while the Mac sleeps runs when it wakes.
"""

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "com.krillion.daily"
PLIST = Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
LOG = ROOT / "results" / "daily.log"


def job(root, python, log):
    return {
        "Label": LABEL,
        "ProgramArguments": [str(python), str(root / "scripts" / "daily.py"), "--scheduled"],
        "WorkingDirectory": str(root),
        "EnvironmentVariables": {"PYTHONPATH": str(root), "PYTHONUNBUFFERED": "1",
                                 "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
        "StartInterval": 3600, "RunAtLoad": True, "ProcessType": "Background",
        "StandardOutPath": str(log), "StandardErrorPath": str(log),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["install", "status", "uninstall"])
    action = parser.parse_args().action
    if sys.platform != "darwin":
        sys.exit("This uses launchd, so it only works on a Mac")
    domain = f"gui/{os.getuid()}"
    if action == "install":
        python = ROOT / ".venv" / "bin" / "python"
        if not python.exists():
            sys.exit(f"{python} not found. Run this from the main checkout.")
        if PLIST.exists():
            sys.exit("Already installed. Uninstall it first to reinstall.")
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        PLIST.write_bytes(plistlib.dumps(job(ROOT, python, LOG)))
        try:
            subprocess.run(["/bin/launchctl", "bootstrap", domain, str(PLIST)], check=True)
        except (OSError, subprocess.CalledProcessError):
            PLIST.unlink()
            raise
        print(f"Installed. It checks every hour and logs to {LOG}")
    elif action == "uninstall":
        subprocess.run(["/bin/launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True)
        PLIST.unlink(missing_ok=True)
        print("Uninstalled")
    else:
        loaded = subprocess.run(["/bin/launchctl", "print", f"{domain}/{LABEL}"], capture_output=True).returncode == 0
        print("On" if loaded else "Off")
        if LOG.exists():
            print("\n".join(LOG.read_text().splitlines()[-5:]))


if __name__ == "__main__":
    main()
