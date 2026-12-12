"""Download the latest community dataset snapshot without touching the original file.

Saves data/raw/snapshots/<generated_at>.jsonl.gz and prints the days it adds.
Read github.com/Microhx/krillion-answers DATA-NOTICE.md before publishing anything derived from it.
"""

import hashlib
import json
import urllib.request

from krillion.data import RAW, SNAPSHOTS, days, latest_snapshot, load_sheets

BASE = "https://raw.githubusercontent.com/Microhx/krillion-answers/main/data/"


def main():
    manifest = json.loads(urllib.request.urlopen(BASE + "manifest.json").read())
    stamp = manifest["generated_at"].replace(":", "").replace(".", "")
    target = SNAPSHOTS / f"{stamp}.jsonl.gz"
    previous = latest_snapshot()
    if target.exists():
        print(f"already have {target.name}")
        return
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(BASE + "krillion-answers.jsonl.gz", tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != manifest["files"]["jsonl_gz"]["sha256"]:
        tmp.unlink()
        raise SystemExit(f"sha256 mismatch for {target.name}")
    tmp.replace(target)
    target.with_suffix("").with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    old, new = set(days(load_sheets(previous))), days(load_sheets(target))
    added = [d for d in new if d not in old]
    print(f"saved {target.name}: {len(new)} days ({new[0]} to {new[-1]}); new since {previous.name}: {added}")
    if previous == RAW:
        print("the original file is unchanged; code reading RAW keeps seeing the old data")


if __name__ == "__main__":
    main()
