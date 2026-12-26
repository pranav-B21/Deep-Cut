#!/bin/bash
# Run once on a Vista GPU node (idev -p gh-dev -N 1 -n 1 -m 120), after the copy. Safe to run again if it stops.
#   cd $WORK/krillion-bot/.worktrees/vista && bash vista/setup.sh
# 1 repair branch folders and links  2 move data and adapters to $SCRATCH  3 container  4 packages  5 the 7B model (4 GB)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd -P)
root=${here%%/.worktrees/*}
name=$(basename "$root")
scratch=$SCRATCH/$name
[ "$(uname -s)-$(uname -m)" = Linux-aarch64 ] || { echo "this is not a Vista node"; exit 1; }
nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU here: start a GPU node first (idev -p gh-dev -N 1 -n 1 -m 120)"; exit 1; }
[ "$root" != "$WORK/looped-lens-challenge" ] || exit 1
mkdir -p "$root/.vista/bin" "$scratch"; chmod 700 "$scratch"
touch "$root/.vista/started"               # from here on copy_to_vista.sh refuses to run

echo "== 1. branch folders and links"
git -C "$root" config core.ignorecase false
git -C "$root" config core.precomposeunicode false
for skip in adapters data/raw data/sft .vista; do   # .gitignore ignores the folders, not links to them
  grep -qxF "$skip" "$root/.git/info/exclude" 2>/dev/null || echo "$skip" >> "$root/.git/info/exclude"
done
python3 "$here/vista/fix_paths.py" "$root"

echo "== 2. data and adapters to \$SCRATCH"
cd "$root"
for d in adapters data/raw data/sft .worktrees/*/adapters .worktrees/*/data/sft .worktrees/*/data/raw; do   # same layout there, so links between them hold
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  mkdir -p "$scratch/$d"
  cp -a "$d/." "$scratch/$d/"
  diff -rq --no-dereference "$d" "$scratch/$d" >/dev/null || { echo "the copy of $d differs; nothing was removed"; exit 1; }
  rm -rf "$d"; ln -s "$scratch/$d" "$d"
  echo "moved $d"
done
python3 "$here/vista/fix_paths.py" "$root"
git -C "$root" worktree list | wc -l | sed 's/$/ checkouts/'
for w in "$root" "$root"/.worktrees/*/; do git -C "$w" status --short >/dev/null || { echo "broken: $w"; exit 1; }; done

echo "== 3. container"
if [ ! -s .vista/ubuntu.sif ]; then
  set +u; command -v apptainer >/dev/null || { type module >/dev/null 2>&1 || . /etc/profile; module load tacc-apptainer; }; set -u
  export APPTAINER_CACHEDIR=$scratch/apptainer-cache APPTAINER_TMPDIR=${TMPDIR:-/tmp}
  mkdir -p "$APPTAINER_CACHEDIR"
  apptainer pull --arch arm64 .vista/part.sif docker://buildpack-deps:24.04-scm    # Ubuntu 24.04 with git and curl
  mv .vista/part.sif .vista/ubuntu.sif
fi
run() { bash "$here/vista/run.sh" "$@"; }
run bash -c 'ldd --version | head -1; test -d /Users/pranavbelligundu/Documents/GitHub/krillion-bot/.git' \
  || { echo "the container does not start, or does not see the project"; exit 1; }

echo "== 4. packages"
[ -x .vista/bin/uv ] || run bash -c "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='$root/.vista/bin' UV_NO_MODIFY_PATH=1 sh"
[ -x .venv/bin/python ] || run uv venv --python 3.12 --managed-python .venv
run uv pip install --python .venv/bin/python -r "$here/vista/requirements.txt"
run uv pip install --python .venv/bin/python --no-deps -e "$root"

echo "== 5. Qwen2.5 7B, 4-bit: the same files as on the Mac"
model=mlx-community/Qwen2.5-7B-Instruct-4bit
sha=c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed
run hf download "$model" --revision "$sha"
mkdir -p "$scratch/hf/hub/models--${model/\//--}/refs"
printf %s "$sha" > "$scratch/hf/hub/models--${model/\//--}/refs/main"

for link in adapters data/raw data/sft; do [ -e "$here/$link" ] || ln -s "$root/$link" "$here/$link"; done
echo "SETUP OK. Next: bash vista/check.sh"
