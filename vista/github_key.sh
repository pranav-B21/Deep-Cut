#!/bin/bash
# Run once on Vista: make a key that opens only this GitHub repo, and point git at it. Safe to run again.
#   cd $WORK/krillion-bot/.worktrees/vista && bash vista/github_key.sh
# It prints the public half for you to add on GitHub. The private half stays in ~/.ssh on Vista.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "run this on Vista, not on the Mac"; exit 1; }
repo=pranav-B21/Deep-Cut
key=$HOME/.ssh/deep_cut_github
mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
[ -f "$key" ] || ssh-keygen -q -t ed25519 -N "" -C "deep-cut on Vista" -f "$key"
git config core.sshCommand "ssh -i '$key' -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
git remote set-url origin "git@github.com:$repo.git"
[ -n "$(git config user.name)" ] || git config user.name "Pranav Belligundu"
[ -n "$(git config user.email)" ] || git config user.email "68562497+pranav-B21@users.noreply.github.com"
if git ls-remote --exit-code origin main >/dev/null 2>&1; then
  git push --dry-run --quiet origin HEAD:refs/heads/vista-key-test && echo "KEY OK: Vista can read and push to $repo" && exit 0
  echo "GitHub knows this key, but it cannot push. Add it again with 'Allow write access' ticked."; exit 1
fi
echo "1. Open https://github.com/$repo/settings/keys/new"
echo "2. Paste the next line as the key, tick 'Allow write access', and add it:"
cat "$key.pub"
echo "3. Run this script again. It should print KEY OK."
