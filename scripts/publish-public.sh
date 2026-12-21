#!/bin/sh
# Publish this repository's committed public paths to the public repo, as one new commit.
# `mem release export` copies only release.PUBLIC_PATHS and runs the public-clean test first, so nothing
# outside them (working papers, data, personal files) can reach the public repo.
# Usage: scripts/publish-public.sh "commit message" [--push]   (without --push it only shows the diff)
set -eu
msg=${1:?usage: scripts/publish-public.sh "commit message" [--push]}
push=${2:-}
repo=${MEM_PUBLIC_REPO:-https://github.com/wildthingz/mem-memory.git}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

uv run mem release export "$tmp/export"
git clone -q "$repo" "$tmp/public"
rsync -a --delete --exclude .git --exclude .tmp "$tmp/export/" "$tmp/public/"
cd "$tmp/public"
git add -A
if git diff --cached --quiet; then echo "public repo already matches"; exit 0; fi
git diff --cached --stat
# Commit as the public repo's own author, never the machine's global git identity.
git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" commit -q -m "$msg"
if [ "$push" = --push ]; then git push -q origin HEAD && echo "pushed to $repo"
else echo "dry run: nothing pushed; rerun with --push to publish"; fi
