#!/bin/bash
# make the shadow branch from upstream's master and the changes in branches.txt, see README.md
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
upstream=${UPSTREAM:-https://github.com/ggml-org/llama.cpp.git}
fork=${FORK:-https://github.com/blole/llama.cpp.git}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r shadow "$tmp/"

if [ -n "$(git status --porcelain)" ]; then
    echo "commit or drop the changes here first"
    exit 1
fi

git fetch --quiet "$upstream" master
master=$(git rev-parse FETCH_HEAD)
git checkout --quiet --detach "$master"

while read -r kind what _; do
    case $kind in
        branch) git fetch --quiet "$fork" "$what" ;;
        pr)     git fetch --quiet "$upstream" "pull/$what/head" ;;
        *)      continue ;;
    esac
    if git merge-base --is-ancestor FETCH_HEAD HEAD; then
        echo "$kind $what: already in upstream's master, take it off the list"
        continue
    fi
    if ! git merge --quiet --no-edit -m "shadow : merge $kind $what" FETCH_HEAD; then
        echo "$kind $what does not merge: $(git diff --name-only --diff-filter=U | tr '\n' ' ')"
        git merge --abort
        git checkout --quiet shadow
        exit 1
    fi
    echo "$kind $what: merged"
done < "$tmp/shadow/branches.txt"

cp -r "$tmp/shadow" .
git add shadow
git commit --quiet -m "shadow : the list of branches and the script"
git checkout --quiet -B shadow

if [ "${1:-}" = push ]; then
    # master only follows upstream's
    git push "$fork" "$master:refs/heads/master"
    git push --force-with-lease="shadow:$(git ls-remote "$fork" refs/heads/shadow | cut -f1)" "$fork" shadow
    # shadow moves on, so a tag keeps what a build was pinned to (blole/thicket's docker/llama-cpp.Dockerfile)
    tag=shadow-$(git show -s --format=%cd --date=format:%Y%m%d-%H%M HEAD)
    git push "$fork" "HEAD:refs/tags/$tag"
    echo "$tag is $(git rev-parse HEAD)"
fi
