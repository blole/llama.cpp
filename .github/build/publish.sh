#!/bin/bash
# publish.sh [<suffix>]: ~/out as <commit><suffix>.tar.gz in the release `builds`
set -euo pipefail

export GH_REPO=$GITHUB_REPOSITORY
commit=$(cat ~/out/commit)${1:-}
# never replaced, as thicket pins the checksum, and nvcc doesn't make quite
# the same code of the same source twice
if gh release view builds --json assets --jq '.assets[].name' 2>/dev/null | grep -qx "$commit.tar.gz"; then
  echo "::notice::$commit is there already"
else
  cd ~
  tar -C out -c . | { command -v pigz >/dev/null && pigz || gzip; } >"$commit.tar.gz"
  sha256sum "$commit.tar.gz"
  gh release view builds >/dev/null 2>&1 || gh release create builds --prerelease --latest=false --target master \
    --title "Builds for our cards" --notes "llama.cpp for the GTX 1070 Ti and the Tesla M60, by commit, made by the cuda workflow (blole/thicket#674)."
  gh release upload builds "$commit.tar.gz"
  echo "::notice::published after $SECONDS s"
fi

# what thicket's Renovate follows, so that it never pins one that isn't there
if [ "$WANTED" = master ] && [ -z "${1:-}" ]; then
  gh api --silent --method PATCH "repos/$GH_REPO/git/refs/heads/master-built" -f sha="$commit" -F force=true ||
    gh api --silent "repos/$GH_REPO/git/refs" -f ref=refs/heads/master-built -f sha="$commit"
fi

# an image that was built keeps its programs, so old ones aren't needed
gh release view builds --json assets --jq '.assets[] | select((.createdAt | fromdate) < now - 90 * 86400).name' |
  while read -r old; do gh release delete-asset builds "$old" --yes; done
