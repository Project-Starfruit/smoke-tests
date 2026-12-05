#!/usr/bin/env bash
# Pin brain/ to an agent-gz-version commit: scripts/bump-brain.sh <sha>. Commit the result as its own change.
set -euo pipefail
cd "$(dirname "$0")/.."
SHA=${1:?usage: scripts/bump-brain.sh <agent-gz-version sha>}
git -C brain fetch -q origin
git -C brain checkout -q "$SHA"
git add brain
echo "brain pinned to $(git -C brain rev-parse HEAD)"
