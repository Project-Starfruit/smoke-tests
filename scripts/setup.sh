#!/usr/bin/env bash
# Check out the pinned brain and install its dependencies into .venv (same set as agent-gz-version's own Setup).
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init brain
[ -x .venv/bin/python ] || python3 -m venv .venv
B=brain/v1.0
H=$(cat $B/pyproject.toml $B/voice_service/requirements.txt | sha256sum | cut -d' ' -f1)
[ "$(cat .venv/capy-stamp 2>/dev/null)" = "$H" ] && exit 0
R=$(mktemp)
python3 -c 'import tomllib,sys; d=tomllib.load(open(sys.argv[1],"rb"))["project"]["optional-dependencies"]; print("\n".join(d["dev"]+d["llm"]+d["demo"]))' $B/pyproject.toml > "$R"
printf 'pyyaml\nwebsocket-client\nwebsockets\nhttpx\n' >> "$R"
.venv/bin/pip install -q -r "$R" -r $B/voice_service/requirements.txt
rm -f "$R"
echo "$H" > .venv/capy-stamp
