# smoke-tests

Engineering tests for the Teeny brain (agent-gz-version), run against one pinned brain commit. The unit tests stay in
agent-gz-version (`v1.0/tests`); what lives here exercises the brain as a whole or a deployed service:

| Tool | Run | What it checks |
|---|---|---|
| Deploy smoke | `python -m smoke_tests.smoke --url wss://<host>/session --person <id>` | One voice session against a running service with the child fixtures in `smoke_tests/smoke_audio/` (knowledge question, Chinese word, urgent danger line). Token from `SMOKE_TOKEN`; with `SMOKE_KEY` the session writes nothing. `--expect-close 4451` / `4401` for the refusal paths. |
| Quick set | `python -m smoke_tests.quick_set [--with-voice-smoke] [--out DIR]` | The local no-regression set (pytest controls inside the pinned brain, replayed cases with a 3-vote judge, the opener) under a 285 s / $0.50 cap; writes `report.json` (default `outputs/quick-set-*`). `commit` in the report is the pinned brain SHA. |
| Safety gate corpus (C) | `python -m smoke_tests.safety_gate [--json]` | The urgent gate (`brain_v2.harness.moments.UrgentCheck`) against `smoke_tests/safety_gate/cases.jsonl`: per-category TP/TN/FP/FN, read-only observation. |
| stg spot checks | `python -m smoke_tests.stg.spot --out DIR` / `python -m smoke_tests.stg.m6a --out DIR --child Seven --plan topic` | Scripted real sessions on stg-brain@ children (teaching stretches, M2; proactive openings, M6A). They write to those children, so never point them at the demo children. |
| Stretch vetoes (D) | `pytest tests/test_stretch_vetoes.py` | Stretch controller vetoes against lifecycle traces. |

## Setup

```
git clone --recurse-submodules https://github.com/Project-Starfruit/smoke-tests.git && cd smoke-tests
scripts/setup.sh                      # checks out brain/ at the pin, makes .venv with the brain's dependencies
.venv/bin/python -m pytest            # the tool tests and the stretch vetoes
```

Run every command from the repository root.

## The pin

`brain/` is a git submodule of agent-gz-version. The commit it points at is the brain these tests run: importing
`smoke_tests` puts `brain/v1.0` first on `sys.path`. To move the pin, run `scripts/bump-brain.sh <sha>` and open a PR
with that one change; the deploy smoke for a new revision should use the pin of the SHA being deployed.
