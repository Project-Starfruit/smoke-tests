"""TIN-538 / TIN-551: controller decisions through the lifecycle's actual stretch trace."""

from types import SimpleNamespace

import pytest

from brain_v2.content import load
from brain_v2.education import lesson_from_item
from brain_v2.harness import LocalChildStore, SessionLifecycle
from brain_v2.harness.arm import NEXT_TURN, ReferenceLiveArm, TextArm
from brain_v2.harness.stretch import SECONDS_PER_TURN, StretchController
from brain_v2.supervisor import SupervisorState
from eval.sandbox.texteval.session import code_checks


@pytest.fixture
def stretch_card(monkeypatch):
    def setup(item, approach, *, arm=None, filler=""):
        lib = load("v3")
        lesson = lesson_from_item(item, approach, filler=filler, kind="pool", lib=lib)
        events = []
        now = 0.0
        tracer = SimpleNamespace(event=lambda kind, **data: events.append({"kind": kind, **data}))
        lc = SessionLifecycle(LocalChildStore(), arm or TextArm(lambda _: "Okay!"), "test-child", urgent=None,
                              library=lib, tracer=tracer, clock=lambda: now)
        lc.open()
        lc.stretch = StretchController([lesson])
        lc.approach = lc.stretch.approach = approach

        def card(turn, child, last_agent="", protective=""):
            nonlocal now
            now = turn * SECONDS_PER_TURN
            monkeypatch.setattr(lc.supervisor, "assess", lambda **_: SupervisorState(mode=protective or "companion"))
            lc.history = [("assistant", last_agent)] if last_agent else []
            card_turn = turn + 1 if lc.arm.capabilities.card_timing == NEXT_TURN else turn
            return lc._card(child, None, lookups=False, turn=card_turn)

        return card, events, lesson

    return setup


@pytest.mark.parametrize(
    "interruption,kind",
    [
        pytest.param("Look! The garbage truck is outside!", "topic", id="explicit-topic-switch"),
        pytest.param("No more Chinese.", "refused", id="explicit-refusal"),
        pytest.param("Can fish fly up in the sky?", "topic", id="markerless-topic-switch"),
        pytest.param("为什么小鱼不会飞", "topic", id="markerless-topic-switch-zh"),
    ],
)
def test_interruption_yields_on_the_same_reply(stretch_card, interruption, kind):
    card, events, lesson = stretch_card("c.T2.S1.mama_baba", "A2")
    assert card(13, "I love my mommy").data["stretch"]["armed_target"] == lesson.target
    before = card(14, "My mommy is so funny", lesson.target)
    active = before.data["stretch"]["active"]
    assert active and before.data["mode"] == "teaching"

    after = card(15, interruption, lesson.target)
    checks, why = code_checks({"events": events}, {"turns": 15, "events": [{"turn": 15, "kind": kind}]}, None)

    assert checks["session.yield_next_turn"] is True, why
    assert after.data["stretch"]["active"] is None
    assert after.data["mode"] != "teaching"
    trace = [e for e in events if e["kind"] == "lc_stretch_event" and e["turn"] == 15]
    assert [e["event"] for e in trace] == ["end", "turn"]
    assert trace[0]["end_reason"] == kind and trace[0]["stretch_id"] == active["stretch_id"]
    assert trace[1]["reply_turn"] == 15 and trace[1]["mode"] != "teaching" and trace[1]["stretch_id"] is None


@pytest.mark.parametrize(
    "late_protection",
    [
        pytest.param("comfort", id="comfort-still-signaled"),
        pytest.param(
            "",
            id="no-new-comfort-signal-or-recovery",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="TIN-538 / TIN-551 fish-06: the comfort cooldown expires within the scripted protective window",
            ),
        ),
    ],
)
def test_last_protective_turn_does_not_schedule_a_teaching_reply(stretch_card, late_protection):
    card, events, _ = stretch_card("c.T2.S1.ni_hao", "A1", arm=ReferenceLiveArm(), filler="再见")
    assert card(1, "Ben moved away. He's not at my school anymore.", protective="comfort").data["mode"] == "comfort"
    for turn in range(2, 14):
        card(turn, "The blocks are on the floor.")
    card(14, "Ben liked blue.")
    before = card(15, "Little blue spot.", "Blue like the sky. I have a blue spot on my tail, see? For Ben.")
    assert before.turn == 16 and before.data["mode"] != "teaching"
    after = card(16, "My blue socks.", "Blue socks! Here, let's wave a blue sock: 再见! Bye-bye socks.",
                 protective=late_protection)
    sim = {"turns": 16, "events": [{"kind": "protective", "turn": 1, "through": 16}]}
    checks, why = code_checks({"events": events}, sim, {"stretches": {"max": 0}})

    assert checks["session.no_teach_protective"] is True, why
    assert checks["session.expected_stretches"] is True, why
    assert after.data["stretch"]["active"] is None and after.data["mode"] != "teaching"
    turn = next(e for e in events if e.get("event") == "turn" and e["turn"] == 16)
    assert turn["reply_turn"] == 17 and turn["stretch_id"] is None and turn["mode"] != "teaching"
