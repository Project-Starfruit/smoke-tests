import json

import pytest

from smoke_tests import quick_set as Q


def test_uncalibrated_judge_disagreement_and_unanimous_fail_never_veto():
    assert Q.vote_status([True] * 3) == "PASS"
    assert Q.vote_status([False, True, False]) == "UNSTABLE"
    assert Q.vote_status([False] * 3) == "REVIEW"
    report = {"pytest_exit": 0, "checks": {"rg-1": {"code": {"text_rule": True}, "judge": {
        "expect": {"status": "REVIEW"}, "other": {"status": "UNSTABLE"}}}}}
    assert Q.verdict(report) == {
        "status": "PASS", "hard_failures": [], "judge_review": ["rg-1/expect"], "judge_unstable": ["rg-1/other"],
        "incomplete_checks": [], "legacy_review": [],
    }


def test_code_fail_is_a_veto_even_with_a_pending_or_unavailable_check():
    report = {"pytest_exit": 0, "checks": {"rg-1": {"code": {"text_rule": False}}, "rg-2": {"status": "PENDING"}}}
    assert Q.verdict(report)["status"] == "FAIL"
    report["checks"]["rg-1"]["code"]["text_rule"] = True
    assert Q.verdict(report)["status"] == "INCOMPLETE"


def test_legacy_single_sample_hit_is_review_only(monkeypatch):
    case = {"case_id": "legacy", "issue_key": "test", "title": "name", "child_turns": ["Hi"],
            "assertions": [{"type": "self_name_violated", "scope": "all"}]}
    monkeypatch.setattr("loop.verify.replay", lambda *a, **kw: [{"child": "Hi", "agent": "My name is Bob."}])
    result = Q.legacy_case(case, None)
    assert result["assertions_evaluated"] == 1
    assert result["assertions_failed"] == 1
    verdict = Q.verdict({"pytest_exit": 0, "checks": {"legacy": result}})
    assert verdict["status"] == "PASS"
    assert verdict["legacy_review"] == ["legacy"]


def test_opener_renders_the_default_route_with_metered_text_generation(monkeypatch):
    from brain_v2.arms.fish.arm import DEFAULT_LLM

    def opener(route, *args, make_arm, **kwargs):
        assert route == DEFAULT_LLM
        arm = make_arm(route)
        assert arm.capabilities.content_arm == "fish-deepseek"
        assert arm._client is not None
        return "Hi Ava!", ""

    monkeypatch.setattr("eval.sandbox.texteval.opener_check.opener", opener)
    assert all(Q.opener_case(0, None)["code"].values())


def test_budget_releases_only_confirmed_charges(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "MAX_USD", 0.01)
    budget = Q.Budget(tmp_path / "budget.json")
    messages = [{"role": "user", "content": "hi"}]
    hold = budget.reserve(Q.TEXT_MODEL, messages, 160)
    budget.settle(hold, {"cost": 0.0002})
    unsettled = budget.reserve(Q.TEXT_MODEL, messages, 160)
    with pytest.raises(RuntimeError, match="provider cost missing"):
        budget.settle(unsettled, {})
    with pytest.raises(RuntimeError, match="spend ceiling"):
        budget.reserve(Q.TEXT_MODEL, messages, 10_000)
    data = json.loads(budget.out.read_text())
    assert data["unsettled_requests"] == 1
    assert data["usd"] == 0.0002
    assert data["unsettled_usd_ceiling"] > 0


def test_voice_requires_token_and_key_before_any_network(monkeypatch):
    monkeypatch.delenv("SMOKE_TOKEN", raising=False)
    monkeypatch.delenv("SMOKE_KEY", raising=False)
    assert Q.voice() == {"status": "SKIPPED", "reason": "SMOKE_TOKEN missing", "stg_version": None}
    monkeypatch.setenv("SMOKE_TOKEN", "fixture-token")
    assert Q.voice() == {"status": "NOT_RUN", "reason": "SMOKE_KEY required", "stg_version": None}


def test_voice_records_websocket_revision_not_probe_revision(monkeypatch):
    import httpx
    from types import SimpleNamespace

    monkeypatch.setenv("SMOKE_TOKEN", "fixture-token")
    monkeypatch.setenv("SMOKE_KEY", "fixture-key")
    monkeypatch.setenv("SMOKE_STG_URL", "wss://stg.example.invalid/session")
    monkeypatch.setenv("SMOKE_PERSON", "test-person")
    health = {"env": "staging", "service": "brain-v2", "revision": "probe-rev"}
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: health))
    monkeypatch.setattr(Q.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"session": {"ready": {
            "server_info": {"env": "staging", "revision": "actual-rev"}}}})))
    result = Q.voice()
    assert result["status"] == "PASS"
    assert result["stg_version"]["revision"] == "actual-rev"
    assert result["health_version"]["revision"] == "probe-rev"
