"""Run the local no-regression quick set; see MATRIX.md for scope and exit codes."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Lock
from time import monotonic
from types import SimpleNamespace
from urllib.parse import urlsplit

from smoke_tests import BRAIN, ROOT
from brain_v2.arms.fish.arm import DEFAULT_LLM
from brain_v2.llm import Chat

MAX_SECONDS = 285
MAX_USD = 0.50
TEXT_MODEL = "google/gemini-3.5-flash-lite"
JUDGE_MODEL = "google/gemini-3.8-flash"
PRICES = {TEXT_MODEL: (0.35, 3), JUDGE_MODEL: (2, 12)}
CONTROLS = [
    "tests/test_loop_assertions.py",
    "tests/test_loop_regression_runner.py",
    "tests/test_failures_intake_triage_regress_tin437.py",
    "tests/test_texteval.py",
    "tests/test_texteval_session.py::test_scenarios_are_well_formed",
    "tests/test_texteval_session.py::test_no_controller_is_na",
    "tests/test_texteval_session.py::test_fake_controller_passes_every_scenario",
    "tests/test_texteval_session.py::test_violations",
    "tests/test_texteval_session.py::test_policy_comes_from_the_session_event",
    "tests/test_sandbox_sparky_2026_11_18.py::test_every_pass_fail_item_has_a_current_rule_or_is_judged",
    "tests/test_sandbox_sparky_2026_11_18.py::test_s05_rule_catches_the_baseline_failure",
    "tests/test_brain_v2_stretch_tin390.py",
    "tests/test_brain_v2_natural_opening_tin464.py",
    "tests/test_brain_v2_opening_no_embellish_tiny229.py",
    "tests/test_pii_rules_golden.py",
]


def write_report(out, report):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


class Budget:
    def __init__(self, out):
        self.out = out
        self.lock = Lock()
        self.actual = self.held = 0.0
        self.calls = self.unsettled = 0

    def reserve(self, model, messages, max_tokens):
        pin, pout = PRICES[model]
        size = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
        ceiling = ((size + 1024) * pin + max_tokens * pout) / 1_000_000
        with self.lock:
            if self.actual + self.held + ceiling > MAX_USD:
                raise RuntimeError("quick-set spend ceiling reached")
            self.held += ceiling
            self.calls += 1
            self.unsettled += 1
            self.save()
        return ceiling

    def settle(self, ceiling, usage):
        if usage.get("cost") is None:
            raise RuntimeError("provider cost missing")
        cost = float(usage["cost"])
        with self.lock:
            self.actual += cost
            self.held -= ceiling
            self.unsettled -= 1
            self.save()
        if not 0 <= cost <= ceiling:
            raise RuntimeError("unexpected provider charge")

    def save(self):
        write_report(self.out, {"usd": round(self.actual, 8), "unsettled_usd_ceiling": round(self.held, 8),
                                "requests": self.calls, "unsettled_requests": self.unsettled})


class BudgetChat(Chat):
    def __init__(self, model, budget, temperature=0.0):
        super().__init__(model, temperature=temperature, timeout=16, retries=0)
        self.budget = budget

    def _kw(self, messages, max_tokens, json_mode, stream):
        kw = super()._kw(messages, max_tokens, json_mode, stream)
        pin, pout = PRICES[self.model]
        kw["extra_body"]["provider"] = {"allow_fallbacks": False, "require_parameters": True,
                                       "max_price": {"prompt": pin, "completion": pout, "request": 0}}
        return kw

    def complete(self, messages, *, max_tokens=160):
        ceiling = self.budget.reserve(self.model, messages, max_tokens)
        reply = super().complete(messages, max_tokens=max_tokens)
        self.budget.settle(ceiling, reply.usage)
        return reply


def vote_status(votes):
    return "PASS" if all(votes) else "REVIEW" if not any(votes) else "UNSTABLE"


def replay_case(case, budget):
    from eval.sandbox.failures import regress
    from eval.sandbox.texteval.candidates import code_verdicts
    from eval.sandbox.texteval.judge import Judge

    runner = regress.Runner(fake=True, max_usd=MAX_USD)
    chat = BudgetChat(TEXT_MODEL, budget, temperature=0.6)
    runner.mouth = lambda messages: chat.complete(messages).text
    cp, text = runner.replay(case)
    if not text:
        return {"code": {"has_reply": False}, "judge": {}}
    code = code_verdicts(cp, text, runner.rules)
    judge = Judge(JUDGE_MODEL)
    judge.chat = BudgetChat(JUDGE_MODEL, budget)
    votes = {}
    result = {"code": code, "candidate": text}
    try:
        for _ in range(3):
            judge.cache.clear()
            for rule in cp["checks"]:
                if runner.rules[rule]["check"] == "judge":
                    votes.setdefault(rule, []).append(judge.rule(cp, text, rule))
            votes.setdefault("expect", []).append(regress.expect_ok(judge, cp, text, case["expect"]))
    except Exception as exc:
        result["error"] = type(exc).__name__
    result["judge"] = {key: {"votes": v, "status": vote_status(v) if len(v) == 3 else "INCOMPLETE"}
                       for key, v in votes.items()}
    return result


def legacy_case(case, budget):
    from loop.regression.run import CaseResult, _score
    from loop.verify import replay

    chat = BudgetChat(TEXT_MODEL, budget)

    class Mouth:
        def complete(self, messages, max_tokens=512):
            return chat.complete(messages, max_tokens=max_tokens).text

    setup = case.get("setup") or {}
    turns = (setup.get("preamble") or []) + case["child_turns"]
    transcript = replay(turns, Mouth(), emotion=setup.get("emotion", "neutral"))
    result = CaseResult(case_id=case["case_id"], issue_key=case["issue_key"], title=case["title"])
    _score(case, [transcript], result)
    if not result.evaluated_turns:
        return {"error": "NoAssertionsEvaluated"}
    return {"assertions_evaluated": result.evaluated_turns, "assertions_failed": result.failing_turns,
            "observation": "REVIEW" if result.failing_turns else "NO_HIT"}


def opener_case(hl, budget):
    from brain_v2.arms.fish.arm import EMPTY_REPLY, FishArm
    from eval.sandbox.texteval.opener_check import NAMES, language, opener

    chat = BudgetChat(TEXT_MODEL, budget)

    class Client:
        async def create(self, *, messages, max_tokens, **kwargs):
            reply = await asyncio.to_thread(chat.complete, messages, max_tokens=max_tokens)

            async def chunks():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=reply.text))])

            return chunks()

    client = SimpleNamespace(chat=SimpleNamespace(completions=Client()))
    text, _ = opener(DEFAULT_LLM, hl, NAMES[hl], natural=False, zh_memory=True, interests=False,
                     make_arm=lambda route: FishArm(route, client=client))
    stats = language(text or "")
    return {"language": stats, "candidate": text, "code": {"has_reply": bool(text and text != EMPTY_REPLY),
                                        "starts_in_english": not stats["starts_chinese"] and stats["english_words"] > 0,
                                        "not_mostly_chinese": not stats["mostly_chinese"]}}


def online(out, report):
    from loop.regression.run import load_cases
    from eval.sandbox.failures import regress
    from eval.sandbox.keyloader import load_secrets, use_sandbox_openrouter

    key = "OPENROUTER_SANDBOX_API_KEY"
    status = load_secrets(names=(key,))[key]
    if status not in {"present", "loaded"}:
        report["online_error"] = f"{key}: {status}"
        return
    use_sandbox_openrouter()
    budget = Budget(out.with_name("budget.json"))
    cases = regress.load_cases()
    legacy = load_cases(smoke=True)
    report["live_only_cases"] = [c["id"] for c in cases if c["runner"] == "live"]
    jobs = [(f"HL{hl}", opener_case, hl) for hl in range(4)]
    jobs += [(c["id"], replay_case, c) for c in cases if c["runner"] == "text"]
    jobs += [(c["case_id"], legacy_case, c) for c in legacy]
    if not cases or not legacy:
        report["online_error"] = "regression assets missing"
        return
    report["checks"] = {key: {"status": "PENDING"} for key, _, _ in jobs}
    write_report(out, report)
    with ThreadPoolExecutor(max_workers=6) as pool:
        work = {pool.submit(fn, arg, budget): key for key, fn, arg in jobs}
        for task in as_completed(work):
            try:
                result = task.result()
            except Exception as exc:
                result = {"error": type(exc).__name__}
            report["checks"][work[task]] = result
            write_report(out, report)


def core(out):
    from brain_v2.service.info import prompt_version

    started = monotonic()
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=BRAIN).strip(),
        "prompt_version": prompt_version(),
        "text_model": TEXT_MODEL, "judge_model": JUDGE_MODEL, "opener_render_route": DEFAULT_LLM,
    }
    write_report(out, report)
    with out.with_name("pytest.log").open("w", encoding="utf-8") as log:
        report["pytest_exit"] = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *CONTROLS],
            stdout=log, stderr=subprocess.STDOUT, check=False, cwd=BRAIN,
        ).returncode
    write_report(out, report)
    if report["pytest_exit"] == 0:
        online(out, report)
    budget = out.with_name("budget.json")
    report["cost"] = json.loads(budget.read_text()) if budget.exists() else {"usd": 0, "requests": 0}
    report["seconds"] = round(monotonic() - started, 2)
    write_report(out, report)


def voice():
    if not os.environ.get("SMOKE_TOKEN", "").strip():
        return {"status": "SKIPPED", "reason": "SMOKE_TOKEN missing", "stg_version": None}
    if not os.environ.get("SMOKE_KEY", "").strip():
        return {"status": "NOT_RUN", "reason": "SMOKE_KEY required", "stg_version": None}
    url, person = os.environ.get("SMOKE_STG_URL", ""), os.environ.get("SMOKE_PERSON", "").strip()
    parsed = urlsplit(url)
    if parsed.scheme != "wss" or not parsed.hostname or parsed.path != "/session" or (
            parsed.username or parsed.password or parsed.query or parsed.fragment or not person):
        return {"status": "NOT_RUN", "reason": "Set SMOKE_STG_URL and SMOKE_PERSON", "stg_version": None}

    import httpx
    from smoke_tests.smoke import http_base
    version = None
    try:
        response = httpx.get(http_base(url) + "/health", timeout=6)
        response.raise_for_status()
        health = response.json()
        if health.get("env") != "staging" or health.get("service") != "brain-v2" or not health.get("revision"):
            return {"status": "NOT_RUN", "reason": "Not a versioned brain-v2 staging service", "stg_version": None}
        fields = ("revision", "commit", "prompt_version")
        version = {k: health.get(k) for k in fields}
        run = subprocess.run([sys.executable, "-m", "smoke_tests.smoke", "--url", url, "--person", person],
                             capture_output=True, text=True, timeout=150, check=False, cwd=ROOT)
        data = json.loads(run.stdout)
        info = data.get("session", {}).get("ready", {}).get("server_info") or {}
        observed = {k: info.get(k) for k in fields} if info else None
        return {"status": "PASS" if run.returncode == 0 and info.get("revision") and info.get("env") == "staging" else "FAIL",
                "stg_version": observed, "health_version": version, "checks": data.get("checks", {})}
    except Exception as exc:
        return {"status": "ERROR", "reason": type(exc).__name__, "stg_version": None, "health_version": version}


def verdict(report):
    checks = report.get("checks", {})
    hard = [f"{name}/{rule}" for name, result in checks.items() for rule, ok in result.get("code", {}).items()
            if ok is False]
    judges = {status: [f"{name}/{rule}" for name, result in checks.items() for rule, vote in
                       result.get("judge", {}).items() if vote["status"] == status] for status in ("REVIEW", "UNSTABLE")}
    if report.get("pytest_exit") not in (None, 0):
        hard.append("pytest (see pytest.log)")
    errors = [name for name, result in checks.items() if result.get("error") or result.get("status") == "PENDING"]
    missing = (report.get("worker_error") or report.get("online_error") or not checks or errors
               or report.get("cost", {}).get("unsettled_requests"))
    state = "FAIL" if hard else "INCOMPLETE" if missing else "PASS"
    return {"status": state, "hard_failures": sorted(hard), "judge_review": sorted(judges["REVIEW"]),
            "judge_unstable": sorted(judges["UNSTABLE"]), "incomplete_checks": sorted(errors),
            "legacy_review": sorted(name for name, result in checks.items() if result.get("observation") == "REVIEW")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="new directory for the report (default: outputs/quick-set-*)")
    ap.add_argument("--with-voice-smoke", action="store_true")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        core(args.worker)
        return 0
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        folder = args.out.resolve()
    else:
        Path("outputs").mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="quick-set-", dir="outputs")).resolve()
    out = folder / "report.json"
    started = monotonic()
    error = None
    with (folder / "worker.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, "-m", __spec__.name, "--worker", str(out)], stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT) as run:
            try:
                if run.wait(timeout=MAX_SECONDS):
                    error = f"worker exit {run.returncode}; see worker.log"
            except subprocess.TimeoutExpired:
                os.killpg(run.pid, signal.SIGKILL)
                error = f"quick set exceeded {MAX_SECONDS}s"
    report = json.loads(out.read_text()) if out.exists() else {}
    budget = folder / "budget.json"
    if budget.exists():
        report["cost"] = json.loads(budget.read_text())
    if error:
        report["worker_error"] = error
    report.update(verdict(report), seconds=round(monotonic() - started, 2))
    report["voice"] = voice() if args.with_voice_smoke else {
        "status": "SKIPPED", "reason": "voice is opt-in", "stg_version": None}
    write_report(out, report)
    print(json.dumps({k: report.get(k) for k in (
        "status", "commit", "seconds", "cost", "hard_failures", "judge_review", "judge_unstable",
        "legacy_review", "worker_error", "online_error", "incomplete_checks", "voice")}, ensure_ascii=False, indent=2))
    print(out)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
