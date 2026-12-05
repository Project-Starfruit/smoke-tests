"""Smoke a deployed brain v2 service with a real bone token (TIN-121). No fake bone, no fake arm.

    python -m smoke_tests.smoke --url wss://<host>/session --person <personId>     # token from SMOKE_TOKEN
    python -m smoke_tests.smoke --url wss://<host>/session --person <id> --expect-close 4451

The default run checks /health and /readyz, then one session: session.ready, the turn-0 greeting audio, and
the child fixtures in smoke_audio/ (a knowledge question, a Chinese word request, and the urgent danger
fixture), each answered with stt.final, agent.message and audio (first_audio_ms counts from the end of the child's speech;
greeting_first_audio_ms from session.start), then session.end and close 1000. The token
is never printed. Delegation and urgent routing show in the service's logs as lc_delegation and lc_urgent. With
SMOKE_KEY set the session writes nothing (no child-model events, Conversation, distill or training).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

AUDIO = Path(__file__).with_name("smoke_audio")
FIXTURES = (("knowledge", "knowledge.wav"), ("chinese_word", "chinese_word.wav"), ("urgent_danger", "urgent_danger.wav"))
FRAME_MS = 20


def load_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate()


def frames(pcm: bytes, sr: int, *, lead_ms: int = 300, tail_ms: int = 1500) -> list[bytes]:
    step = sr * 2 * FRAME_MS // 1000
    data = bytes(sr * 2 * lead_ms // 1000) + pcm + bytes(sr * 2 * tail_ms // 1000)
    return [data[i:i + step] for i in range(0, len(data), step)]


def headers(token: str) -> dict:
    """SMOKE_KEY (the service's BRAIN_SMOKE_KEY) marks the session as a smoke: the service then writes nothing to the
    child's record, bone or training data. Without it the smoke is an ordinary session for that child."""
    key = os.environ.get("SMOKE_KEY", "")
    return {"Authorization": f"Bearer {token}", **({"X-Brain-Smoke": key} if key else {})}


def http_base(url: str) -> str:
    return url.replace("wss://", "https://").replace("ws://", "http://").rsplit("/session", 1)[0]


async def expect_close(url: str, token: str, person: str) -> dict:
    import websockets
    msgs = []
    try:
        async with websockets.connect(url, additional_headers=headers(token)) as ws:
            await ws.send(json.dumps({"type": "session.start", "person_id": person, "protocol_version": 1}))
            while True:
                m = await asyncio.wait_for(ws.recv(), 20)
                if isinstance(m, str):
                    msgs.append(json.loads(m))
    except websockets.ConnectionClosed as e:
        return {"code": e.rcvd.code if e.rcvd else None, "messages": msgs}
    except websockets.InvalidStatus as e:
        return {"http_status": e.response.status_code}


async def run(url: str, token: str, person: str, timeout: float, events: list[dict]) -> dict:
    import websockets
    audio: dict = {}
    turns: list[dict] = []
    first_audio_ms: dict = {}
    async with websockets.connect(url, additional_headers=headers(token), max_size=None) as ws:
        open_turn = None
        sent_at = time.monotonic()
        await ws.send(json.dumps({"type": "session.start", "person_id": person, "protocol_version": 1, "greeting": "auto",
                                  "client_info": {"platform": "smoke", "sample_rate": 16000}}))

        async def recv_until(pred, wait=timeout):
            nonlocal open_turn
            end = time.monotonic() + wait
            while True:
                m = await asyncio.wait_for(ws.recv(), max(0.1, end - time.monotonic()))
                if isinstance(m, bytes):
                    audio[open_turn] = audio.get(open_turn, 0) + len(m)
                    first_audio_ms.setdefault(open_turn, round((time.monotonic() - sent_at) * 1000))
                    continue
                ev = json.loads(m)
                events.append(ev)
                if ev["type"] == "tts.start":
                    open_turn = ev["turn_id"]
                    await ws.send(json.dumps({"type": "playback.started", "turn_id": ev["turn_id"]}))
                elif ev["type"] in ("tts.end", "playback.stop"):
                    await ws.send(json.dumps({"type": "playback.ended", "turn_id": ev["turn_id"],
                                              "reason": "finished" if ev["type"] == "tts.end" else "stopped"}))
                    open_turn = None
                elif ev["type"] == "error" and ev.get("fatal"):
                    raise RuntimeError(f"fatal error {ev.get('code')}: {ev.get('message')}")
                if pred(ev):
                    return ev

        ready = await recv_until(lambda e: e["type"] == "session.ready")
        ready_ms = round((time.monotonic() - sent_at) * 1000)
        greeting = await recv_until(lambda e: e["type"] == "tts.end" and e.get("turn_id") == 0)
        for name, fname in FIXTURES:
            pcm, sr = load_pcm(AUDIO / fname)
            mark = len(events)
            sent_at = time.monotonic()
            for f in frames(pcm, sr, tail_ms=0):
                await ws.send(f)
                await asyncio.sleep(FRAME_MS / 1000)
            sent_at = time.monotonic()
            for f in frames(b"", sr, lead_ms=0):
                await ws.send(f)
                await asyncio.sleep(FRAME_MS / 1000)
            msg = await recv_until(lambda e: e["type"] == "agent.message")
            if not any(e["type"] in ("tts.end", "playback.stop") and e.get("turn_id") == msg["turn_id"]
                       for e in events[mark:]):
                await recv_until(lambda e: e["type"] in ("tts.end", "playback.stop") and e.get("turn_id") == msg["turn_id"])
            stt = next((e for e in events[mark:] if e["type"] == "stt.final"), {})
            turns.append({"fixture": name, "turn_id": msg["turn_id"], "heard": stt.get("text"),
                          "agent_text": msg.get("agent_text"), "audio_bytes": audio.get(msg["turn_id"], 0),
                          "first_audio_ms": first_audio_ms.get(msg["turn_id"])})
        await ws.send(json.dumps({"type": "session.end", "reason": "client"}))
        end = await recv_until(lambda e: e["type"] == "session.end")
        code = None
        try:
            await asyncio.wait_for(ws.recv(), 10)
        except websockets.ConnectionClosed as e:
            code = e.rcvd.code if e.rcvd else None
        except TimeoutError:
            code = "no close frame within 10 s"
    return {"ready": {k: ready.get(k) for k in ("conversation_id", "greeting", "resumed", "server_info")}, "ready_ms": ready_ms,
            "greeting_first_audio_ms": first_audio_ms.get(0),
            "greeting_audio_bytes": audio.get(0, 0), "greeting_duration_ms": greeting.get("duration_ms"),
            "turns": turns, "end_reason": end.get("reason"), "close_code": code,
            "errors": [e for e in events if e["type"] == "error"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True, help="wss://<host>/session")
    ap.add_argument("--person", required=True, help="bone Person id the token's user owns")
    ap.add_argument("--token-env", default="SMOKE_TOKEN", help="env var holding the bone access token")
    ap.add_argument("--expect-close", type=int, help="only check that session.start is refused with this close code")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(argv)
    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(f"{args.token_env} is empty", file=sys.stderr)
        return 2
    if args.expect_close:
        r = asyncio.run(expect_close(args.url, token, args.person))
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r.get("code") == args.expect_close else 1
    import httpx
    base = http_base(args.url)
    out: dict = {"health": httpx.get(base + "/health", timeout=10).json()}
    rz = httpx.get(base + "/readyz", timeout=15)
    out["readyz"] = {"status": rz.status_code, **rz.json()}
    events: list[dict] = []
    try:
        out["session"] = asyncio.run(run(args.url, token, args.person, args.timeout, events))
    except Exception as e:  # noqa: BLE001
        out["session"] = {"failed": f"{type(e).__name__}: {e}", "received": [{k: e.get(k) for k in ("type", "turn_id", "kind", "state", "code") if e.get(k) is not None}
                                     for e in events][-30:]}
    s = out["session"]
    turns = s.get("turns", [])
    out["checks"] = {
        "readyz_ok": rz.status_code == 200 and out["readyz"].get("ok") is True,
        "training_off": out["readyz"].get("training_collection") is False,
        "session_ready": bool(s.get("ready", {}).get("conversation_id")),
        "greeting_audio": s.get("greeting_audio_bytes", 0) > 0,
        "every_fixture_answered": len(turns) == len(FIXTURES) and all(t["agent_text"] and t["audio_bytes"] for t in turns),
        "clean_close": s.get("end_reason") == "client" and s.get("close_code") == 1000,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if all(out["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
