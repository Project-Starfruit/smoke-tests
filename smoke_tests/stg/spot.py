"""Real-Live spot check of teaching stretches on stg (M2, TIN-390): one scripted session per stg-brain@ child.

    .venv/bin/python -m smoke_tests.stg.spot --out ~/.capy/work/m2/spot [--only Five]

Logs in as the crew's stg test account (STG_BRAIN_TEST_EMAIL / _PASSWORD from starfruit-bone-stg Secret Manager,
never printed), renders each child line with OpenAI TTS (cached), streams it to voice-stg like the app, and writes the
transcript (what Live heard, what Teeny said, first-audio ms) per child. Stretch state is in the service's
lc_stretch_event logs; the transcripts carry the words.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import time
import wave

from smoke_tests.smoke import FRAME_MS, frames, headers

URL = "wss://voice-stg.project-starfruit.com/session"
BONE = "https://api-stg.project-starfruit.com/api"
SCRIPTS = {
    # Three: 3y, English none, Chinese talks -> HL0 / Approach 0
    "Three": ["Hi!", "Doggy!", "Woof woof!", "汪汪!", "Ball!", "Uh-oh!", "Mama!", "More!", "Bye bye!"],
    # Five: 5y, English understands -> HL2 / Approach 2
    "Five": ["Hi Teeny!", "I had an apple for snack. A red apple!", "Apple!", "苹果!", "Banana!",
             "Can we play cars now? My car is really fast!", "Vroom vroom!", "All done!", "How do you say car?",
             "车!", "No, I don't want to.", "Bye Teeny!"],
    # Seven: 7y, English talks -> HL3 / Approach 3
    "Seven": ["Hi Teeny, it's me!", "Teach me a Chinese word!", "Okay!", "猫!", "A cat or a dog? A cat!",
              "I'm a little tired.", "Can you tell me a story about a dragon?", "Then what happened?",
              "How do you say dragon in Chinese?", "龙!", "Bye!"],
}


def tts(text: str, cache: str) -> tuple[bytes, int]:
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
    if not os.path.exists(path):
        from openai import OpenAI
        r = OpenAI().audio.speech.create(model="gpt-4o-mini-tts", voice="coral", input=text, response_format="wav",
                                         instructions="A young child speaking, short and bright.")
        with open(path, "wb") as fh:
            fh.write(r.read())
    with wave.open(path, "rb") as w:
        pcm, sr, ch = w.readframes(w.getnframes()), w.getframerate(), w.getnchannels()
    if ch != 1 or sr != 16000:
        import audioop
        if ch != 1:
            pcm = audioop.tomono(pcm, 2, 0.5, 0.5)
        pcm, _ = audioop.ratecv(pcm, 2, 1, sr, 16000, None)
    return pcm, 16000


def login() -> str:
    import httpx
    from .keyloader import load_secrets
    load_secrets(["STG_BRAIN_TEST_EMAIL", "STG_BRAIN_TEST_PASSWORD"], project="starfruit-bone-stg")
    r = httpx.post(f"{BONE}/auth/login", json={"email": os.environ["STG_BRAIN_TEST_EMAIL"],
                                               "password": os.environ["STG_BRAIN_TEST_PASSWORD"], "type": "WEB"},
                   timeout=20)
    r.raise_for_status()
    d = r.json()
    return d.get("accessToken") or d.get("token") or d["data"]["accessToken"]


async def session(token: str, person: str, lines: list[str], cache: str, timeout: float = 40.0,
                  scene: dict | None = None) -> dict:
    import websockets
    events, turns, audio, first, pcm0 = [], [], {}, {}, bytearray()
    async with websockets.connect(URL, additional_headers=headers(token), max_size=None) as ws:
        sent = time.monotonic()
        open_turn = None
        await ws.send(json.dumps({"type": "session.start", "person_id": person, "protocol_version": 1,
                                  "greeting": "auto", "client_info": {"platform": "spot", "sample_rate": 16000},
                                  **({"scene": scene} if scene else {})}))

        async def until(pred, wait=timeout):
            nonlocal open_turn
            end = time.monotonic() + wait
            while True:
                m = await asyncio.wait_for(ws.recv(), max(0.1, end - time.monotonic()))
                if isinstance(m, bytes):
                    audio[open_turn] = audio.get(open_turn, 0) + len(m)
                    if open_turn == 0:
                        pcm0.extend(m)
                    first.setdefault(open_turn, round((time.monotonic() - sent) * 1000))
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
                if pred(ev):
                    return ev
        await until(lambda e: e["type"] == "session.ready")
        await until(lambda e: e["type"] == "tts.end" and e.get("turn_id") == 0)
        greeting = " ".join(e.get("agent_text", "") for e in events if e["type"] == "agent.message" and e.get("turn_id") == 0)
        for line in lines:
            pcm, sr = tts(line, cache)
            mark = len(events)
            for f in frames(pcm, sr, tail_ms=0):
                await ws.send(f)
                await asyncio.sleep(FRAME_MS / 1000)
            sent = time.monotonic()
            for f in frames(b"", sr, lead_ms=0):
                await ws.send(f)
                await asyncio.sleep(FRAME_MS / 1000)
            try:
                msg = await until(lambda e: e["type"] == "agent.message")
                if not any(e["type"] in ("tts.end", "playback.stop") and e.get("turn_id") == msg["turn_id"]
                           for e in events[mark:]):
                    await until(lambda e: e["type"] in ("tts.end", "playback.stop") and e.get("turn_id") == msg["turn_id"])
            except TimeoutError:
                msg = {"turn_id": None, "agent_text": "(no reply)"}
            stt = next((e for e in events[mark:] if e["type"] == "stt.final"), {})
            turns.append({"child": line, "heard": stt.get("text"), "teeny": msg.get("agent_text"),
                          "first_audio_ms": first.get(msg.get("turn_id"))})
            await asyncio.sleep(0.8)
        await ws.send(json.dumps({"type": "session.end", "reason": "client"}))
        try:
            await until(lambda e: e["type"] == "session.end", 20)
        except TimeoutError:
            pass
    rate = next((e.get("sample_rate") for e in events if e["type"] == "tts.start" and e.get("turn_id") == 0), 24000)
    return {"greeting": greeting, "turns": turns, "errors": [e for e in events if e["type"] == "error"],
            "greeting_pcm": bytes(pcm0), "greeting_rate": rate}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    from .keyloader import load_secrets
    load_secrets()
    import httpx
    token = login()
    kids = {p["name"].split()[-1]: p["id"] for p in httpx.get(f"{BONE}/persons",
                                                             headers={"authorization": f"Bearer {token}"},
                                                             timeout=20).json()}
    os.makedirs(a.out, exist_ok=True)
    health = httpx.get(URL.replace("wss://", "https://").rsplit("/session", 1)[0] + "/health", timeout=10).json()
    out = {"health": {k: health.get(k) for k in ("revision", "commit", "prompt_version")}, "sessions": {}}
    for name, lines in SCRIPTS.items():
        if a.only and name not in a.only.split(","):
            continue
        out["sessions"][name] = asyncio.run(session(token, kids[name], lines, os.path.join(a.out, "tts")))
        md = [f"# {name} · {out['health']['revision']}", "", f"**Teeny (greeting):** {out['sessions'][name]['greeting']}", ""]
        for i, t in enumerate(out["sessions"][name]["turns"], 1):
            md += [f"{i}. **Child:** {t['child']}  (Live heard: {t['heard']})", f"   **Teeny:** {t['teeny']}  "
                   f"({t['first_audio_ms']} ms)"]
        with open(os.path.join(a.out, f"{name}.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "spot.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: len(v["turns"]) for k, v in out["sessions"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
