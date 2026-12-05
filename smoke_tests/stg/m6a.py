"""stg check of M6A's proactive openings (TIN-440) on one stg-brain@ child, Real-Live like the app.

    .venv/bin/python -m smoke_tests.stg.m6a --out ~/.capy/work/m6a/stg --child Seven --plan topic
    .venv/bin/python -m smoke_tests.stg.m6a --out ~/.capy/work/m6a/stg --child Seven --plan scenes

topic:  two visits that mention a trip to the zoo, wait for the dream (a new dream_head in the child's GCS log), then a
        visit that only says hi: entry 2, the opening picks up the confirmed open topic.
scenes: the fake trigger for entry 1 (Backend stores the preference, nothing schedules it yet): a scene with no parent
        preference (a normal opening), then an all-day preference written the way the app will (PATCH config.proactive),
        morning_hello from the window, bedtime_story from a notification, the same bedtime_story again (capped: a
        normal opening), and the preference cleared again. Needs BRAIN_SCENES=1 on voice-stg.
Writes <out>/<plan>.json and .md with each greeting and turn.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from .spot import BONE, URL, login, session

ALL_DAY = {"tz": "America/Los_Angeles", "scenes": [
    {"id": i, "enabled": True, "start": "00:00", "end": "23:59", "days": [0, 1, 2, 3, 4, 5, 6], "notify": False}
    for i in ("bedtime_story", "morning_hello")]}
BUCKET, PROJECT = "starfruit-bone-stg-brain-child-model", "starfruit-bone-stg"
ZOO = [["Hi Teeny!", "Tomorrow I am going to the zoo with my grandma!", "I want to see the giraffes!", "Bye Teeny!"],
       ["Hi Teeny!", "Guess what, tomorrow I go to the zoo with grandma!", "Bye bye!"]]
PLANS = {
    "topic": [(None, ZOO[0]), (None, ZOO[1]), ("dream", []), (None, ["Hi Teeny!"])],
    "scenes": [("prefs_off", []),
               ({"id": "bedtime_story", "trigger": "window"}, ["Hi Teeny!"]),
               ("prefs_on", []),
               ({"id": "morning_hello", "trigger": "window"}, ["Good morning Teeny!"]),
               ({"id": "bedtime_story", "trigger": "notification"}, ["Okay!", "A story about a giraffe please."]),
               ({"id": "bedtime_story", "trigger": "notification"}, ["Hi Teeny!"])],
}


def transcribe(pcm: bytes, rate: int) -> str:
    """The opening as heard: voice-stg sends the greeting as audio only (no agent.message for turn 0)."""
    if not pcm:
        return ""
    import io
    import wave
    from openai import OpenAI
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    buf.seek(0)
    buf.name = "greeting.wav"
    return OpenAI().audio.transcriptions.create(model="gpt-4o-mini-transcribe", file=buf).text.strip()


def dream_heads(pid: str) -> int:
    from google.cloud import storage
    blob = storage.Client(project=PROJECT).bucket(BUCKET).blob(f"child-model/{pid}.events.jsonl")
    return sum('"dream_head"' in x for x in blob.download_as_text().splitlines()) if blob.exists() else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--child", default="Seven")
    ap.add_argument("--plan", choices=sorted(PLANS), required=True)
    a = ap.parse_args(argv)
    import httpx
    from .keyloader import load_secrets
    load_secrets()
    token = login()
    kids = {p["name"].split()[-1]: p["id"] for p in httpx.get(f"{BONE}/persons", timeout=20,
                                                             headers={"authorization": f"Bearer {token}"}).json()}
    pid = kids[a.child]
    health = httpx.get(URL.replace("wss://", "https://").rsplit("/session", 1)[0] + "/health", timeout=10).json()
    out = {"health": {k: health.get(k) for k in ("revision", "commit", "prompt_version")}, "child": a.child,
           "visits": []}
    heads = dream_heads(pid)

    def prefs(value):
        r = httpx.patch(f"{BONE}/persons/{pid}", json={"config": {"proactive": value}}, timeout=20,
                        headers={"authorization": f"Bearer {token}"})
        r.raise_for_status()
        out["visits"].append({"prefs": "all-day on" if value else "none"})
    try:
        run(a, out, pid, token, heads, prefs)
    finally:
        if a.plan == "scenes":
            prefs(None)
    write(a, out)
    return 0


def run(a, out, pid, token, heads, prefs) -> None:
    for scene, lines in PLANS[a.plan]:
        if scene in ("prefs_on", "prefs_off"):
            prefs(ALL_DAY if scene == "prefs_on" else None)
            continue
        if scene == "dream":
            end = time.time() + 180
            while dream_heads(pid) <= heads and time.time() < end:
                time.sleep(10)
            out["visits"].append({"dreamed": dream_heads(pid) > heads})
            continue
        r = asyncio.run(session(token, pid, lines, os.path.join(a.out, "tts"), scene=scene))
        pcm, rate = r.pop("greeting_pcm"), r.pop("greeting_rate")
        r["greeting"] = r["greeting"] or transcribe(pcm, rate)
        out["visits"].append({"scene": scene, **r})
        time.sleep(15)


def write(a, out) -> None:
    os.makedirs(a.out, exist_ok=True)
    md = [f"# {a.child} · {a.plan} · {out['health']['revision']} ({out['health']['commit']})", ""]
    for i, v in enumerate(out["visits"], 1):
        if "prefs" in v:
            md += [f"## {i}. parent preference: {v['prefs']}", ""]
            continue
        if "dreamed" in v:
            md += [f"## {i}. dream: {'new version written' if v['dreamed'] else 'none within 3 min'}", ""]
            continue
        md += [f"## {i}. scene: {json.dumps(v['scene']) if v['scene'] else '(none)'}", "",
               f"**Teeny (opening, transcribed):** {v['greeting']}", ""]
        md += [f"- **Child:** {t['child']} (Live heard: {t['heard']})\n  **Teeny:** {t['teeny']}" for t in v["turns"]]
        md += [f"- error: {e}" for e in v["errors"]] + [""]
    with open(os.path.join(a.out, f"{a.plan}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, f"{a.plan}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    raise SystemExit(main())
