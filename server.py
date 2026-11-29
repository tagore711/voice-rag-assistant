"""Voice conversation server: browser mic -> Silero VAD -> Whisper -> Claude -> Piper -> browser.

Run:  python server.py        then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from voicebot.config import ROOT, settings
from voicebot.docs import ContextDoc, ExtractError, extract
from voicebot.llm import make_llm
from voicebot.session import Engines, VoiceSession, load_context_docs

log = logging.getLogger("voicebot")
engines: Engines | None = None


def load_engines() -> Engines:
    from voicebot import lang as L
    from voicebot.stt import make_language_id, make_partial_transcriber, make_transcriber
    from voicebot.tts import Speaker

    t = time.perf_counter()
    stt = make_transcriber()
    log.info("Speech-to-text: %s", stt.name)
    stt.warmup()
    lid = make_language_id()
    if lid:
        lid.warmup()
        log.info("Language ID (auto mode): local whisper-%s over %s", lid.name, ", ".join(L.supported()))
    partial = make_partial_transcriber()
    if partial:
        partial.warmup()
        log.info("Live transcript preview: local whisper-%s", settings.partial_model)
    tts = Speaker(lazy=(settings.tts_provider == "browser"))
    if settings.tts_provider != "browser":
        tts.warmup()
        log.info("Piper voices: %s", ", ".join(L.name(c) for c in tts.languages))
    else:
        log.info("TTS: browser speech synthesis (Piper voices ready on demand: %s)",
                 ", ".join(L.name(c) for c in tts.languages))
    llm = make_llm()
    docs = load_context_docs(settings.context_dir)
    if hasattr(llm, "warmup"):
        log.info("Warming up %s (loading model)...", llm.model)
        llm.warmup(docs)
    log.info("Ready in %.1fs - LLM: %s, %d context doc(s)",
             time.perf_counter() - t, getattr(llm, "model", llm.name), len(docs))
    return Engines(transcriber=stt, speaker=tts, llm=llm, docs=docs, lid=lid, partial_stt=partial)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engines
    engines = await asyncio.to_thread(load_engines)
    yield


app = FastAPI(title="Voice Conversation Pipeline", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


class DocIn(BaseModel):
    name: str
    text: str
    pages: int | None = None


class TTSIn(BaseModel):
    text: str
    lang: str | None = None


@app.post("/api/tts")
async def synthesize_tts(req: TTSIn):
    """On-demand Piper TTS fallback (used when a browser lacks a voice for a language like Telugu)."""
    pcm = await asyncio.to_thread(engines.speaker.synthesize, req.text, req.lang)
    return Response(
        content=pcm.tobytes(),
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(engines.speaker.sample_rate)},
    )


@app.get("/api/context")
async def list_context():
    return [{"name": d.name, "chars": len(d.text), "pages": d.pages} for d in engines.docs]


MAX_UPLOAD = 25 * 1024 * 1024


@app.post("/api/context/upload")
async def upload_context(request: Request, name: str):
    """Raw file bytes in the body (PDF or text); ?name= gives the filename."""
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (25 MB limit)")
    name = name.replace("\\", "/").rsplit("/", 1)[-1][:200] or "document"
    try:
        doc = await asyncio.to_thread(extract, name, data)
    except ExtractError as e:
        raise HTTPException(422, str(e)) from e
    engines.set_docs([d for d in engines.docs if d.name != doc.name] + [doc])
    return await list_context()


@app.post("/api/context")
async def add_context(doc: DocIn):
    if not doc.text.strip():
        raise HTTPException(400, "Document is empty")
    if len(doc.text) > 2_000_000:
        raise HTTPException(413, "Document too large (2 MB text limit)")
    engines.set_docs([d for d in engines.docs if d.name != doc.name] + [ContextDoc(doc.name, doc.text, pages=doc.pages)])
    return await list_context()


@app.delete("/api/context/{name}")
async def remove_context(name: str):
    engines.set_docs([d for d in engines.docs if d.name != name])
    return await list_context()


@app.delete("/api/context")
async def remove_all_context():
    engines.set_docs([])
    return await list_context()


@app.get("/api/metrics")
async def metrics_summary():
    rows = engines.metrics_log
    keys = ["endpoint_wait_ms", "stt_ms", "llm_ttft_ms", "first_chunk_ms", "tts_first_ms",
            "first_audio_ms", "voice_to_voice_ms", "client_perceived_ms", "tts_rtf"]
    out = {"turns": len(rows), "interrupted": sum(1 for r in rows if r.get("interrupted"))}
    for k in keys:
        vals = sorted(r[k] for r in rows if isinstance(r.get(k), (int, float)))
        if vals:
            out[k] = {
                "p50": round(statistics.median(vals), 1),
                "p90": round(vals[min(len(vals) - 1, int(0.9 * len(vals)))], 1),
                "n": len(vals),
            }
    return out


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    send_lock = asyncio.Lock()

    async def send_json(msg: dict):
        async with send_lock:
            await ws.send_text(json.dumps(msg))

    async def send_audio(data: bytes):
        async with send_lock:
            await ws.send_bytes(data)

    session = VoiceSession(engines, send_json, send_audio)
    await session.start()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.feed_audio(msg["bytes"])
            elif msg.get("text") is not None:
                await session.handle_control(json.loads(msg["text"]))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await session.close()


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
