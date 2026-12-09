import json
from contextlib import asynccontextmanager
import asyncio
import logging
import os
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import or_, select, func
from sqlalchemy.orm import Session

from . import stt
from .db import Base, engine, get_db
from .models import Transcription
from .schemas import TranscriptionCreate, TranscriptionList, TranscriptionOut, TranscriptionUpdate

log = logging.getLogger("voxscribe")
Base.metadata.create_all(bind=engine)

@asynccontextmanager
async def lifespan(_app):
    # Load the model in the background so the first user doesn't wait
    if os.getenv("PRELOAD_MODEL", "1") == "1":
        asyncio.get_running_loop().run_in_executor(None, _safe_warm)
    yield


app = FastAPI(title="VoxScribe - Real-time multilingual Speech-to-Text", version="1.0.0", lifespan=lifespan)
STATIC = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")

SR = stt.SAMPLE_RATE
STEP_SEC = float(os.getenv("STEP_SEC", "1.2"))       # how often a partial is produced
MAX_UTTERANCE_SEC = float(os.getenv("MAX_UTTERANCE_SEC", "15"))


def _safe_warm():
    try:
        stt.get_model()
        log.info("Whisper model ready")
    except Exception as e:  # pragma: no cover
        log.warning("Model preload failed: %s", e)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------ CRUD API ------------------------------
@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create(payload: TranscriptionCreate, db: Session = Depends(get_db)):
    row = Transcription(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@app.get("/api/transcriptions", response_model=TranscriptionList)
def list_all(q: str | None = None, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
             db: Session = Depends(get_db)):
    stmt = select(Transcription)
    count = select(func.count(Transcription.id))
    if q:
        like = f"%{q}%"
        cond = or_(Transcription.text.ilike(like), Transcription.title.ilike(like))
        stmt, count = stmt.where(cond), count.where(cond)
    items = db.scalars(stmt.order_by(Transcription.created_at.desc(), Transcription.id.desc())
                       .limit(limit).offset(offset)).all()
    return {"total": db.scalar(count) or 0, "items": items}


@app.get("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def read(tid: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    return row


@app.put("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def update(tid: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        if v is not None:
            setattr(row, k, v)
    db.commit()
    db.refresh(row)
    return row


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete(tid: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    db.delete(row)
    db.commit()


# --------------------------- real-time STT socket ---------------------------
@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket, lang: str = "hinglish"):
    """Client streams raw PCM16 mono 16 kHz binary frames.
    Server replies JSON: {type: partial|final, text, language}.
    Send text {"type":"flush"} to force-finalise the current utterance."""
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    last_run = 0

    async def run(audio):
        return await asyncio.to_thread(stt.transcribe, audio, lang)

    async def finalize(audio):
        if len(audio) < SR * 0.3 or not stt.has_speech(audio):
            return
        text, detected = await run(audio)
        if text:
            await ws.send_json({"type": "final", "text": text, "language": detected})

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text"):
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    continue
                if cmd.get("type") == "flush":
                    await finalize(buf)
                    buf, last_run = np.zeros(0, dtype=np.float32), 0
                    await ws.send_json({"type": "flushed"})
                continue

            data = msg.get("bytes")
            if not data:
                continue
            pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
            buf = np.concatenate([buf, pcm])

            # Pure silence: don't accumulate, don't waste inference (also avoids Whisper hallucinations)
            if not stt.has_speech(buf):
                buf, last_run = buf[-SR // 2:], 0
                continue

            if len(buf) - last_run < STEP_SEC * SR:
                continue
            last_run = len(buf)

            ended = stt.tail_silent(buf) or len(buf) > MAX_UTTERANCE_SEC * SR
            text, detected = await run(buf)
            if text:
                await ws.send_json({"type": "final" if ended else "partial", "text": text, "language": detected})
            if ended:
                buf, last_run = np.zeros(0, dtype=np.float32), 0
    except Exception as e:  # client closed / network blip
        log.info("ws closed: %s", e)
