# 🎙️ VoxScribe – Real-time Hindi + English Speech-to-Text

Web app that transcribes speech **in real time** (multilingual, incl. Hindi–English code-mixing), stores every transcription in a **relational DB**, and shows a **dashboard with full CRUD**.

**Live demo:** _<add deployed link>_

## Stack
| Layer | Choice | Why |
|---|---|---|
| STT | **faster-whisper** (open-source Whisper, self-hosted, CPU int8) | Multilingual, handles Hinglish, no paid API |
| Backend | FastAPI + WebSocket | Async, low-latency streaming |
| DB | SQLAlchemy 2 → PostgreSQL (prod) / SQLite (local) | Relational, swap via `DATABASE_URL` |
| Frontend | Vanilla JS + AudioWorklet | No build step; 16 kHz PCM streamed from the mic |
| TTS | Browser SpeechSynthesis ("🔊 Listen") | Optional bonus, zero cost |
| Deploy | Docker (Hugging Face Spaces / Render / Fly) | Model baked into image |

## How real-time works
1. Browser captures mic → AudioWorklet downsamples to **16 kHz PCM16** → sends 200 ms binary frames over `WS /ws/transcribe`.
2. Server buffers the current utterance; every ~1.2 s it re-transcribes the buffer and pushes a **`partial`** result (live text).
3. An energy-based detector spots ~0.9 s of trailing silence (or 15 s max) → pushes a **`final`**, resets buffer. Pure silence is never sent to Whisper (prevents hallucinations, saves CPU).
4. On *Stop*, the client sends `flush`, collects text, and `POST`s it to the DB.

**Hinglish mode** pins `language=hi` and seeds Whisper with a mixed-script prompt so English words stay Latin and Hindi stays Devanagari. Other modes: Auto, English, Hindi.

## API
| Method | Path | |
|---|---|---|
| POST | `/api/transcriptions` | create |
| GET | `/api/transcriptions?q=&limit=&offset=` | list + search + pagination |
| GET | `/api/transcriptions/{id}` | read |
| PUT | `/api/transcriptions/{id}` | update title/text |
| DELETE | `/api/transcriptions/{id}` | delete |
| WS | `/ws/transcribe?lang=hinglish\|auto\|en\|hi` | streaming STT |
Swagger docs at `/docs`.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # optional
uvicorn app.main:app --reload   # http://localhost:8000
pytest                          # API + websocket tests
```
With Postgres: `docker compose up --build` → http://localhost:7860

## Deploy (free) – Hugging Face Spaces (Docker)
1. Create a Space → SDK **Docker**. Push this repo (add `app_port: 7860` in the Space README front-matter).
2. (Optional) Add secret `DATABASE_URL` pointing to a free Neon/Supabase Postgres. Without it SQLite is used (data resets on restart).
3. Space URL = deployed link (HTTPS, so mic access works).

Render alternative: New Web Service → Docker → set `DATABASE_URL` to a Render Postgres.

## Tuning
`WHISPER_MODEL=tiny|base|small|medium` (speed vs accuracy), `STEP_SEC`, `SPEECH_RMS` (mic sensitivity).

## Known limitations / next steps
- Re-transcribing a growing buffer is simple but O(n); upgrade path: whisper-streaming (local agreement) or a GPU/`distil-whisper`.
- Energy VAD → swap for Silero VAD for noisy rooms.
- Add auth (per-user history), pagination UI, export to .txt/.srt.
