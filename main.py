"""
EngageAI Conference Backend — FastAPI  (latency-optimised build)

Key changes vs original:
  • CV2 / ML inference runs in a thread-pool (run_in_executor) so it never
    blocks the asyncio event loop → WebRTC signalling stays snappy.
  • Admin thumbnail: 120×90 px @ JPEG-50 quality (was 160×120 @ 60).
  • Frame processing is skipped when the incoming frame is identical to the
    last one (duplicate guard) — common when participant is frozen / tab-hidden.
  • Adaptive frame-skip: if the last emotion pass took > 300 ms we skip the
    next frame entirely to keep up with real-time traffic.
  • Admin notifications are fire-and-forget (asyncio.create_task) so they
    never delay the participant receive-loop.
  • Audio analysis is also offloaded to the thread-pool.
"""

import asyncio
import base64
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from room_manager import RoomManager
from emotion_detector import EmotionDetector
from audio_analyzer import AudioAnalyzer
from engagement_scorer import EngagementScorer

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(name)s │ %(message)s")
logger = logging.getLogger("engageai")

app = FastAPI(title="EngageAI Conference", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singletons ─────────────────────────────────────────────────────────────────
room_manager     = RoomManager()
emotion_detector = EmotionDetector()
audio_analyzer   = AudioAnalyzer()

# Thread-pool for blocking ML / CV2 work (keeps event loop free)
_executor = ThreadPoolExecutor(max_workers=4)

# admin WebSocket connections keyed by room_id
admin_connections: dict[str, WebSocket] = {}

# participant WebSocket connections: room_id → {participant_id: ws}
participant_connections: dict[str, dict[str, WebSocket]] = {}

# ── Tuning constants ────────────────────────────────────────────────────────────
THUMB_W, THUMB_H   = 120, 90          # thumbnail resolution sent to admin
THUMB_QUALITY      = 50               # JPEG quality (0-100)
SLOW_FRAME_THRESH  = 0.30             # skip next frame if last took > 300 ms


# ── REST endpoints ─────────────────────────────────────────────────────────────

@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "service": "EngageAI Conference"}


@app.post("/api/rooms")
async def create_room():
    room = room_manager.create_room()
    logger.info(f"Room created: {room.id}")
    return {"room_id": room.id, "admin_token": room.admin_token}


@app.get("/api/rooms/{room_id}")
async def get_room(room_id: str):
    room = room_manager.get_room(room_id)
    if not room:
        raise HTTPException(status_code=404, detail="Room not found")
    return {
        "room_id": room.id,
        "participants": [
            {"id": p.id, "name": p.name, "is_online": p.is_online}
            for p in room.participants.values()
        ],
    }


class JoinRequest(BaseModel):
    name: str


@app.post("/api/rooms/{room_id}/join")
async def join_room(room_id: str, req: JoinRequest):
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Name is required")
    participant = room_manager.add_participant(room_id, req.name)
    if not participant:
        raise HTTPException(status_code=404, detail="Room not found")
    logger.info(f"Participant joined: {participant.name} → room {room_id}")
    return {
        "participant_id": participant.id,
        "room_id": participant.room_id,
        "name": participant.name,
    }


# ── Blocking helpers (run in thread-pool) ──────────────────────────────────────

def _process_frame(frame_b64: str):
    """Decode base64 JPEG, run emotion detection, build thumbnail. Blocking."""
    frame_bytes = base64.b64decode(frame_b64)
    arr   = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None, None

    emotion = emotion_detector.detect(frame)

    # Downscale to small thumbnail for admin live preview
    thumb = cv2.resize(frame, (THUMB_W, THUMB_H), interpolation=cv2.INTER_LINEAR)
    _, thumb_buf = cv2.imencode(
        ".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, THUMB_QUALITY]
    )
    thumb_b64 = base64.b64encode(thumb_buf).decode()
    return emotion, thumb_b64


def _process_audio(audio_b64: str, sample_rate: int):
    """Run librosa audio analysis. Blocking."""
    return audio_analyzer.analyze(audio_b64, sample_rate)


# ── WebSocket: participant ─────────────────────────────────────────────────────

@app.websocket("/ws/participant/{room_id}/{participant_id}")
async def participant_ws(websocket: WebSocket, room_id: str, participant_id: str):
    participant = room_manager.get_participant(room_id, participant_id)
    if not participant:
        await websocket.close(code=4004)
        return

    await websocket.accept()
    participant.is_online = True
    scorer = EngagementScorer()

    # Per-connection state for latency optimisation
    _last_frame_b64: str | None = None   # duplicate-frame guard
    _last_frame_ms: float       = 0.0    # time of last processed frame
    _last_frame_dur: float      = 0.0    # how long last frame processing took

    # Register for WebRTC signaling
    participant_connections.setdefault(room_id, {})[participant_id] = websocket
    logger.info(f"[WS] {participant.name} connected to room {room_id}")

    # Send current participant list to the new joiner
    room = room_manager.get_room(room_id)
    current = [
        {"id": p.id, "name": p.name}
        for p in room.participants.values()
        if p.is_online and p.id != participant_id
    ]
    await websocket.send_text(json.dumps({"type": "participant_list", "participants": current}))

    # Notify existing participants
    for pid, pws in list(participant_connections.get(room_id, {}).items()):
        if pid != participant_id:
            try:
                await pws.send_text(json.dumps({
                    "type": "participant_joined",
                    "participant": {"id": participant_id, "name": participant.name},
                }))
            except Exception:
                pass

    asyncio.create_task(_notify_admin(room_id, participant, "joined"))

    loop = asyncio.get_event_loop()

    try:
        while True:
            raw  = await websocket.receive_text()
            data = json.loads(raw)

            # ── WebRTC signaling relay ────────────────────────────────
            if data.get("type") in ("offer", "answer", "ice"):
                target_id = data.get("to")
                target_ws = participant_connections.get(room_id, {}).get(target_id)
                if target_ws:
                    data["from"]      = participant_id
                    data["from_name"] = participant.name
                    try:
                        await target_ws.send_text(json.dumps(data))
                    except Exception as e:
                        logger.error(f"Signaling relay error: {e}")
                continue

            result: dict = {}

            # ── Video frame ───────────────────────────────────────────
            if "frame" in data:
                frame_b64 = data["frame"]

                # Skip duplicate frames (frozen video / hidden tab)
                if frame_b64 == _last_frame_b64:
                    pass  # don't bother re-processing identical frame

                # Adaptive skip: if last ML pass was slow, skip this frame
                elif _last_frame_dur > SLOW_FRAME_THRESH:
                    _last_frame_dur = 0.0   # reset — try again next frame
                    _last_frame_b64 = frame_b64

                else:
                    _last_frame_b64 = frame_b64
                    t0 = time.monotonic()
                    try:
                        emotion, thumb = await loop.run_in_executor(
                            _executor, _process_frame, frame_b64
                        )
                        if emotion is not None:
                            result["emotion"]       = emotion
                            participant.thumbnail   = thumb
                    except Exception as e:
                        logger.error(f"Frame error ({participant.name}): {e}")
                        result["emotion"] = {"dominant": "unknown", "face_detected": False}
                    _last_frame_dur = time.monotonic() - t0

            # ── Audio chunk ───────────────────────────────────────────
            if "audio" in data:
                try:
                    sr = int(data.get("sampleRate", 16000))
                    result["audio"] = await loop.run_in_executor(
                        _executor, _process_audio, data["audio"], sr
                    )
                except Exception as e:
                    logger.error(f"Audio error ({participant.name}): {e}")

            # ── Engagement score ──────────────────────────────────────
            if result:
                result["engagement"] = scorer.score(result)

                if "emotion"    in result: participant.emotion    = result["emotion"]
                if "audio"      in result: participant.audio      = result["audio"]
                if "engagement" in result: participant.engagement = result["engagement"]
                participant.last_seen = time.time()

                # Fire-and-forget: don't block participant loop waiting for admin WS
                asyncio.create_task(_notify_admin(room_id, participant, "update"))

    except WebSocketDisconnect:
        participant.is_online = False
        participant_connections.get(room_id, {}).pop(participant_id, None)

        for pid, pws in list(participant_connections.get(room_id, {}).items()):
            try:
                await pws.send_text(json.dumps({
                    "type": "participant_left",
                    "participant_id": participant_id,
                }))
            except Exception:
                pass

        logger.info(f"[WS] {participant.name} disconnected from room {room_id}")
        asyncio.create_task(_notify_admin(room_id, participant, "left"))


# ── WebSocket: admin ───────────────────────────────────────────────────────────

@app.websocket("/ws/admin/{room_id}")
async def admin_ws(
    websocket: WebSocket,
    room_id: str,
    token: str = Query(None),
):
    room = room_manager.get_room(room_id)
    if not room or room.admin_token != token:
        await websocket.close(code=4003)
        return

    await websocket.accept()
    admin_connections[room_id] = websocket
    logger.info(f"[WS] Admin connected to room {room_id}")

    for p in room.participants.values():
        await websocket.send_text(json.dumps({
            "type": "update",
            "participant": _participant_payload(p),
        }))

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if msg.get("type") == "end_meeting":
                logger.info(f"[WS] Admin ending room {room_id}")
                for pid, pws in list(participant_connections.get(room_id, {}).items()):
                    try:
                        await pws.send_text(json.dumps({"type": "meeting_ended"}))
                        await pws.close()
                    except Exception:
                        pass
                participant_connections.pop(room_id, None)
                await websocket.send_text(json.dumps({"type": "meeting_ended"}))
                break

    except WebSocketDisconnect:
        pass
    finally:
        admin_connections.pop(room_id, None)
        logger.info(f"[WS] Admin disconnected from room {room_id}")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _participant_payload(p) -> dict:
    return {
        "id":         p.id,
        "name":       p.name,
        "emotion":    p.emotion,
        "audio":      p.audio,
        "engagement": p.engagement,
        "is_online":  p.is_online,
        "thumbnail":  p.thumbnail,
    }


async def _notify_admin(room_id: str, participant, event: str = "update"):
    ws = admin_connections.get(room_id)
    if not ws:
        return
    try:
        await ws.send_text(json.dumps({
            "type":        event,
            "participant": _participant_payload(participant),
        }))
    except Exception as e:
        logger.error(f"Admin notify failed: {e}")
        admin_connections.pop(room_id, None)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
