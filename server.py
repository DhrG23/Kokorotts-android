import uvicorn
import numpy as np
import re
import asyncio
import json

from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from fastapi.responses import JSONResponse

app = FastAPI()

base_path = Path(__file__).parent
# model_path = str(base_path / "kokoro-v1.0.int8.onnx")
# voices_path = str(base_path / "voices-v1.0.bin")
voices_path = str(base_path / "voicesf16.json")
model_path  = str(base_path / "kokoro-v1.0-f16.onnx.mp3")
app.playback_state = "stopped"
app.ws_clients = set()        # connected WebSocket listeners

MAX_PHONEME_LENGTH = 510
SAMPLE_RATE = 24000

#try:
#    voices = np.load(voices_path)
#    print(f"Voices loaded: {list(voices.keys())[:5]}")
#except Exception as e:
#    print(f"Voice load error: {e}")
#    voices = {}

try:
    with open(voices_path, "r", encoding="utf-8") as f:
        voices = json.load(f)   # dict: name -> list of floats
    # Convert all voices to numpy arrays upfront
    voices = {k: np.array(v, dtype=np.float32) for k, v in voices.items()}
    print(f"Voices loaded: {list(voices.keys())[:5]}")
except Exception as e:
    print(f"Voice load error: {e}")
    voices = {}
try:
    from kokoro_onnx.tokenizer import Tokenizer
    tokenizer = Tokenizer()
    print("Tokenizer loaded OK")
except Exception as e:
    print(f"Tokenizer load error: {e}")
    tokenizer = None

try:
    from model import OnnxModel
    onnx_model = OnnxModel(model_path, num_threads=4, use_xnnpack=True)
    print("OnnxModel (Java bridge) loaded OK")
except ImportError:
    import onnxruntime as rt
    class OnnxModel:
        def __init__(self, path, **kwargs):
            self.sess = rt.InferenceSession(path)
        def run(self, inputs, outputs):
            return {"audio": self.sess.run(None, inputs)[0]}
    onnx_model = OnnxModel(model_path)
    print("OnnxModel (desktop fallback) loaded OK")
except Exception as e:
    print(f"OnnxModel load error: {e}")
    onnx_model = None


def split_phonemes(phonemes: str) -> list[str]:
    words = re.split(r"([.,!?;])", phonemes)
    batches, current = [], ""
    for part in words:
        part = part.strip()
        if not part:
            continue
        if len(current) + len(part) + 1 >= MAX_PHONEME_LENGTH:
            batches.append(current.strip())
            current = part
        else:
            if part in ".,!?;":
                current += part
            else:
                current = (current + " " + part) if current else part
    if current:
        batches.append(current.strip())
    return batches


def create_audio_chunk(phonemes: str, voice_data: np.ndarray, speed: float) -> bytes:
    # tokenizer is None on Android — phonemes come pre-tokenized from laptop
    # but we still need to tokenize the phoneme string into token IDs
    if tokenizer is None:
        raise RuntimeError("Tokenizer not available — send pre-tokenized input")
    
    tokens = np.array(tokenizer.tokenize(phonemes), dtype=np.int64)
    tokens = tokens[:MAX_PHONEME_LENGTH]
    style  = np.array(voice_data[len(tokens)], dtype=np.float32)
    padded = np.array([[0, *tokens.tolist(), 0]], dtype=np.int64)
    inputs = {
        "tokens": padded,
        "style":  style,
        "speed":  np.ones(1, dtype=np.float32) * speed,
    }
    audio = onnx_model.run(inputs, {"audio": [None]})["audio"].ravel()
    return (audio * 32767).astype(np.int16).tobytes()

class TokensRequest(BaseModel):
    tokens: list   # list of int token IDs — already tokenized on laptop
    voice: str = "af_bella"
    speed: float = 1.0


def create_audio_from_tokens(tokens: list, voice_data: np.ndarray, speed: float) -> bytes:
    """No tokenizer needed — laptop already did that."""
    token_arr = np.array(tokens, dtype=np.int64)
    token_arr = token_arr[:MAX_PHONEME_LENGTH]
    style     = np.array(voice_data[len(token_arr)], dtype=np.float32)
    padded    = np.array([[0, *token_arr.tolist(), 0]], dtype=np.int64)
    inputs    = {
        "tokens": padded,
        "style":  style,
        "speed":  np.ones(1, dtype=np.float32) * speed,
    }
    audio = onnx_model.run(inputs, {"audio": [None]})["audio"].ravel()
    return (audio * 32767).astype(np.int16).tobytes()


@app.post("/speak_tokens")
async def speak_tokens(req: TokensRequest):
    """Accepts pre-tokenized input — no espeak needed on phone."""
    if not app.ws_clients:
        return JSONResponse({"status": "no_clients"})
    await app.speak_queue.put({
        "tokens": req.tokens,
        "voice":  req.voice,
        "speed":  req.speed,
    })
    return {"status": "queued", "queue_depth": app.speak_queue.qsize()}

async def broadcast(chunk: bytes):
    """Send audio chunk to all connected WebSocket clients."""
    dead = set()
    for ws in app.ws_clients:
        try:
            await ws.send_bytes(chunk)
        except Exception:
            dead.add(ws)
    app.ws_clients -= dead


# ── WebSocket endpoint (client connects here to receive audio) ──────────────

@app.websocket("/ws/audio")
async def websocket_audio(ws: WebSocket):
    await ws.accept()
    app.ws_clients.add(ws)
    print(f"WS client connected. Total: {len(app.ws_clients)}")
    try:
        while True:
            # Keep connection alive; client doesn't need to send anything
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        app.ws_clients.discard(ws)
        print(f"WS client disconnected. Total: {len(app.ws_clients)}")


# ── REST endpoints (laptop calls these) ─────────────────────────────────────

class PhonemesRequest(BaseModel):
    phonemes: str
    voice: str = "af_bella"
    speed: float = 1.0

class TTSRequest(BaseModel):
    text: str
    voice: str = "af_bella"
    speed: float = 1.0
    lang: str = "en-us"


@app.post("/speak")
async def speak(req: PhonemesRequest):
    if not app.ws_clients:
        return JSONResponse({"status": "no_clients", "warning": "No WebSocket clients connected"})
    await app.speak_queue.put({
        "phonemes": req.phonemes,
        "voice":    req.voice,
        "speed":    req.speed,
    })
    return {"status": "queued", "queue_depth": app.speak_queue.qsize()}


@app.post("/pause")
async def pause():
    app.playback_state = "paused"
    return {"status": "paused"}

@app.post("/resume")
async def resume():
    app.playback_state = "playing"
    return {"status": "resuming"}

@app.post("/stop")
async def stop():
    app.playback_state = "stopped"
    return {"status": "stopped"}

@app.get("/status")
async def status():
    return {
        "tokenizer": tokenizer is not None,
        "model": onnx_model is not None,
        "voices": list(voices.keys()) if voices else [],
        "playback": app.playback_state,
        "ws_clients": len(app.ws_clients),
    }

@app.post("/interrupt")
async def interrupt():
    """Clear queue and stop current generation immediately."""
    while not app.speak_queue.empty():
        try:
            app.speak_queue.get_nowait()
            app.speak_queue.task_done()
        except Exception:
            break
    app.playback_state = "interrupted"
    return {"status": "interrupted"}


@app.on_event("startup")
async def startup():
    app.speak_queue = asyncio.Queue()
    asyncio.create_task(queue_worker())
    print("Queue worker started")


async def queue_worker():
    while True:
        job = await app.speak_queue.get()
        app.playback_state = "playing"
        try:
            voice_data = voices[job["voice"]]
            loop = asyncio.get_event_loop()

            if "tokens" in job:
                # New path — tokens already computed on laptop
                pcm = await loop.run_in_executor(
                    None, create_audio_from_tokens,
                    job["tokens"], voice_data, job["speed"]
                )
                await broadcast(pcm)
            else:
                # Old phonemes path — kept for compatibility
                for chunk_phonemes in split_phonemes(job["phonemes"]):
                    if app.playback_state == "interrupted":
                        break
                    pcm = await loop.run_in_executor(
                        None, create_audio_chunk,
                        chunk_phonemes, voice_data, job["speed"]
                    )
                    await broadcast(pcm)

        except Exception as e:
            print(f"Generation error: {e}")
        finally:
            app.speak_queue.task_done()
            if app.speak_queue.empty():
                app.playback_state = "stopped"

class EditableServer(uvicorn.Server):
    def install_setup(self): pass
    def stop(self): self.should_exit = True
