# Kokoro TTS Android Server

This project packages a Kokoro text-to-speech inference server as an Android APK. The APK starts a small Kivy user interface and an embedded Uvicorn/FastAPI server on port `5000`. A laptop or another client can submit text phonemes or pre-tokenized Kokoro tokens, while connected WebSocket clients receive generated PCM audio.

## How It Works

1. `main.py` starts the Kivy application.
2. The application starts Uvicorn on `0.0.0.0:5000`.
3. `server.py` loads the voice data and ONNX model, queues synthesis jobs, and broadcasts audio to `/ws/audio` clients.
4. `model.py` uses PyJNIus to call Android ONNX Runtime through `src/OnnxHelper.java`.

The server exposes these routes:

| Route | Purpose |
| --- | --- |
| `POST /speak` | Queue phoneme input for synthesis. |
| `POST /speak_tokens` | Queue already-tokenized input, which avoids phone-side tokenization. |
| `GET /status` | Report model, tokenizer, voices, playback, and WebSocket state. |
| `POST /pause` | Mark playback as paused. |
| `POST /resume` | Mark playback as playing. |
| `POST /stop` | Mark playback as stopped. |
| `POST /interrupt` | Clear queued jobs and interrupt generation. |
| `WebSocket /ws/audio` | Receive generated 24 kHz 16-bit PCM audio. |

## Root Files

| Path | Purpose |
| --- | --- |
| `buildozer.spec` | Buildozer/python-for-android configuration, Android permissions, dependencies, architecture, and ONNX Runtime Gradle dependency. |
| `main.py` | Android/Kivy entry point and server-status UI. |
| `server.py` | FastAPI application, request models, synthesis queue, WebSocket broadcast, and REST endpoints. |
| `model.py` | ONNX Runtime wrapper; uses the Java bridge on Android and has a desktop `onnxruntime` fallback. |
| `voices_f16.json` | Large voice embedding dataset used by the synthesizer. |
| `kokoro-v1.0-f16.onnx` | Ignored model filename currently referenced by the repository ignore rules. It is not present in this checkout. |
| `.gitignore` | Excludes generated files and large local model assets from Git. |
| `README.md` | Project documentation. |

## Directories

| Path | Purpose |
| --- | --- |
| `src/` | Android Java source. `OnnxHelper.java` creates ONNX tensors, runs inference, and returns audio bytes. |
| `pydantic/` | Vendored Pydantic Python source, version `1.10.21`, used by FastAPI request models. |
| `websockets/` | Vendored Python WebSocket implementation, version `4.0.3`. |
| `wsproto/` | Vendored HTTP/WebSocket protocol implementation, version `1.3.2`. |
| `.git/` | Git repository metadata; never package or edit manually. |

## Build and Run

The intended target is an Android build made with Buildozer. Install the dependencies required by Buildozer and Android SDK/NDK tooling, then run:

```bash
buildozer android debug
```

The APK is configured for `arm64-v8a`, Android API 33, and requires network access. The server listens on port `5000`; clients must be able to reach the phone over the local network.

The current checkout needs an asset review before a successful build or startup:

- `server.py` looks for `voicesf16.json`, but the repository contains `voices_f16.json`.
- `server.py` looks for `kokoro-v1.0-f16.onnx.mp3`, but no file with that name is present.
- The `kokoro-v1.0-f16.onnx` path is ignored and is also absent from this checkout.
- The `kokoro_onnx` tokenizer package is referenced for the desktop/phoneme path but is not included in the repository or listed in `buildozer.spec`.

These are existing project-state issues; this documentation does not change application code.

## Third-Party and Model Licensing

The `pydantic`, `websockets`, and `wsproto` directories are copied third-party source distributions, not original project code. Their license files are not present in this repository, so redistribution should include the applicable upstream license and copyright notices:

- Pydantic `1.10.21`: MIT License.
- websockets `4.0.3`: BSD license.
- wsproto `1.3.2`: MIT License.
- Android ONNX Runtime `1.22.0`: supplied through the Maven dependency in `buildozer.spec`; review and include its license notices in any distributed APK/source bundle.

The Kokoro ONNX model, voice embeddings, tokenizer, and any phoneme assets may have separate terms from the application code. Confirm their upstream licenses and redistribution permissions before committing or distributing them. A permissive software-library license does not automatically grant permission to redistribute model weights or voice data.

For a clean source repository, keep large model/voice assets outside Git or use an approved Git LFS/artifact-storage workflow, and add the corresponding upstream notices before publishing a build.

## Current Repository Caveat

The vendored dependency directories and the large model/voice assets are present in the working tree but are not all part of the same Git tracking state. The ignore rules prevent new copies of generated output and large inference assets from being added. Ignoring a path does not remove an already tracked file; review `git status` and `git ls-files` before publishing.