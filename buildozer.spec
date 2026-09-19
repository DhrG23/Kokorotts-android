[app]
title = Kokoro TTS Server
package.name = kokorotts
package.domain = org.test
version = 0.6
source.dir = .
source.exclude_dirs = venv, .venv, .git, __pycache__, .pytest_cache, build_env_3.12, bin, vendor, vendor_ws
source.exclude_exts = spec, pyc, exe, bat, md
source.include_exts = py, png, jpg, kv, atlas, onnx, bin, wav, json, mp3
source.include_dirs = pydantic, websockets, wsproto
android.add_src = src
requirements = python3, hostpython3, kivy, fastapi==0.95.2, starlette==0.27.0, uvicorn, numpy, requests, ffpyplayer, typing-extensions, annotated-types, anyio, click, h11, idna, sniffio, pyjnius, ttstokenizer
android.permissions = INTERNET, WRITE_EXTERNAL_STORAGE, READ_EXTERNAL_STORAGE, WAKE_LOCK, FOREGROUND_SERVICE
android.archs = arm64-v8a
android.wakelock = True
android.api = 33
android.gradle_dependencies = com.microsoft.onnxruntime:onnxruntime-android:1.22.0
android.enable_androidx = True
android.add_compile_options = "sourceCompatibility = 1.8", "targetCompatibility = 1.8"

p4a.branch = master
