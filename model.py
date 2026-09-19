"""
Inference of .onnx models for kivy android apps using native Java APIs.
Made by aicelen 2025 released under MIT license.
"""

from jnius import autoclass
import numpy as np
from time import perf_counter

OrtEnvironment = autoclass('ai.onnxruntime.OrtEnvironment')
OrtSessionOptions = autoclass('ai.onnxruntime.OrtSession$SessionOptions')
OnnxHelper = autoclass('OnnxHelper')


class OnnxModel:
    def __init__(self, model_path: str, num_threads: int = None,
                 use_nnapi: bool = False, use_xnnpack: bool = False):

        self.env = OrtEnvironment.getEnvironment()
        so = OrtSessionOptions()

        if use_nnapi:
            so.addNnapi()
        elif use_xnnpack:
            from jnius import autoclass as ac
            HashMap = ac('java.util.HashMap')
            xnnpack_map = HashMap()
            xnnpack_map.put("intra_op_num_threads", str(num_threads or 2))
            so.addXnnpack(xnnpack_map)
        elif num_threads is not None:
            so.setIntraOpNumThreads(num_threads)
            so.setInterOpNumThreads(1)

        self.session = self.env.createSession(model_path, so)

    def run(self, inputs: dict, outputs: dict) -> dict:
        """
        Expects inputs with keys: tokens (int64), style (float32), speed (float32)
        Returns dict with key: audio (float32 numpy array)
        """
        token_arr = np.ascontiguousarray(inputs["tokens"].ravel(), dtype=np.int64)
        style_arr = np.ascontiguousarray(inputs["style"].ravel(), dtype=np.float32)
        speed_val = float(inputs["speed"].ravel()[0])

        # Convert numpy arrays to Java primitive arrays
        token_java = token_arr.tolist()   # Python list → Java long[]
        style_java = style_arr.tolist()   # Python list → Java float[]

        t0 = perf_counter()

        # OnnxHelper runs inference entirely in Java — Result never crosses to Python
        audio_bytes = OnnxHelper.runInference(
            self.session,
            self.env,
            token_java,
            style_java,
            speed_val
        )

        print(f"Raw inference time: {perf_counter() - t0:.4f}s")

        # audio_bytes is a Java byte array — convert to numpy float32
        audio_np = np.frombuffer(bytes(audio_bytes), dtype=np.float32)
        return {"audio": audio_np}

    def close_session(self):
        self.session.close()
