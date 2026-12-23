# =============================================================================
# models/runtime.py — ONNX Runtime helpers
# =============================================================================

import numpy as np
import onnxruntime as ort

BATCH = 256   # frames per run; keeps memory flat on long recordings


def load_session(path: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # Idle threads would burn the CPU quota of a small container.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def run_model(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return np.concatenate([
        session.run(None, {"noisy": x[i:i + BATCH]})[0]
        for i in range(0, len(x), BATCH)
    ])
