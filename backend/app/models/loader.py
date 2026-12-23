# =============================================================================
# models/loader.py — Load trained models + normalization params at startup
# =============================================================================

import os
import numpy as np
import onnxruntime as ort

from app.models.runtime import load_session


class ModelRegistry:
    """
    Singleton that holds all loaded models and normalization stats.
    Loaded once at FastAPI startup, reused across all requests.
    """

    def __init__(self):
        self.dnn_model:  ort.InferenceSession = None
        self.lstm_model: ort.InferenceSession = None
        self.v2_model:   ort.InferenceSession = None
        self.mean_vec:   np.ndarray     = None
        self.std_vec:    np.ndarray     = None
        self.lstm_mean:  np.ndarray     = None
        self.lstm_std:   np.ndarray     = None
        self._loaded = False

    def load(self,
             dnn_path:       str,
             lstm_path:      str,
             norm_path:      str,
             lstm_norm_path: str,
             v2_path:        str):
        """Load all models and stats from disk."""
        errors = []

        # DNN
        if os.path.exists(dnn_path):
            self.dnn_model = load_session(dnn_path)
            print(f"  ✅ DNN loaded       ← {dnn_path}")
        else:
            errors.append(f"DNN model not found: {dnn_path}")

        # LSTM
        if os.path.exists(lstm_path):
            self.lstm_model = load_session(lstm_path)
            print(f"  ✅ LSTM loaded      ← {lstm_path}")
        else:
            errors.append(f"LSTM model not found: {lstm_path}")

        # BiLSTM v2
        if os.path.exists(v2_path):
            self.v2_model = load_session(v2_path)
            print(f"  ✅ BiLSTM v2 loaded ← {v2_path}")
        else:
            errors.append(f"BiLSTM v2 model not found: {v2_path}")

        # DNN norm params
        if os.path.exists(norm_path):
            d = np.load(norm_path)
            self.mean_vec, self.std_vec = d["mean"], d["std"]
            print(f"  ✅ DNN norm loaded  ← {norm_path}")
        else:
            errors.append(f"Norm params not found: {norm_path}")

        # LSTM norm params
        if os.path.exists(lstm_norm_path):
            d = np.load(lstm_norm_path)
            self.lstm_mean, self.lstm_std = d["mean"], d["std"]
            print(f"  ✅ LSTM norm loaded ← {lstm_norm_path}")
        else:
            errors.append(f"LSTM norm params not found: {lstm_norm_path}")

        if errors:
            for e in errors:
                print(f"  ⚠️  {e}")
        else:
            self._loaded = True
            print("  🎉 All models ready.")

    @property
    def dnn_ready(self) -> bool:
        return (self.dnn_model is not None and
                self.mean_vec is not None and
                self.std_vec  is not None)

    @property
    def lstm_ready(self) -> bool:
        return (self.lstm_model is not None and
                self.lstm_mean  is not None and
                self.lstm_std   is not None)

    @property
    def v2_ready(self) -> bool:
        return self.v2_model is not None

    @property
    def ready(self) -> bool:
        return self.dnn_ready and self.lstm_ready and self.v2_ready


# Global singleton
registry = ModelRegistry()
