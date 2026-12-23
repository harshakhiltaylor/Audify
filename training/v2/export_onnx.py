"""
Convert the trained BiLSTM v2 for the backend.

    pip install onnx && python training/v2/export_onnx.py
"""

from pathlib import Path

import torch

from data import DATASET
from model import Enhancer

TARGET = Path(__file__).resolve().parents[2] / "backend" / "saved_models" / "bilstm_v2.onnx"

model = Enhancer()
model.load_state_dict(torch.load(DATASET / "runs" / "bilstm-v2.1" / "best.pt", map_location="cpu", weights_only=True))
model.eval()
torch.onnx.export(
    model, torch.randn(1, 100, 257, 2), str(TARGET), dynamo=False, opset_version=17,
    input_names=["noisy"], output_names=["mask"],
    dynamic_axes={"noisy": {1: "time"}, "mask": {1: "time"}},
)
print("saved", TARGET, TARGET.stat().st_size // 1000, "KB")
