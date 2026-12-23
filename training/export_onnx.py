"""
Convert the trained Keras checkpoints to ONNX for the backend.

    pip install onnx h5py numpy
    python training/export_onnx.py

Reads training/checkpoints/*.keras and writes backend/saved_models/*.onnx.
It needs only the weights, not TensorFlow. The architectures below must match
the ones in train.py.
"""

import io
import zipfile
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "training" / "checkpoints"
OUTPUT = ROOT / "backend" / "saved_models"


class Graph:
    """Collects ONNX nodes and copies weights from one Keras checkpoint."""

    def __init__(self, checkpoint):
        raw = zipfile.ZipFile(checkpoint).read("model.weights.h5")
        self.layers = h5py.File(io.BytesIO(raw))["layers"]
        self.nodes, self.weights = [], []

    def weight(self, path):
        return self.layers[path][()].astype(np.float32)

    def const(self, value):
        name = f"w{len(self.weights)}"
        self.weights.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *inputs, outputs=1, **attrs):
        out = [f"n{len(self.nodes)}_{i}" for i in range(outputs)]
        self.nodes.append(helper.make_node(kind, list(inputs), out, **attrs))
        return out[0]

    def dense(self, x, layer, bias=False):
        x = self.op("MatMul", x, self.const(self.weight(f"{layer}/vars/0")))
        return self.op("Add", x, self.const(self.weight(f"{layer}/vars/1"))) if bias else x

    def batch_norm(self, x, layer):
        """gamma * (x - mean) / sqrt(variance + eps) + beta, as scale and shift."""
        gamma, beta, mean, var = (self.weight(f"{layer}/vars/{i}") for i in range(4))
        scale = gamma / np.sqrt(var + 1e-3)
        x = self.op("Mul", x, self.const(scale))
        return self.op("Add", x, self.const(beta - mean * scale))

    def save(self, output, input_shape, path):
        self.nodes.append(helper.make_node("Identity", [output], ["clean"]))
        graph = helper.make_graph(
            self.nodes, path.stem,
            [helper.make_tensor_value_info("noisy", TensorProto.FLOAT, input_shape)],
            [helper.make_tensor_value_info("clean", TensorProto.FLOAT, [None, 257])],
            self.weights,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")


def suffix(name, i):
    return f"{name}_{i}" if i else name


def export_dnn():
    g = Graph(CHECKPOINTS / "dnn_best.keras")
    count = iter(range(6))

    def block(x):
        i = next(count)
        return g.batch_norm(g.dense(x, suffix("dense", i)), suffix("batch_normalization", i))

    x = "noisy"
    for _ in range(2):   # 1024 units, then 512
        x = g.op("Relu", block(x))
        residual = block(g.op("Relu", block(x)))
        x = g.op("Relu", g.op("Add", residual, x))
    g.save(g.dense(x, "dense_6", bias=True), [None, 771], OUTPUT / "dnn_best.onnx")


def export_lstm():
    g = Graph(CHECKPOINTS / "lstm_best.keras")
    W, R, B = [], [], []
    for direction in ("forward_layer", "backward_layer"):
        kernel, recurrent, bias = (
            # Keras orders the gates i, f, c, o. ONNX expects i, o, f, c.
            np.concatenate([np.split(g.weight(f"bidirectional/{direction}/cell/vars/{i}"), 4, -1)[k]
                            for k in (0, 3, 1, 2)], -1)
            for i in range(3)
        )
        W.append(kernel.T)
        R.append(recurrent.T)
        B.append(np.concatenate([bias, np.zeros_like(bias)]))
    units = R[0].shape[1]

    x = g.op("Transpose", "noisy", perm=[1, 0, 2])
    x = g.op("LSTM", x, *(g.const(np.stack(a)) for a in (W, R, B)),
             hidden_size=units, direction="bidirectional")
    x = g.op("Transpose", x, perm=[2, 0, 1, 3])   # batch, time, direction, units
    states = g.op("Reshape", x, g.const(np.array([0, 0, 2 * units], np.int64)))

    weights = g.op("Softmax", g.op("Tanh", g.dense(states, "dense", bias=True)), axis=1)
    x = g.op("ReduceSum", g.op("Mul", states, weights), g.const(np.array([1], np.int64)), keepdims=0)

    x = g.op("Relu", g.batch_norm(g.dense(x, "dense_1"), "batch_normalization"))
    g.save(g.dense(x, "dense_2", bias=True), [None, 11, 257], OUTPUT / "lstm_best.onnx")


if __name__ == "__main__":
    export_dnn()
    export_lstm()
