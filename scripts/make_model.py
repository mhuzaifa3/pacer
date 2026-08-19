"""Generates the demo ONNX model: a small MLP with a dynamic batch axis.

Weights are seeded, so the model is byte-identical on any machine and the
serving benchmarks are comparable across runs.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

IN, HIDDEN, OUT = 64, 128, 10

rng = np.random.default_rng(0)
w1 = (rng.standard_normal((IN, HIDDEN)) * 0.1).astype(np.float32)
b1 = np.zeros(HIDDEN, dtype=np.float32)
w2 = (rng.standard_normal((HIDDEN, OUT)) * 0.1).astype(np.float32)
b2 = np.zeros(OUT, dtype=np.float32)

graph = helper.make_graph(
    nodes=[
        helper.make_node("MatMul", ["input", "w1"], ["h0"]),
        helper.make_node("Add", ["h0", "b1"], ["h1"]),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("MatMul", ["h2", "w2"], ["o0"]),
        helper.make_node("Add", ["o0", "b2"], ["output"]),
    ],
    name="pacer_mlp",
    inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", IN])],
    outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", OUT])],
    initializer=[
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(w2, "w2"),
        numpy_helper.from_array(b2, "b2"),
    ],
)

model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save(model, "models/mlp.onnx")
print(f"wrote models/mlp.onnx  input=[batch,{IN}]  output=[batch,{OUT}]")
