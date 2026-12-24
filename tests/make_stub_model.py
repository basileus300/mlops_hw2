"""Модель-заглушка для тестов: граф как у mnist-12, но веса случайные.

Нужна, чтобы тесты не зависели от сети. В Docker-образ не попадает.
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_stub_model(path: str) -> None:
    rng = np.random.default_rng(0)
    weights = {
        "W1": rng.normal(0, 0.1, (8, 1, 5, 5)),
        "B1": rng.normal(0, 0.1, (8, 1, 1)),
        "W2": rng.normal(0, 0.1, (16, 8, 5, 5)),
        "B2": rng.normal(0, 0.1, (16, 1, 1)),
        "W3": rng.normal(0, 0.1, (16, 4, 4, 10)),
        "B3": rng.normal(0, 0.1, (1, 10)),
    }
    init = [numpy_helper.from_array(v.astype(np.float32), k) for k, v in weights.items()]
    init += [
        numpy_helper.from_array(np.array([1, 256], np.int64), "S1"),
        numpy_helper.from_array(np.array([256, 10], np.int64), "S2"),
    ]
    conv = {"kernel_shape": [5, 5], "auto_pad": "SAME_UPPER", "strides": [1, 1],
            "group": 1, "dilations": [1, 1]}
    pool = {"auto_pad": "NOTSET", "pads": [0, 0, 0, 0]}
    node = helper.make_node
    nodes = [
        node("Reshape", ["W3", "S2"], ["W3r"]),
        node("Conv", ["Input3", "W1"], ["c1"], **conv),
        node("Add", ["c1", "B1"], ["a1"]),
        node("Relu", ["a1"], ["r1"]),
        node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2], **pool),
        node("Conv", ["p1", "W2"], ["c2"], **conv),
        node("Add", ["c2", "B2"], ["a2"]),
        node("Relu", ["a2"], ["r2"]),
        node("MaxPool", ["r2"], ["p2"], kernel_shape=[3, 3], strides=[3, 3], **pool),
        node("Reshape", ["p2", "S1"], ["f"]),
        node("MatMul", ["f", "W3r"], ["m"]),
        node("Add", ["m", "B3"], ["Plus214_Output_0"]),
    ]
    graph = helper.make_graph(
        nodes, "stub",
        [helper.make_tensor_value_info("Input3", TensorProto.FLOAT, [1, 1, 28, 28])],
        [helper.make_tensor_value_info("Plus214_Output_0", TensorProto.FLOAT, [1, 10])],
        init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    make_stub_model(sys.argv[1])
