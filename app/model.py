"""Загрузка ONNX-модели и инференс."""

from dataclasses import dataclass

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from app.ops import Conv, MaxPool

FP32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    datatype: str = "FP32"


def _describe(value) -> TensorInfo:
    tensor = value.type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(f"тензор {value.name}: поддержан только FP32")
    shape = tuple(d.dim_value for d in tensor.shape.dim)
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"тензор {value.name}: нужна полностью фиксированная форма")
    return TensorInfo(value.name, shape)


class Model:
    def __init__(self, path: str, name: str, version: str):
        proto = onnx.load(path)
        onnx.checker.check_model(proto)
        self.name = name
        self.version = version
        # В старых ONNX-файлах веса бывают перечислены и среди входов графа.
        weights = {i.name for i in proto.graph.initializer}
        inputs = [_describe(v) for v in proto.graph.input if v.name not in weights]
        if len(inputs) != 1:
            raise ValueError("поддержаны только модели с одним входом")
        self.input = inputs[0]
        self.outputs = [_describe(v) for v in proto.graph.output]
        self._session = ReferenceEvaluator(proto, new_ops=[Conv, MaxPool])
        # Прогрев: если граф не поддержан, сервис упадет при старте, а не на запросе.
        self.predict(np.zeros(self.input.shape, np.float32))

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Инференс. Результат всегда конечный: JSON не умеет NaN и Infinity.

        Вход у границы диапазона FP32 допустим по контракту, но может переполнить
        промежуточные суммы. Тогда выход насыщается до границ FP32.
        """
        with np.errstate(all="ignore"):
            results = self._session.run(None, {self.input.name: x})
        return {
            info.name: np.nan_to_num(y, nan=0.0, posinf=FP32_MAX, neginf=-FP32_MAX)
            for info, y in zip(self.outputs, results)
        }
