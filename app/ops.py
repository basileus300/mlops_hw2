"""Быстрые numpy-версии Conv и MaxPool для onnx.reference.

Эталонные реализации из пакета onnx написаны ради наглядности и работают медленно.
Здесь то же самое через sliding_window_view. Поддержано только то, что нужно
сверточным сетям вроде MNIST; на остальное op падает при загрузке модели, а не
возвращает неверный ответ.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from onnx.reference.op_run import OpRun


def _pads(size, kernel, strides, auto_pad, pads):
    """Паддинги [(before, after), ...] по высоте и ширине."""
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        result = []
        for n, k, s in zip(size, kernel, strides):
            total = max((-(-n // s) - 1) * s + k - n, 0)
            small, big = total // 2, total - total // 2
            result.append((small, big) if auto_pad == "SAME_UPPER" else (big, small))
        return result
    if auto_pad == "VALID" or not pads:
        return [(0, 0), (0, 0)]
    return [(pads[0], pads[2]), (pads[1], pads[3])]


def _windows(x, kernel, strides, pads, fill):
    """Окна формы (N, C, H', W', kh, kw)."""
    if any(p != (0, 0) for p in pads):
        x = np.pad(x, [(0, 0), (0, 0), *pads], constant_values=fill)
    view = sliding_window_view(x, tuple(kernel), axis=(2, 3))
    return view[:, :, :: strides[0], :: strides[1]]


def _require(condition, message):
    if not condition:
        raise NotImplementedError(message)


class Conv(OpRun):
    op_domain = ""

    def _run(self, x, w, b=None, auto_pad=None, dilations=None, group=None,
             kernel_shape=None, pads=None, strides=None):
        _require(x.ndim == 4, "Conv: поддержан только 2D")
        _require((group or 1) == 1, "Conv: group != 1 не поддержан")
        _require(all(d == 1 for d in dilations or [1]), "Conv: dilations не поддержаны")
        kernel, strides = w.shape[2:], strides or [1, 1]
        win = _windows(x, kernel, strides, _pads(x.shape[2:], kernel, strides, auto_pad, pads), 0)
        n, c, h, wd = win.shape[:4]
        flat = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * wd, -1)
        out = (flat @ w.reshape(w.shape[0], -1).T).reshape(n, h, wd, -1).transpose(0, 3, 1, 2)
        if b is not None:
            out = out + b.reshape(1, -1, 1, 1)
        return (out,)


class MaxPool(OpRun):
    op_domain = ""

    def _run(self, x, auto_pad=None, ceil_mode=None, dilations=None, kernel_shape=None,
             pads=None, storage_order=None, strides=None):
        _require(x.ndim == 4, "MaxPool: поддержан только 2D")
        _require(not ceil_mode, "MaxPool: ceil_mode не поддержан")
        _require(all(d == 1 for d in dilations or [1]), "MaxPool: dilations не поддержаны")
        strides = strides or [1, 1]
        pad = _pads(x.shape[2:], kernel_shape, strides, auto_pad, pads)
        return (_windows(x, kernel_shape, strides, pad, -np.inf).max(axis=(4, 5)),)
