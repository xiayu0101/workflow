"""函数式逻辑节点：@logic 把普通函数变成一个节点（灵感来自 CPipe 4.3 的同名装饰器）。

    from wf.nodes import logic

    @logic
    def filter_person(frame):
        frame.boxes = [b for b in frame.boxes if b.label == "person"]
        return frame

函数签名接收 Frame，返回 Frame 或 None。可放在 logic/ 目录下被自动加载。
"""

from __future__ import annotations

import importlib.util
import os
from typing import Callable

from ..core import Frame, Node, register, log


@register
class FilterNode(Node):
    """按类别/置信度过滤检测框。"""

    node_type = "FilterNode"
    node_label = "目标过滤"
    category = "logic"
    params = [
        {"name": "labels", "label": "只保留类别(逗号分隔,空=全部)", "type": "text", "default": ""},
        {"name": "min_conf", "label": "最低置信度", "type": "number", "default": 0.5, "min": 0, "max": 1},
    ]

    def setup(self):
        self.labels = [s.strip() for s in str(self.kwargs.get("labels", "")).split(",") if s.strip()]
        self.min_conf = float(self.kwargs.get("min_conf", 0.5))

    def process(self, frame: Frame) -> Frame:
        frame.boxes = [b for b in frame.boxes
                       if (not self.labels or b.label in self.labels) and b.conf >= self.min_conf]
        return frame


@register
class FunctionLogic(Node):
    """把一个 Python 函数包装成节点（通常由 @logic 自动创建）。"""

    node_type = "FunctionLogic"
    node_label = "自定义函数"
    category = "logic"
    params = [
        {"name": "func", "label": "函数名", "type": "text", "default": "identity"},
    ]

    def setup(self):
        fn = self.kwargs.get("func")
        if callable(fn):
            self.fn = fn
        else:
            self.fn = _FUNCS.get(str(fn), lambda frame: frame)
        self.name = getattr(self.fn, "__name__", self.name)

    def process(self, frame: Frame):
        return self.fn(frame)


_FUNCS: dict = {}


def logic(fn: Callable[[Frame], Frame]) -> Callable:
    """装饰器：把函数注册为 Logic 节点工厂。

    用法::

        @logic
        def my_logic(frame):
            ...
            return frame

        node = my_logic(name="l1")     # 得到 FunctionLogic 实例
    """
    _FUNCS[fn.__name__] = fn

    def factory(name: str = "", **kwargs) -> FunctionLogic:
        return FunctionLogic(name or fn.__name__, func=fn, **kwargs)

    factory.__name__ = fn.__name__
    factory.__wrapped__ = fn
    return factory


def load_logic_dir(path: str) -> int:
    """加载目录下所有 .py 文件，使里面的 @logic 函数被注册。返回加载文件数。"""
    if not os.path.isdir(path):
        return 0
    n = 0
    for fname in sorted(os.listdir(path)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        full = os.path.join(path, fname)
        try:
            spec = importlib.util.spec_from_file_location(f"wf_logic_{fname[:-3]}", full)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            n += 1
            log("INFO", f"加载逻辑文件: {fname}")
        except Exception as exc:
            log("ERROR", f"加载 {fname} 失败: {exc}")
    return n
