"""自定义逻辑示例：run.py 启动时自动加载。

函数用 @logic 装饰后，可在网页上通过 FunctionLogic 节点引用（函数名即 func 参数）。
"""
from wf.nodes import logic


@logic
def count_targets(frame):
    """统计目标数量写入 meta，可用于后续上报节点。"""
    frame.meta["target_count"] = len(frame.boxes)
    return frame


@logic
def keep_confident(frame):
    """只保留置信度 >= 0.5 的目标。"""
    frame.boxes = [b for b in frame.boxes if b.conf >= 0.5]
    return frame
