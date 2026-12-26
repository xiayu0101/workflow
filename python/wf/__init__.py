"""wf - 一个极简的 Node 式视频流水线框架。

用法（纯代码）::

    from wf import Pipeline
    from wf.nodes import VideoStreamer, ObjectDetector, ObjectTracker, WebDisplay

    p = Pipeline()
    p.add(VideoStreamer("s1", stream="data/demo.mp4"))
    p.add(ObjectDetector("d1", model="models/yolo26n.onnx"))
    p.add(ObjectTracker("t1"))
    p.add(WebDisplay("out"))
    p.connect("s1", "d1").connect("d1", "t1").connect("t1", "out")
    p.start()

Web 编排::

    python run.py      # 浏览器打开 http://127.0.0.1:8000
"""

from .core import Box, Frame, Node, Pipeline, NODE_TYPES, register, FrameHub, hub, logs

__all__ = [
    "Box", "Frame", "Node", "Pipeline", "NODE_TYPES", "register",
    "FrameHub", "hub", "logs",
]
