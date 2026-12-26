"""纯代码方式使用 WF 框架（不经过网页编排）。

    .venv/Scripts/python.exe examples/quickstart.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wf import Pipeline                     # noqa: E402
from wf.nodes import (                      # noqa: E402
    VideoStreamer, ObjectDetector, ObjectTracker, ConsoleSink, WebDisplay, logic,
)


@logic
def count_boxes(frame):
    """自定义逻辑：把目标数量写进 meta，并只保留置信度 > 0.3 的框。"""
    frame.meta["count"] = len(frame.boxes)
    frame.boxes = [b for b in frame.boxes if b.conf > 0.3]
    return frame


if __name__ == "__main__":
    p = Pipeline()
    p.add(VideoStreamer("s1", stream="data/vtest.avi", loop=True))
    p.add(ObjectDetector("detect", model="models/yolo26n.onnx", async_mode=True))
    p.add(ObjectTracker("track", algorithm="bytetrack"))
    p.add(count_boxes("logic1"))
    p.add(WebDisplay("live", max_width=960))   # WebSocket 通道: live
    p.add(ConsoleSink("console", every=30))

    p.connect("s1", "detect").connect("detect", "track").connect("track", "logic1")
    p.connect("logic1", "live").connect("logic1", "console")

    p.start()
    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        p.stop()
