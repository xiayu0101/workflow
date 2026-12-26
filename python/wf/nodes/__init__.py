"""内置节点集合。load_all() 保证所有节点都被导入并注册。"""

_loaded = False


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    from . import streamers, detectors, trackers, logic, display, sam3, yoloe  # noqa: F401
    _loaded = True


from .streamers import VideoStreamer, ImageStreamer  # noqa: F401,E402
from .detectors import ObjectDetector, COCO  # noqa: F401,E402
from .trackers import ObjectTracker  # noqa: F401,E402
from .logic import FilterNode, FunctionLogic, logic  # noqa: F401,E402
from .display import WebDisplay, ConsoleSink  # noqa: F401,E402
from .sam3 import Sam3Segmenter, set_prompt as set_sam3_prompt  # noqa: F401,E402
from .yoloe import YoloESegmenter, set_prompt as set_yoloe_prompt  # noqa: F401,E402

__all__ = [
    "VideoStreamer", "ImageStreamer", "ObjectDetector", "COCO", "ObjectTracker",
    "FilterNode", "FunctionLogic", "logic", "WebDisplay", "ConsoleSink",
    "Sam3Segmenter", "set_sam3_prompt",
    "YoloESegmenter", "set_yoloe_prompt", "load_all",
]
