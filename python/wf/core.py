"""核心抽象：Frame / Box / Node / Pipeline / 节点注册表 / 帧广播中心。

设计目标：简单、可读、可扩展。每个 Node 是独立线程 + 输入队列；
Pipeline 负责按连线把帧投递到下游节点；WebDisplay 节点把帧推给浏览器。
"""

from __future__ import annotations

import asyncio
import importlib
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from queue import Queue, Full
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# 全局日志（Web 页面实时显示）
# ---------------------------------------------------------------------------
logs: deque = deque(maxlen=300)


def log(level: str, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} [{level}] {msg}"
    logs.append(line)
    print(line, flush=True)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Box:
    """一个检测结果框。不同算法可往 extra 里塞任意字段。"""
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def coord(self):
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    def to_dict(self) -> dict:
        return {
            "label": self.label, "conf": round(float(self.conf), 3),
            "x1": int(self.x1), "y1": int(self.y1),
            "x2": int(self.x2), "y2": int(self.y2), "extra": self.extra,
        }


@dataclass
class Frame:
    """在节点之间流转的一帧数据。image 为 BGR numpy 数组。"""
    image: np.ndarray
    boxes: List[Box] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    stream_name: str = ""
    timestamp: float = field(default_factory=time.time)

    def add_box(self, label: str, conf: float, x1, y1, x2, y2, **extra) -> None:
        self.boxes.append(Box(label, conf, x1, y1, x2, y2, extra))

    def boxes_of(self, label: str) -> List[Box]:
        return [b for b in self.boxes if b.label == label]

    def draw(self) -> np.ndarray:
        """返回叠加了检测框的副本（用于网页显示）；带 track_id 时按 ID 着色并标注 #ID。"""
        import cv2
        img = self.image.copy()
        palette = [
            (0, 200, 255), (255, 128, 0), (0, 255, 128), (255, 0, 255),
            (128, 255, 0), (0, 128, 255), (255, 255, 0), (180, 180, 255),
        ]
        for b in self.boxes:
            x1, y1, x2, y2 = b.coord
            tid = b.extra.get("track_id") if isinstance(b.extra, dict) else None
            color = palette[int(tid) % len(palette)] if tid is not None else (0, 200, 255)
            text = (f"#{tid} {b.label} {b.conf:.2f}" if tid is not None
                    else f"{b.label} {b.conf:.2f}")
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, text, (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return img


# ---------------------------------------------------------------------------
# 帧广播中心：Display 节点发布，WebSocket 客户端订阅
# ---------------------------------------------------------------------------
class FrameHub:
    def __init__(self):
        self._subs: Dict[str, set] = {}
        self._async_subs: Dict[str, set] = {}   # channel -> {(loop, asyncio.Queue)}
        self._init_segs: Dict[str, bytes] = {}  # channel -> fMP4 初始化段(ftyp+moov/avcC)
        self._key_reqs: set = set()             # 需要下一帧强制 IDR 的通道（新订阅/重连）
        self._lock = threading.Lock()

    def set_init(self, channel: str, data: bytes) -> None:
        """缓存通道的 fMP4 初始化段，供中途加入的 WebSocket 订阅者补发。"""
        with self._lock:
            self._init_segs[channel] = bytes(data)

    def get_init(self, channel: str) -> bytes:
        with self._lock:
            return self._init_segs.get(channel, b"")

    def clear_init(self, channel: str) -> None:
        with self._lock:
            self._init_segs.pop(channel, None)

    def request_keyframe(self, channel: str) -> None:
        """登记该通道下一帧必须是关键帧：中途加入的客户端只有从 IDR 开始解码才不会花屏。"""
        with self._lock:
            self._key_reqs.add(channel)

    def take_keyframe(self, channel: str) -> bool:
        """编码节点取走并清除关键帧请求（返回 True 表示本帧要编码成 IDR）。"""
        with self._lock:
            if channel in self._key_reqs:
                self._key_reqs.discard(channel)
                return True
            return False

    def subscribe(self, channel: str) -> Queue:
        q: Queue = Queue(maxsize=2)   # 只保留最新帧，避免堆积延迟
        with self._lock:
            self._subs.setdefault(channel, set()).add(q)
        return q

    def unsubscribe(self, channel: str, q: Queue) -> None:
        with self._lock:
            subs = self._subs.get(channel)
            if subs and q in subs:
                subs.discard(q)

    def subscribe_async(self, channel: str, loop) -> "asyncio.Queue":
        """供事件循环侧（WebSocket）订阅：无需为每个连接常驻一个线程。

        队列留 ~2.5 秒余量（fMP4 分片小）：队列满时丢弃单个分片会破坏帧间参考、
        导致整段花屏直到下一个关键帧，所以只在严重积压（客户端长时间收不动）时才丢。
        """
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        with self._lock:
            self._async_subs.setdefault(channel, set()).add((loop, q))
        return q

    def unsubscribe_async(self, channel: str, q: "asyncio.Queue") -> None:
        with self._lock:
            subs = self._async_subs.get(channel)
            if subs:
                for item in list(subs):
                    if item[1] is q:
                        subs.discard(item)
                if not subs:
                    self._async_subs.pop(channel, None)

    def publish(self, channel: str, payload: dict) -> None:
        with self._lock:
            subs = list(self._subs.get(channel, ()))
            async_subs = list(self._async_subs.get(channel, ()))
        for q in subs:
            try:
                q.put_nowait(payload)
            except Full:
                try:
                    q.get_nowait()      # 丢掉旧帧
                    q.put_nowait(payload)
                except Exception:
                    pass
        for loop, q in async_subs:
            def _put(qq=q, pp=payload):
                try:
                    qq.put_nowait(pp)
                except Exception:
                    try:
                        qq.get_nowait()      # 严重积压才丢最旧的一条
                        qq.put_nowait(pp)
                    except Exception:
                        pass
            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:            # 事件循环已关闭
                self.unsubscribe_async(channel, q)


hub = FrameHub()

# ---------------------------------------------------------------------------
# 节点注册表：供 Web 端动态列出可用节点类型与参数
# ---------------------------------------------------------------------------
NODE_TYPES: Dict[str, type] = {}


def register(cls: type) -> type:
    """把一个 Node 子类注册为可在网页上拖拽创建的节点。

    子类需声明类属性 node_type / node_label / category / params。
    params: [{name, label, type, default, options?}, ...]
    """
    NODE_TYPES[cls.node_type] = cls
    return cls


_SENTINEL = object()


class Node:
    """所有节点的基类。子类实现 process(frame) -> frame 或 None（None 表示阻断）。"""

    node_type: str = "Node"
    node_label: str = "节点"
    category: str = "base"
    params: List[dict] = []

    def __init__(self, name: str = "", **kwargs):
        self.name = name or self.node_type
        self.kwargs = dict(kwargs)
        self.queue: Queue = Queue(maxsize=64)
        self.downstream: List["Node"] = []
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self.error: str = ""
        self.frame_count = 0

    # -- 生命周期钩子 ------------------------------------------------------
    def setup(self) -> None:
        pass

    def process(self, frame: Frame) -> Optional[Frame]:
        return frame

    def teardown(self) -> None:
        pass

    # -- 运行时 ------------------------------------------------------------
    def emit(self, frame: Frame) -> None:
        try:
            self.queue.put_nowait(frame)
        except Full:
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(frame)
            except Exception:
                pass

    def link(self, *nodes: "Node") -> "Node":
        for n in nodes:
            if n not in self.downstream:
                self.downstream.append(n)
        return self

    def _run(self) -> None:
        try:
            self.setup()
            log("INFO", f"{self.name} 已启动")
            while self._running:
                try:
                    frame = self.queue.get(timeout=0.2)
                except Exception:
                    continue
                if frame is _SENTINEL:
                    break
                try:
                    out = self.process(frame)
                    self.frame_count += 1
                    if out is not None:
                        for n in self.downstream:
                            n.emit(out)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    log("ERROR", f"{self.name}: {self.error}\n{traceback.format_exc()}")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            log("ERROR", f"{self.name} setup 失败: {self.error}")
        finally:
            try:
                self.teardown()
            except Exception:
                pass
            log("INFO", f"{self.name} 已停止")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"node-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        try:
            self.queue.put_nowait(_SENTINEL)
        except Full:
            pass

    def status(self) -> dict:
        return {
            "name": self.name,
            "type": self.node_type,
            "frames": self.frame_count,
            "error": self.error,
            "queue": self.queue.qsize(),
        }


class SourceNode(Node):
    """源节点：自己产生帧，拥有 _produce 生成器；不需要输入队列。"""
    category = "source"

    def produce(self):
        """子类需实现为生成器，不断 yield Frame。"""
        yield from ()

    def _run(self) -> None:
        try:
            self.setup()
            log("INFO", f"{self.name} 已启动")
            for frame in self.produce():
                if not self._running:
                    break
                for n in self.downstream:
                    n.emit(frame)
                self.frame_count += 1
                time.sleep(0.001)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            log("ERROR", f"{self.name}: {self.error}\n{traceback.format_exc()}")
        finally:
            try:
                self.teardown()
            except Exception:
                pass
            log("INFO", f"{self.name} 已停止")


class Pipeline:
    """一条流水线：节点集合 + 连线关系。支持代码构建与 JSON 配置构建。"""

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[tuple] = []
        self.running = False

    # -- 构建 --------------------------------------------------------------
    def add(self, node: Node) -> "Pipeline":
        if node.name in self.nodes:
            raise ValueError(f"节点名重复: {node.name}")
        self.nodes[node.name] = node
        return self

    def connect(self, src: str, dst: str) -> "Pipeline":
        if src not in self.nodes or dst not in self.nodes:
            raise ValueError(f"连线失败: {src} -> {dst}（节点不存在）")
        self.nodes[src].link(self.nodes[dst])
        self.edges.append((src, dst))
        return self

    @classmethod
    def from_config(cls, cfg: dict) -> "Pipeline":
        """从 Web 编排的 JSON 构建流水线。

        cfg = {
          "nodes": [{"id": "s1", "type": "VideoStreamer", "params": {...}}, ...],
          "edges": [["s1", "d1"], ...]
        }
        """
        from .nodes import load_all           # 延迟导入，避免循环
        load_all()
        p = cls()
        for spec in cfg.get("nodes", []):
            ntype = spec["type"]
            # 旧配置里的独立 H.264 节点映射到统一的 WebDisplay(mode=h264)
            if ntype == "WebDisplayH264":
                params = dict(spec.get("params") or {})
                params.setdefault("mode", "h264")
                if "crf" not in params and "quality" in params:
                    params["crf"] = params.pop("quality")
                spec = {**spec, "type": "WebDisplay", "params": params}
                ntype = "WebDisplay"
            if ntype not in NODE_TYPES:
                raise ValueError(f"未知节点类型: {ntype}")
            node = NODE_TYPES[ntype](name=spec.get("id") or ntype,
                                     **spec.get("params", {}))
            p.add(node)
        for src, dst in cfg.get("edges", []):
            p.connect(src, dst)
        return p

    def to_config(self) -> dict:
        return {
            "nodes": [
                {"id": n.name, "type": n.node_type, "params": n.kwargs}
                for n in self.nodes.values()
            ],
            "edges": [list(e) for e in self.edges],
        }

    # -- 运行 --------------------------------------------------------------
    def start(self) -> None:
        if self.running:
            return
        self.running = True
        log("INFO", f"流水线启动，共 {len(self.nodes)} 个节点")
        for node in self.nodes.values():
            node.start()

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        for node in self.nodes.values():
            node.stop()
        log("INFO", "流水线已停止")

    def status(self) -> dict:
        return {
            "running": self.running,
            "nodes": [n.status() for n in self.nodes.values()],
            "edges": [list(e) for e in self.edges],
        }


def node_types_info() -> List[dict]:
    """给 Web 端列出可用节点及其参数定义。"""
    from .nodes import load_all
    load_all()
    return [
        {
            "type": cls.node_type,
            "label": cls.node_label,
            "category": cls.category,
            "params": cls.params,
        }
        for cls in NODE_TYPES.values()
    ]
