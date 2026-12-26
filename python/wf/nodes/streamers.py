"""输入节点：视频文件 / 摄像头 / RTSP / 单张图片。"""

from __future__ import annotations

import collections
import os
import threading
import time
import cv2
import numpy as np

from ..core import Frame, SourceNode, log, register

# FFmpeg 解码器默认会按 CPU 核数起解码线程，多路流水线并发拉流时极易耗尽资源，
# 表现为 Could not open codec mpeg4 / get_buffer() failed。限制为单线程后并发稳定。
# 如需更高单路吞吐，可用 WF_CV_THREADS 环境变量覆盖。
if hasattr(cv2, "setNumThreads"):
    try:
        cv2.setNumThreads(max(1, int(os.environ.get("WF_CV_THREADS", "1"))))
    except (ValueError, TypeError):
        cv2.setNumThreads(1)

# 实测：多个 cv2.VideoCapture 同时打开同一路 mpeg4 会触发
# Could not open codec mpeg4 / get_buffer() failed，甚至拖垮进程。因此同一视频源
# 全程只保留 1 个解码器。各工作流的「互不干扰」通过每路独立的帧游标实现，而不是
# 各开一个解码器。
_SHARED_IDLE_TTL = max(0.0, float(os.environ.get("WF_CAPTURE_IDLE_TTL", "10")))
# 环形帧缓冲保留的最近帧数：决定新加入/重启的消费者能回看多久（按 15fps 约 2 秒）
_FRAME_BUFFER = max(2, int(os.environ.get("WF_FRAME_BUFFER", "30")))
_CAPTURE_LOCK = threading.Lock()


def _open_capture(src, tries: int = 8):
    for k in range(tries):
        with _CAPTURE_LOCK:
            cap = cv2.VideoCapture(src)
            ok = cap.isOpened()
        if ok:
            # 尽量让驱动只缓存 1 帧（DShow/V4L 生效；MSMF 可能忽略），降低相机→显示的固有延迟
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap
        cap.release()
        time.sleep(0.1 * (k + 1))
    raise RuntimeError(
        f"无法打开视频源: {src}（已重试 {tries} 次；FFmpeg 解码器资源不足）"
    )


class _Consumer:
    """一个 VideoStreamer 的独立播放进度。"""

    def __init__(self, owner: "_SharedCapture"):
        self.owner = owner
        self.cursor = 0
        self.closed = False

    def read(self, timeout: float = 0.5):
        return self.owner.read(self, timeout)

    def close(self):
        if not self.closed:
            self.closed = True
            self.owner.unsubscribe(self)


def _is_live_source(src) -> bool:
    """摄像头/网络流属于实时源：永远只取最新帧；文件源按序播放。"""
    if isinstance(src, int):
        return True
    s = str(src).strip().lower()
    return s.startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://"))


class _SharedCapture:
    """同一视频源一个解码器，配环形帧缓冲；每个消费者按自己的游标独立取帧。

    解码线程按源帧率持续解码并写入缓冲，消费者各自维护 cursor：
      - 文件源：取 cursor+1 帧，保证不漏帧、可变速/循环；
      - 实时源（摄像头/RTSP）：永远取缓冲里最新的一帧，消费端再慢也不会积累
        「采集→显示」的排队延迟（最多滞后 1 个采集周期）。
    全程只有一个 FFmpeg 解码器，避免进程级资源耗尽。
    """

    def __init__(self, src: str, cap, live: bool = False):
        self.src = src
        self.cap = cap
        self.lock = threading.Lock()
        self.refs = 0
        self._idle_timer = None
        self._cond = threading.Condition()
        self._frames = collections.deque()   # [(seq, img.copy())]，长度 <= _FRAME_BUFFER
        self._seq = 0
        self._stop = threading.Event()
        self.live = bool(live)
        with self.lock:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
        self.source_fps = fps if 0 < fps <= 120 else 25.0
        self._delay = 1.0 / self.source_fps
        self._thread = threading.Thread(
            target=self._decode_loop, daemon=True, name=f"wf-decode-{src}")
        self._thread.start()

    def _decode_loop(self):
        while not self._stop.is_set():
            with self.lock:
                if self._stop.is_set():
                    break
                ok, img = self.cap.read()
                if not ok or img is None:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, img = self.cap.read()
            if not ok or img is None:
                self._stop.wait(0.05)
                continue
            frame = img.copy()     # FFmpeg 后端会复用内部缓冲，必须拷贝
            with self._cond:
                self._seq += 1
                self._frames.append((self._seq, frame))
                while len(self._frames) > _FRAME_BUFFER:
                    self._frames.popleft()
                self._cond.notify_all()
            self._stop.wait(self._delay)

    def subscribe(self) -> _Consumer:
        c = _Consumer(self)
        with self._cond:
            # 新加入/重启的消费者从缓冲最旧一帧开始，与正在播放的其他路错开进度，
            # 不会出现「停掉一路再启动，画面和另一路锁成同一帧」。
            c.cursor = (self._frames[0][0] - 1) if self._frames else self._seq
        with _SHARED_LOCK:
            self.refs += 1
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
        return c

    def unsubscribe(self, c: _Consumer) -> None:
        with _SHARED_LOCK:
            self.refs = max(0, self.refs - 1)
        _release_shared(self)

    def read(self, c: _Consumer, timeout: float = 0.5):
        """返回 (序号, 帧拷贝)；只按该消费者自己的游标推进，不影响其他人。"""
        with self._cond:
            if not self._frames or self._frames[-1][0] <= c.cursor:
                self._cond.wait(timeout=timeout)
            if not self._frames or self._frames[-1][0] <= c.cursor:
                return c.cursor, None
            if self.live:
                # 实时源：直接取最新帧并跳过积压，延迟恒定在一个采集周期内
                seq, img = self._frames[-1]
                c.cursor = seq
                return seq, img.copy()
            target = c.cursor + 1
            picked = None
            for seq, img in self._frames:
                if seq >= target:
                    picked = (seq, img)
                    break
            if picked is None:      # 落后超过缓冲范围，从最旧可用帧续上
                picked = self._frames[0]
            c.cursor = picked[0]
            return picked[0], picked[1].copy()

    def get(self, prop):
        with self.lock:
            return self.cap.get(prop)

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        try:
            if self._thread.is_alive() and self._thread is not threading.current_thread():
                self._thread.join(timeout=1.0)
        except Exception:
            pass
        with self.lock:
            try:
                self.cap.release()
            except Exception:
                pass


_SHARED_LOCK = threading.Lock()
_SHARED: dict = {}


def _expire_shared(obj: _SharedCapture) -> None:
    with _SHARED_LOCK:
        if obj.refs > 0 or _SHARED.get(obj.src) is not obj:
            return
        _SHARED.pop(obj.src, None)
    obj.close()
    log("INFO", f"共享解码器已释放: {obj.src}")


def _acquire_shared(src):
    key = str(src)
    live = _is_live_source(src)
    with _SHARED_LOCK:
        obj = _SHARED.get(key)
        if obj is None:
            obj = _SharedCapture(key, _open_capture(src), live=live)
            _SHARED[key] = obj
            kind = "实时源取最新帧" if obj.live else f"缓冲 {_FRAME_BUFFER} 帧"
            log("INFO", f"创建共享解码器: {key} (源帧率 {obj.source_fps:.1f} fps, {kind})")
    return obj.subscribe()


def _release_shared(obj) -> None:
    if obj is None:
        return
    with _SHARED_LOCK:
        if obj.refs > 0:
            return
        if _SHARED_IDLE_TTL <= 0:
            _SHARED.pop(obj.src, None)
            obj.close()
            return
        if obj._idle_timer is not None:
            return
        timer = threading.Timer(_SHARED_IDLE_TTL, _expire_shared, args=(obj,))
        timer.daemon = True
        obj._idle_timer = timer
        timer.start()


@register
class VideoStreamer(SourceNode):
    """从视频文件、摄像头或网络流拉帧。"""

    node_type = "VideoStreamer"
    node_label = "视频拉流"
    category = "source"
    params = [
        {"name": "stream", "label": "视频源(路径/摄像头ID/RTSP)", "type": "text",
         "default": "data/demo.mp4"},
        {"name": "fps", "label": "播放帧率(0=按源文件帧率)", "type": "number", "default": 0, "min": 0},
        {"name": "process_frame_interval", "label": "隔帧处理(每N帧取1帧)", "type": "number",
         "default": 1, "min": 1},
        {"name": "loop", "label": "循环播放", "type": "bool", "default": True},
        {"name": "width", "label": "缩放宽度(0=原尺寸)", "type": "number", "default": 0, "min": 0},
    ]

    def setup(self):
        src = self.kwargs.get("stream", "0")
        try:
            src = int(src)                      # 摄像头 ID
        except (ValueError, TypeError):
            src = str(src)
        self._consumer = _acquire_shared(src)
        self._source = self._consumer.owner
        self.interval = max(1, int(self.kwargs.get("process_frame_interval", 1)))
        asked = float(self.kwargs.get("fps", 0))
        # 0 = 按源文件帧率播放；填数值则覆盖（低于源帧率会抽帧，高于源帧率受解码上限约束）
        self.fps_cap = asked if asked > 0 else self._source.source_fps
        self.loop = bool(self.kwargs.get("loop", True))   # 循环由共享解码线程统一控制
        self.width = int(self.kwargs.get("width", 0))
        self._idx = 0
        w = int(self._source.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._source.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._src_w, self._src_h = w, h          # 源分辨率，写入 Frame.meta 供画面参数显示
        self._src_fps = float(getattr(self._source, "source_fps", 0.0) or 0.0)
        log("INFO", f"{self.name}: 打开流 {src} ({w}x{h}) 播放帧率 {self.fps_cap:.1f} fps"
                    f" [共享解码器 ×{self._source.refs}]")

    def produce(self):
        last = 0.0
        while self._running:
            seq, img = self._consumer.read()
            if img is None:
                continue
            t_cap = time.time()      # 读到帧（相机输出）的时刻 = 端到端延迟起点，早于缩放与帧率节流
            idx = self._idx
            self._idx += 1
            if idx % self.interval:
                continue
            if self.width and img.shape[1] != self.width:
                r = self.width / img.shape[1]
                img = cv2.resize(img, (self.width, int(img.shape[0] * r)))
            if self.fps_cap:
                wait = 1.0 / self.fps_cap - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
            last = time.time()
            yield Frame(image=img, stream_name=str(self.kwargs.get("stream", "")),
                        timestamp=t_cap,
                        meta={"src_w": self._src_w, "src_h": self._src_h,
                              "src_fps": round(self._src_fps, 1)})

    def teardown(self):
        c = getattr(self, "_consumer", None)
        if c is not None:
            c.close()
        self._consumer = None
        self._source = None


@register
class ImageStreamer(SourceNode):
    """把一张图片作为单帧输入（适合测试算法节点）。"""

    node_type = "ImageStreamer"
    node_label = "图片输入"
    category = "source"
    params = [
        {"name": "image", "label": "图片路径", "type": "text", "default": "data/demo.jpg"},
    ]

    def setup(self):
        path = str(self.kwargs.get("image", ""))
        self.image = cv2.imread(path)
        if self.image is None:
            raise RuntimeError(f"无法读取图片: {path}")
        self._sent = False
        self._src_h, self._src_w = self.image.shape[:2]

    def produce(self):
        yield Frame(image=self.image.copy(), stream_name="image",
                    meta={"src_w": self._src_w, "src_h": self._src_h})
        while self._running:
            time.sleep(0.5)                 # 保持节点存活

    def status(self):
        s = super().status()
        return s
