"""输出节点：网页实时可视化（JPEG / H.264 二选一）+ 控制台打印。

`WebDisplay` 是唯一的网页显示节点，通过「显示方式」`mode` 选择：
  - `jpeg`：每帧 base64 JPEG，端到端延迟最低，带宽约 8.6 Mbps（640x480@25fps）
  - `h264`：逐帧分片 MP4(fMP4)，带宽约 0.56~0.89 Mbps，浏览器 MSE 硬解
右侧参数面板按显示方式只展示对应参数（`when` 字段由前端识别）。
"""

from __future__ import annotations

import base64
import collections
import io
import time
from fractions import Fraction
import cv2
import numpy as np

from ..core import Frame, Node, hub, log, register


PTS_SCALE = 90000     # H.264 细粒度时间基 1/90000s：帧时间戳按真实采集间隔打点不累积漂移


def _encode(frame: Frame, max_width: int = 960, quality: int = 80,
            fps: float | None = None) -> tuple[str, int, int]:
    """返回 (base64 JPEG, 输出宽, 输出高)；编码失败返回 ("", 0, 0)。"""
    img = frame.draw()
    if max_width and img.shape[1] > max_width:
        r = max_width / img.shape[1]
        img = cv2.resize(img, (int(max_width), int(img.shape[0] * r)))
    if fps is not None:
        # 缩放后叠加，保证字号不受 max_width 影响
        cv2.rectangle(img, (6, 6), (132, 34), (0, 0, 0), -1)
        cv2.putText(img, f"FPS: {fps:.1f}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 80), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return "", 0, 0
    return (base64.b64encode(buf.tobytes()).decode("ascii"),
            int(img.shape[1]), int(img.shape[0]))


def _calc_fps(times: collections.deque, now: float) -> float:
    times.append(now)
    # 至少留 2 个样本：推流间隔 >1 秒（如 interval=2）时也能算出真实低帧率，而不是 0.0
    while len(times) > 2 and now - times[0] > 1.0:
        times.popleft()
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    return (len(times) - 1) / span if span > 0 else 0.0


def _frame_meta(frame: Frame) -> dict:
    """透传上游写入 Frame.meta 的显示参数：源分辨率/源帧率、检测耗时/检测帧率/框龄。"""
    m = frame.meta or {}
    out = {}
    if m.get("src_w") and m.get("src_h"):
        out["src_width"] = int(m["src_w"])
        out["src_height"] = int(m["src_h"])
    if m.get("src_fps"):
        out["src_fps"] = round(float(m["src_fps"]), 1)
    for k in ("det_ms", "det_fps", "det_age_ms"):
        if m.get(k) is not None:
            out[k] = round(float(m[k]), 1)
    if m.get("sam3"):
        out["sam3"] = m["sam3"]
    if m.get("yoloe"):
        out["yoloe"] = m["yoloe"]
    return out


def _meta_payload(channel: str, frame: Frame, fps: float, codec: str,
                  width: int = 0, height: int = 0, kbps: float = 0.0,
                  now: float | None = None, enc_ms: float = 0.0,
                  extra: dict | None = None) -> dict:
    now = time.time() if now is None else now
    payload = {
        "type": "meta",
        "codec": codec,
        "channel": channel,
        "stream": frame.stream_name,
        "boxes": [b.to_dict() for b in frame.boxes],
        "ts": frame.timestamp,
        "fps": round(fps, 1),
        "width": width,
        "height": height,
        "kbps": round(kbps, 1),
        # 采集 → 该节点完成编码/推流的处理耗时(ms)，不含网络与浏览器解码
        "proc_ms": round(max(0.0, (now - frame.timestamp) * 1000.0), 1),
        "enc_ms": round(enc_ms, 1),          # 其中编码本身耗时(ms)
    }
    if extra:
        payload.update(extra)
    return payload


@register
class WebDisplay(Node):
    """把推理结果实时推到网页；显示方式 jpeg / h264 二选一。"""

    node_type = "WebDisplay"
    node_label = "网页显示"
    category = "sink"
    params = [
        {"name": "mode", "label": "显示方式", "type": "select",
         "options": ["jpeg", "h264"], "default": "jpeg"},
        {"name": "max_width", "label": "最大宽度", "type": "number", "default": 960, "min": 160},
        {"name": "interval", "label": "推流间隔(秒)", "type": "number", "default": 0.0, "min": 0},
        # JPEG 专属
        {"name": "jpeg_quality", "label": "JPEG质量", "type": "number",
         "default": 80, "min": 10, "max": 100, "when": {"mode": "jpeg"}},
        {"name": "show_fps", "label": "画面显示帧率", "type": "bool",
         "default": False, "when": {"mode": "jpeg"}},
        # H.264 专属
        {"name": "fps", "label": "编码帧率(0=按源)", "type": "number",
         "default": 0, "min": 0, "max": 60, "when": {"mode": "h264"}},
        {"name": "crf", "label": "画质(CRF,越小越清晰)", "type": "number",
         "default": 26, "min": 18, "max": 40, "when": {"mode": "h264"}},
        {"name": "gop", "label": "关键帧间隔(帧)", "type": "number",
         "default": 25, "min": 1, "max": 250, "when": {"mode": "h264"}},
        {"name": "hw", "label": "优先GPU编码(NVENC,延迟略高)", "type": "bool",
         "default": False, "when": {"mode": "h264"}},
        {"name": "channel", "label": "通道名(留空=节点名)", "type": "text", "default": ""},
    ]

    def setup(self):
        self.mode = str(self.kwargs.get("mode", "jpeg")).lower()
        if self.mode not in ("jpeg", "h264"):
            log("WARN", f"{self.name}: 未知显示方式 {self.mode}，改用 jpeg")
            self.mode = "jpeg"
        # 兼容旧配置：原 WebDisplay 用 quality 表示 JPEG 质量，原 WebDisplayH264 用 quality 表示 CRF
        legacy_quality = self.kwargs.get("quality")
        self.max_width = int(self.kwargs.get("max_width", 960))
        self.interval = float(self.kwargs.get("interval", 0))
        self.channel = str(self.kwargs.get("channel") or self.name)
        self._last = 0.0
        self._times = collections.deque(maxlen=120)
        self._bytes = collections.deque()      # (时间, 字节数)，用于估算输出码流

        self.jpeg_quality = int(self.kwargs.get(
            "jpeg_quality", legacy_quality if legacy_quality is not None else 80))
        self.show_fps = bool(self.kwargs.get("show_fps", False))

        self.target_fps = float(self.kwargs.get("fps", 0))
        self.crf = int(self.kwargs.get("crf", legacy_quality if legacy_quality is not None else 26))
        self.gop = max(1, int(self.kwargs.get("gop", 25)))
        self.hw = bool(self.kwargs.get("hw", False))
        self._av = None
        self._muxer = self._stream = self._buf = None
        self._enc_key = None
        self._pts = -1
        self._pts_t0 = None
        self._last_cap_t = None       # 上一帧采集时刻，用于检测睡醒/断流造成的时间跳变
        self._enc_fps = None
        self._codec_name = ""
        if self.mode == "h264":
            try:
                import av                          # PyAV 自带 FFmpeg，无需外部 ffmpeg
                self._av = av
            except ImportError as exc:
                log("WARN", f"{self.name}: PyAV 不可用（pip install av），H.264 无法编码: {exc}")
        log("INFO", f"{self.name}: 网页显示已就绪 (方式={self.mode}, 通道 {self.channel})")

    # -- H.264 / 分片 MP4 ---------------------------------------------------
    def _init_encoder(self, w: int, h: int, fps: int):
        """按尺寸/帧率创建逐帧分片 MP4(fMP4) 编码器；NVENC 失败自动回退 libx264。"""
        av = self._av
        key = (w, h, fps)
        if self._enc_key == key and self._muxer is not None:
            return True
        self._close_encoder()
        order = (["h264_nvenc", "libx264"] if self.hw else ["libx264"])
        for name in order:
            try:
                buf = io.BytesIO()
                muxer = av.open(buf, mode="w", format="mp4", options={
                    "movflags": "+frag_keyframe+empty_moov+default_base_moof+frag_every_frame",
                })
                if name == "h264_nvenc":
                    opts = {"tune": "ll", "preset": "p4", "rc": "vbr",
                            "cq": str(self.crf), "bf": "0", "g": str(self.gop)}
                else:
                    opts = {"tune": "zerolatency", "preset": "ultrafast",
                            "crf": str(self.crf), "bf": "0", "g": str(self.gop)}
                stream = muxer.add_stream(name, rate=fps, options=opts)
                # 1/90000 细粒度时间基（x264 默认按 1/fps 量化，40.5ms 的真实帧间隔会被
                # 舍入成 40/80ms 交替，媒体时钟与真实时间产生锯齿，缓冲时大时小）
                stream.cctx.time_base = Fraction(1, PTS_SCALE)
                stream.cctx.width = w
                stream.cctx.height = h
                stream.cctx.pix_fmt = "yuv420p"
                stream.cctx.max_b_frames = 0
                self._buf, self._muxer, self._stream = buf, muxer, stream
                self._enc_key, self._pts, self._codec_name = key, -1, name
                self._pts_t0 = None
                log("INFO", f"{self.name}: H.264 编码器 {name} 已加载 "
                            f"({w}x{h}@{fps}, GOP={self.gop}, 质量={self.crf})")
                return True
            except Exception as exc:
                log("WARN", f"{self.name}: 编码器 {name} 初始化失败: {type(exc).__name__}: {exc}")
                try:
                    muxer.close()
                except Exception:
                    pass
        return False

    def _track_bitrate(self, nbytes: int, now: float) -> float:
        """按最近约 2 秒的推流字节数估算码流(kbps)，含 base64 膨胀后的实际线上字节。"""
        self._bytes.append((now, max(0, int(nbytes))))
        while len(self._bytes) > 2 and now - self._bytes[0][0] > 2.0:
            self._bytes.popleft()
        if len(self._bytes) < 2:
            return 0.0
        span = now - self._bytes[0][0]
        if span <= 0.05:
            return 0.0
        total = sum(n for _, n in self._bytes)
        return total * 8.0 / 1000.0 / span

    def _close_encoder(self):
        if self._muxer is not None:
            try:
                self._muxer.close()
            except Exception:
                pass
        self._muxer = self._stream = self._buf = None
        self._enc_key = None

    def _encode_h264(self, img: np.ndarray, fps: int, t_cap: float | None = None,
                     force_key: bool = False) -> bytes:
        """返回一帧 fMP4 数据：首帧 ftyp+moov(init)，后续每帧 moof+mdat(media)。"""
        if self._av is None:
            return b""
        h, w = img.shape[:2]
        if not self._init_encoder(w, h, fps):
            return b""
        f = self._av.VideoFrame.from_ndarray(img, format="bgr24")
        # 时间戳按真实采集时刻打点（而非固定 fps 逐帧 +1）：相机实际帧率常与标称 25fps 差
        # 1~3%，按固定 25fps 计数会让媒体时钟比真实时间快，浏览器每几秒把缓冲播空一次而卡顿，
        # 期间还会出现丢帧。按采集时间打点后，媒体时长与真实时间一致，缓冲稳定在 1~2 帧。
        if t_cap is not None:
            if self._pts_t0 is None:
                self._pts_t0 = t_cap
            pts = int(round((t_cap - self._pts_t0) * PTS_SCALE))
            if pts <= self._pts:
                pts = self._pts + 1          # 保证严格递增，防止时钟回拨/同毫秒帧
        else:
            pts = self._pts + 1
        f.pts = pts
        self._pts = pts
        if force_key:
            # 新订阅者/重连客户端必须从 IDR 开始解码，否则第一秒全是花屏
            from av.video.frame import PictureType
            f.pict_type = PictureType.I
        self._muxer.mux(self._stream.encode(f))
        data = self._buf.getvalue()
        self._buf.seek(0)
        self._buf.truncate(0)
        if data[4:8] == b"ftyp":
            hub.set_init(self.channel, data)
        return data

    def _process_h264(self, frame: Frame, fps: float, now: float | None = None):
        if self._av is None:
            return None
        img = frame.draw()
        if self.max_width and img.shape[1] > self.max_width:
            r = self.max_width / img.shape[1]
            img = cv2.resize(img, (self.max_width, int(img.shape[0] * r)))
        h, w = img.shape[:2]
        # yuv420p 要求宽高为偶数
        w, h = w - w % 2, h - h % 2
        if w < 16 or h < 16:
            return None
        # 编码帧率只在首帧锁定一次；瞬时 FPS 抖动不能重建编码器，否则会反复丢首帧 IDR
        if self._enc_fps is None:
            self._enc_fps = max(1, min(60, int(round(self.target_fps or fps or 25))))
        # 采集时间跳变（系统休眠唤醒、相机断流/重启、系统时钟调整）：旧编码器的时间轴已断开，
        # 继续沿用会让 MSE 出现几十秒的间隙或时间倒流而花屏/卡死；重建编码器发新 init 段，
        # 浏览器收到新的 ftyp+moov 会自动换新 MediaSource，从干净的时间轴重新开始。
        t_cap = frame.timestamp
        if self._last_cap_t is not None:
            gap = t_cap - self._last_cap_t
            if gap > 0.8 or gap < 0:
                log("INFO", f"{self.name}: 采集时间跳变 {gap:.1f}s，重建编码器（新时间轴）")
                self._close_encoder()
        self._last_cap_t = t_cap
        force_key = hub.take_keyframe(self.channel)
        t_enc = time.perf_counter()
        data = self._encode_h264(img[:, :w], self._enc_fps, t_cap, force_key=force_key)
        enc_ms = (time.perf_counter() - t_enc) * 1000.0
        if not data:
            return None
        now = time.time()          # 编码完成时刻，proc_ms 才包含编码耗时
        kbps = self._track_bitrate(len(data), now)
        # 元数据与视频帧同通道按序发布：前端先更新 boxes/fps，再 appendBuffer
        hub.publish(self.channel, _meta_payload(self.channel, frame, fps, "h264", w, h,
                                                kbps=kbps, now=now, enc_ms=enc_ms,
                                                extra=_frame_meta(frame)))
        hub.publish(self.channel, data)
        return None

    # -- 统一入口 -----------------------------------------------------------
    def process(self, frame: Frame):
        now = time.time()
        if self.interval and now - self._last < self.interval:
            return None
        self._last = now
        fps = _calc_fps(self._times, now)
        if self.mode == "h264":
            return self._process_h264(frame, fps, now)
        t_enc = time.perf_counter()
        img_b64, out_w, out_h = _encode(frame, self.max_width, self.jpeg_quality,
                                        fps if self.show_fps else None)
        enc_ms = (time.perf_counter() - t_enc) * 1000.0
        now = time.time()          # 编码完成时刻，proc_ms 才包含 JPEG 编码耗时
        kbps = self._track_bitrate(len(img_b64), now)
        payload = {
            "type": "frame",
            "codec": "jpeg",
            "channel": self.channel,
            "image": img_b64,
            "stream": frame.stream_name,
            "boxes": [b.to_dict() for b in frame.boxes],
            "ts": frame.timestamp,
            "fps": round(fps, 1),
            "width": out_w,
            "height": out_h,
            "kbps": round(kbps, 1),
            "proc_ms": round(max(0.0, (now - frame.timestamp) * 1000.0), 1),
            "enc_ms": round(enc_ms, 1),
        }
        payload.update(_frame_meta(frame))
        hub.publish(self.channel, payload)
        return None                       # 终点节点，不再向下传递

    def teardown(self):
        self._close_encoder()
        hub.clear_init(self.channel)


@register
class ConsoleSink(Node):
    """在终端打印检测结果（调试用）。"""

    node_type = "ConsoleSink"
    node_label = "终端输出"
    category = "sink"
    params = [
        {"name": "every", "label": "每N帧打印一次", "type": "number", "default": 30, "min": 1},
    ]

    def setup(self):
        self.every = max(1, int(self.kwargs.get("every", 30)))

    def process(self, frame: Frame):
        if self.frame_count % self.every == 0:
            names = [f"{b.label}:{b.conf:.2f}" for b in frame.boxes]
            print(f"[{self.name}] frame={self.frame_count} boxes={names}", flush=True)
        return None
