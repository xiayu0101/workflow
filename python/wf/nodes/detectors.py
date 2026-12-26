"""目标检测节点：只暴露「模型路径」一个入口，格式由扩展名自动判定。

模型格式不再作为用户参数——选好模型文件后扩展名即唯一决定运行时——
  .onnx → cv2.dnn（失败回退 onnxruntime）、.mnn → MNN.Interpreter、
  .pt → ultralytics（YOLOv8~26、RT-DETR）、.engine → TensorRT、
  .pth / 型号名（nano/small/base/large）→ rfdetr、.xml → Haar 级联。
运行时（self.backend）只作为内部实现细节，不再混在参数下拉框里；
模型或依赖缺失时自动降级内置 Haar 级联并写 WARN 日志，保证链路不断。
onnx / mnn 共用同一套输出解析：YOLO 原始 (N,4+nc)、
YOLO26/RT-DETR 最终检测 (N,6)、DETR 双张量 (pred_logits + pred_boxes)。
"""
from __future__ import annotations

import collections
import copy
import os
import threading
import time
from queue import Empty, Full, Queue

import cv2
import numpy as np

from ..core import Box, Frame, Node, log, register

# 异步模式下缓存检测框的有效期（秒）：超过则不再叠加，避免检测线程卡住时残留旧框
_BOX_MAX_AGE = 1.5

# ONNX 模型未自带类别名时，默认按 COCO 80 类解释输出
COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# DETR 系列（RT-DETR / RF-DETR）常输出 COCO 91 槽位，索引即 COCO 原始 category_id（稀疏）
COCO_CATEGORY_ID_TO_NAME = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow",
    22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe", 27: "backpack",
    28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee",
    35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}


@register
class ObjectDetector(Node):
    """对每帧做目标检测，把结果写入 frame.boxes（供显示/过滤/自定义逻辑消费）。"""

    node_type = "ObjectDetector"
    node_label = "目标检测"
    category = "algorithm"
    params = [
        {"name": "model", "label": "模型路径", "type": "text",
         "default": "models/yolo26n.onnx", "picker": "model"},
        {"name": "labels", "label": "类别(空=COCO)", "type": "text", "default": ""},
        {"name": "conf", "label": "置信度", "type": "number", "default": 0.25, "min": 0, "max": 1},
        {"name": "iou", "label": "NMS IoU", "type": "number", "default": 0.45, "min": 0, "max": 1},
        {"name": "imgsz", "label": "输入尺寸", "type": "number", "default": 640, "min": 160},
        {"name": "async_mode", "label": "异步检测(不阻塞画面)", "type": "bool", "default": True},
    ]
    # RF-DETR 型号 → 类名（model 填型号名或 .pth 权重路径）
    RFDETR_CLASSES = {"nano": "RFDETRNano", "small": "RFDETRSmall",
                      "base": "RFDETRBase", "large": "RFDETRLarge"}

    # 模型扩展名 → 内部运行时（.xml 仅作级联兜底；格式由扩展名自动判定，无 format 参数）
    FORMAT_BACKENDS = {
        ".onnx": "onnx", ".mnn": "mnn", ".pt": "ultralytics",
        ".engine": "tensorrt", ".pth": "rfdetr", ".xml": "haar",
    }

    # -- 初始化 ------------------------------------------------------------
    def setup(self):
        self.model_path = str(self.kwargs.get("model") or "").strip()
        ext = os.path.splitext(self.model_path)[1].lower()
        # RF-DETR 型号名（nano/small/base/large）视为 .pth 格式
        if not ext and self.model_path.lower() in self.RFDETR_CLASSES:
            ext = ".pth"
        runtime = self.FORMAT_BACKENDS.get(ext)
        if runtime:
            self.backend = runtime
            self.model_format = ext.lstrip(".")
        else:
            # 无模型路径或扩展名无法识别：回退内置 Haar 级联，保证链路不断
            self.backend = "haar"
            self.model_format = "auto"
            if self.model_path:
                log("WARN", f"{self.name}: 无法识别模型格式 {ext or '(无扩展名)'}，改用 Haar 级联")
        log("INFO", f"{self.name}: 模型格式 {self.model_format} → 运行时 {self.backend}")
        self.conf = float(self.kwargs.get("conf", 0.25))
        self.iou = float(self.kwargs.get("iou", 0.45))
        self.imgsz = max(160, int(self.kwargs.get("imgsz", 640)))
        custom = [s.strip() for s in str(self.kwargs.get("labels", "")).split(",") if s.strip()]
        self.labels = custom or COCO
        self._custom_labels = bool(custom)
        self.net = self.yolo = self.cascade = self.rfdetr = None
        self.ort_sess = self.ort_input = None
        self.mnn_interp = self.mnn_session = self.mnn_input = None
        self.haar_label = "face"
        if self.backend == "ultralytics":
            self._setup_ultralytics()
        elif self.backend == "tensorrt":
            self._setup_tensorrt()
        elif self.backend == "rfdetr":
            self._setup_rfdetr()
        elif self.backend == "mnn":
            self._setup_mnn()
        elif self.backend == "onnx":
            self._setup_onnx()
        else:
            self._setup_haar()

        # 异步旁路：主链路不等待推理，按摄像头/视频源原始帧率输出；
        # 后台线程只检最新一帧，检出结果缓存后叠加到后续帧上。
        self.async_mode = bool(self.kwargs.get("async_mode", True)) and (
            self.cascade is not None or self.yolo is not None
            or self.net is not None or self.ort_sess is not None
            or self.mnn_interp is not None or self.rfdetr is not None
        )
        self._pending: Queue = Queue(maxsize=1)
        self._boxes_lock = threading.Lock()
        self._latest_boxes: list = []
        self._latest_size = None
        self._boxes_ts = 0.0
        # 检测耗时 / 检测频率（供画面参数浮层显示，异步线程写入、主链路读取）
        self._det_times = collections.deque(maxlen=120)
        self._det_ms = 0.0
        self._det_fps = 0.0
        self._stop_evt = threading.Event()
        self._det_thread = None
        if self.async_mode:
            self._det_thread = threading.Thread(
                target=self._detect_loop, daemon=True, name=f"det-{self.name}")
            self._det_thread.start()
            log("INFO", f"{self.name}: 异步检测已启用（画面保持源帧率，检测结果异步叠加）")

    def _fallback(self, reason: str):
        """模型/依赖缺失时降级为级联检测，链路不中断。"""
        log("WARN", f"{self.name}: {reason}，改用内置 Haar 级联")
        self.backend = "haar"
        self.model_format = "xml"
        self._setup_haar()

    def _setup_haar(self):
        path = self.model_path
        if not (path.lower().endswith(".xml") and os.path.isfile(path)):
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError(f"级联分类器加载失败: {path}")
        self.cascade = cascade
        self.haar_label = "face" if "face" in os.path.basename(path).lower() else "object"
        log("INFO", f"{self.name} 级联检测已就绪: {os.path.basename(path)}")

    def _setup_onnx(self):
        if not self.model_path or not os.path.isfile(self.model_path):
            self._fallback(f"ONNX 模型不存在: {self.model_path or '(未填写)'}")
            return
        try:
            self.net = cv2.dnn.readNetFromONNX(self.model_path)
            log("INFO", f"{self.name} ONNX(cv2.dnn) 已加载: {self.model_path} "
                        f"(输入 {self.imgsz}, 类别 {len(self.labels)})")
            return
        except Exception as exc:
            # cv2.dnn 不支持的算子（如 RF-DETR ONNX 中的 BOOL 常量）回退 onnxruntime
            try:
                import onnxruntime as ort
                self.ort_sess = ort.InferenceSession(
                    self.model_path, providers=["CPUExecutionProvider"])
                self.ort_input = self.ort_sess.get_inputs()[0].name
                log("INFO", f"{self.name} ONNX(onnxruntime 回退) 已加载: {self.model_path} "
                            f"(输入 {self.imgsz}, 类别 {len(self.labels)})")
                return
            except Exception as exc2:
                self._fallback(f"ONNX 加载失败: cv2.dnn {type(exc).__name__}: {exc}; "
                               f"onnxruntime {type(exc2).__name__}: {exc2}")

    def _setup_ultralytics(self):
        if not self.model_path or not os.path.isfile(self.model_path):
            self._fallback(f"模型文件不存在: {self.model_path or '(未填写)'}")
            return
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(self.model_path)
            log("INFO", f"{self.name} ultralytics 已加载: {self.model_path}")
        except Exception as exc:
            self._fallback(f"ultralytics 不可用: {type(exc).__name__}: {exc}")

    def _setup_mnn(self):
        """MNN 格式：pip install MNN（自带 MNN.tools.mnnconvert，可从 ONNX 转换）。"""
        if not self.model_path or not os.path.isfile(self.model_path):
            self._fallback(f"MNN 模型不存在: {self.model_path or '(未填写)'}")
            return
        try:
            import MNN
            self.mnn_interp = MNN.Interpreter(self.model_path)
            self.mnn_session = self.mnn_interp.createSession()
            self.mnn_input = self.mnn_interp.getSessionInput(self.mnn_session)
            shape = tuple(self.mnn_input.getShape())
            log("INFO", f"{self.name} MNN 已加载: {self.model_path} (输入 {shape})")
        except Exception as exc:
            self._fallback(f"MNN 加载失败(需 pip install MNN): {type(exc).__name__}: {exc}")

    def _setup_tensorrt(self):
        """TensorRT .engine：由 ultralytics 加载（自带前后处理与类别名）。"""
        if not self.model_path or not os.path.isfile(self.model_path):
            self._fallback(f"engine 模型不存在: {self.model_path or '(未填写)'}")
            return
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(self.model_path)
            log("INFO", f"{self.name} TensorRT engine 已加载: {self.model_path}")
        except Exception as exc:
            self._fallback(
                f"engine 加载失败（需与 CUDA 匹配的 TensorRT 运行时，Windows 见 README）: "
                f"{type(exc).__name__}: {exc}")

    def _setup_rfdetr(self):
        """加载 RF-DETR：model 可填 nano/small/base/large 或 .pth 权重路径。"""
        try:
            from rfdetr import RFDETRNano, RFDETRSmall, RFDETRBase, RFDETRLarge
        except Exception as exc:
            self._fallback(f"rfdetr 不可用(需 pip install rfdetr): {type(exc).__name__}: {exc}")
            return
        cls_map = {"nano": RFDETRNano, "small": RFDETRSmall,
                   "base": RFDETRBase, "large": RFDETRLarge}
        p = self.model_path.strip().lower()
        kw = {}
        if p.endswith(".pth") and os.path.isfile(self.model_path):
            kw["pretrain_weights"] = self.model_path
            kind = next((k for k in cls_map if k in p), "base")
        else:
            kind = next((k for k in cls_map if k in p), "nano")
        # RF-DETR 要求分辨率能被 56 整除
        res = max(56, int(round(self.imgsz / 56.0)) * 56)
        try:
            self.rfdetr = cls_map[kind](resolution=res, **kw)
            log("INFO", f"{self.name} RF-DETR 已加载: {kind} (分辨率 {res})")
        except Exception as exc:
            self._fallback(f"RF-DETR 加载失败: {type(exc).__name__}: {exc}")

    # -- 推理 --------------------------------------------------------------
    def process(self, frame: Frame) -> Frame:
        if not self.async_mode:
            return self._detect_sync(frame)

        # 1) 把最近一次检测结果叠加到当前帧（尺寸变化时按比例还原坐标）
        h, w = frame.image.shape[:2]
        with self._boxes_lock:
            boxes = self._latest_boxes
            size = self._latest_size
            ts = self._boxes_ts
        if ts:
            frame.meta["det_ms"] = round(self._det_ms, 1)
            frame.meta["det_fps"] = round(self._det_fps, 1)
            frame.meta["det_age_ms"] = round(max(0.0, (time.time() - ts) * 1000.0), 1)
        if boxes and time.time() - ts <= _BOX_MAX_AGE:
            sx = sy = 1.0
            if size and size != (w, h):
                dw, dh = size
                sx, sy = w / dw, h / dh
            for b in boxes:
                frame.boxes.append(
                    Box(b.label, b.conf, b.x1 * sx, b.y1 * sy,
                        b.x2 * sx, b.y2 * sy, copy.copy(b.extra))
                )

        # 2) 只投递最新一帧给后台检测线程，满队列时丢弃旧帧，避免检测延迟堆积
        try:
            self._pending.put_nowait((frame.image.copy(), (w, h)))
        except Full:
            try:
                self._pending.get_nowait()
            except Empty:
                pass
            try:
                self._pending.put_nowait((frame.image.copy(), (w, h)))
            except Full:
                pass
        return frame                      # 立即放行，主链路按源帧率继续输出

    def _record_det(self, ms: float):
        """记录单次推理耗时（指数平滑）与最近 2 秒的检测帧率。"""
        self._det_ms = ms if self._det_ms <= 0 else self._det_ms * 0.8 + ms * 0.2
        now = time.time()
        self._det_times.append(now)
        while len(self._det_times) > 2 and now - self._det_times[0] > 2.0:
            self._det_times.popleft()
        if len(self._det_times) >= 2:
            span = self._det_times[-1] - self._det_times[0]
            self._det_fps = (len(self._det_times) - 1) / span if span > 0 else 0.0

    def _detect_sync(self, frame: Frame) -> Frame:
        t0 = time.perf_counter()
        if self.cascade is not None:
            out = self._detect_haar(frame)
        elif self.yolo is not None:
            out = self._detect_ultralytics(frame)
        elif self.rfdetr is not None:
            out = self._detect_rfdetr(frame)
        elif self.net is not None or self.ort_sess is not None:
            out = self._detect_onnx(frame)
        elif self.mnn_interp is not None:
            out = self._detect_mnn(frame)
        else:
            out = frame
        self._record_det((time.perf_counter() - t0) * 1000.0)
        out.meta["det_ms"] = round(self._det_ms, 1)
        out.meta["det_fps"] = round(self._det_fps, 1)
        out.meta["det_age_ms"] = 0.0        # 同步检测：框即为当前帧结果，无滞后
        return out

    def _detect_loop(self):
        while not self._stop_evt.is_set():
            try:
                img, size = self._pending.get(timeout=0.2)
            except Empty:
                continue
            try:
                tmp = Frame(image=img)
                self._detect_sync(tmp)    # 结果写入 tmp.boxes
                with self._boxes_lock:
                    self._latest_boxes = [copy.copy(b) for b in tmp.boxes]
                    self._latest_size = size
                    self._boxes_ts = time.time()
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                log("ERROR", f"{self.name} 异步检测: {self.error}")

    def teardown(self):
        self._stop_evt.set()
        if self._det_thread is not None and self._det_thread.is_alive():
            self._det_thread.join(timeout=0.5)
        self._det_thread = None

    def _detect_haar(self, frame: Frame) -> Frame:
        # 检测图缩到 480px 宽：640x480 全尺寸多尺度检测较慢，缩小后提速明显，
        # 框坐标按比例还原到原图。keep sf/mn 略放宽以兼顾轻微歪头/仰头。
        h, w = frame.image.shape[:2]
        scale = min(1.0, 480.0 / max(w, 1))
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        min_size = max(12, int(24 * scale))
        found = self.cascade.detectMultiScale(gray, 1.08, 2, minSize=(min_size, min_size))
        inv = 1.0 / scale
        for (x, y, fw, fh) in found:
            frame.add_box(self.haar_label, 0.9,
                          int(round(x * inv)), int(round(y * inv)),
                          int(round((x + fw) * inv)), int(round((y + fh) * inv)),
                          backend="haar")
        return frame

    def _detect_ultralytics(self, frame: Frame) -> Frame:
        results = self.yolo(frame.image, imgsz=self.imgsz, conf=self.conf,
                            iou=self.iou, verbose=False)
        for r in results:
            names = getattr(r, "names", {}) or {}
            for box in r.boxes:
                xy = box.xyxy[0]
                x1, y1, x2, y2 = xy.tolist() if hasattr(xy, "tolist") else list(xy)
                cid = int(box.cls)
                label = names.get(cid, self.labels[cid] if cid < len(self.labels) else str(cid))
                frame.add_box(label, float(box.conf), x1, y1, x2, y2, backend="ultralytics")
        return frame

    def _detect_rfdetr(self, frame: Frame) -> Frame:
        # RF-DETR 要求 RGB 输入，OpenCV 帧为 BGR
        dets = self.rfdetr.predict(frame.image[:, :, ::-1], threshold=self.conf)
        if isinstance(dets, (list, tuple)):
            dets = dets[0] if dets else None
        if dets is None:
            return frame
        xyxy = getattr(dets, "xyxy", None)
        if xyxy is None or len(xyxy) == 0:
            return frame
        confs = getattr(dets, "confidence", None)
        cids = getattr(dets, "class_id", None)
        cnames = (getattr(dets, "data", None) or {}).get("class_name")
        names = getattr(self.rfdetr, "class_names", None) or self.labels
        for i, box in enumerate(xyxy):
            cid = int(cids[i]) if cids is not None and i < len(cids) else -1
            conf = float(confs[i]) if confs is not None and i < len(confs) else 0.9
            if cnames is not None and i < len(cnames) and str(cnames[i]):
                label = str(cnames[i])
            elif 0 <= cid < len(names):
                label = names[cid]
            else:
                label = str(cid)
            x1, y1, x2, y2 = box
            frame.add_box(label, conf, float(x1), float(y1),
                          float(x2), float(y2), backend="rfdetr")
        return frame

    def _letterbox(self, img, size=None):
        """按 Ultralytics 方式等比缩放并用 114 灰边填充到 size×size 正方形。"""
        sz = int(size or self.imgsz)
        h, w = img.shape[:2]
        r = sz / max(h, w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        left, top = (sz - nw) // 2, (sz - nh) // 2
        canvas = np.full((sz, sz, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), r, left, top

    def _add_onnx_boxes(self, frame: Frame, boxes, scores, ids, r, left, top,
                        id_map=None, backend="onnx"):
        """把 imgsz 坐标还原到原图并写入 frame.boxes，自带 NMS。"""
        if not boxes:
            return
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.iou)
        for i in np.asarray(keep).reshape(-1):
            cid = ids[int(i)]
            if id_map is not None:
                label = id_map.get(cid, str(cid))
            else:
                label = self.labels[cid] if cid < len(self.labels) else str(cid)
            x, y, bw, bh = boxes[int(i)]
            x1 = max(0, min(frame.image.shape[1], (x - left) / r))
            y1 = max(0, min(frame.image.shape[0], (y - top) / r))
            x2 = max(0, min(frame.image.shape[1], (x + bw - left) / r))
            y2 = max(0, min(frame.image.shape[0], (y + bh - top) / r))
            if x2 > x1 and y2 > y1:
                frame.add_box(label, scores[int(i)], x1, y1, x2, y2, backend=backend)

    def _detect_onnx(self, frame: Frame) -> Frame:
        blob, r, left, top = self._letterbox(frame.image)
        if self.ort_sess is not None:
            out = self.ort_sess.run(None, {self.ort_input: blob})
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        return self._parse_detection_outs(frame, out, r, left, top, backend="onnx")

    def _detect_mnn(self, frame: Frame) -> Frame:
        import MNN
        shape = tuple(self.mnn_input.getShape())
        # MNN 模型通常固定输入尺寸（如 1,3,640,640）；动态维度为负时按 self.imgsz
        if len(shape) == 4 and shape[2] > 0 and shape[3] > 0:
            sz_w, sz_h = shape[3], shape[2]
            blob, r, left, top = self._letterbox(frame.image, size=sz_h)
            if sz_w != sz_h:
                blob = np.ascontiguousarray(blob[:, :, :, :sz_w])
        else:
            blob, r, left, top = self._letterbox(frame.image)
            self.mnn_interp.resizeTensor(self.mnn_input, list(blob.shape))
            self.mnn_interp.resizeSession(self.mnn_session)
        # MNN 3.x 的 fromNumpy 在部分平台不会正确写入设备张量，用 host Tensor + copyFrom
        host = MNN.Tensor(tuple(blob.shape), MNN.Halide_Type_Float, blob,
                          MNN.Tensor_DimensionType_Caffe)
        self.mnn_input.copyFrom(host)
        self.mnn_interp.runSession(self.mnn_session)
        outputs = self.mnn_interp.getSessionOutputAll(self.mnn_session)
        return self._parse_detection_outs(
            frame, [t.getNumpyData() for t in outputs.values()],
            r, left, top, backend="mnn")

    def _parse_detection_outs(self, frame: Frame, out, r, left, top,
                              backend="onnx") -> Frame:
        """onnx / mnn / tensorrt 共用输出解析：DETR 双张量、最终 6 列、YOLO 原始。"""
        sz = int(round(r * max(frame.image.shape[:2])))
        outs = [np.asarray(o, dtype=np.float32) for o in
                (out if isinstance(out, (list, tuple)) else [out])
                if o is not None and np.ndim(o) >= 2]
        if not outs:
            return frame

        # 1) DETR 双张量输出：pred_logits (1,N,nc[+1]) + pred_boxes (1,N,4 归一化 cxcywh)
        logits = next((a for a in outs if a.ndim == 3
                       and 20 <= a.shape[-1] <= 200 and a.shape[1] <= 1000), None)
        boxes_raw = next((a for a in outs if a.ndim == 3 and a.shape[-1] == 4), None)
        if logits is not None and boxes_raw is not None:
            lg = np.squeeze(logits)
            bx = np.squeeze(boxes_raw)
            if lg.ndim == 2 and bx.ndim == 2 and lg.shape[0] == bx.shape[0]:
                e = np.exp(lg - lg.max(axis=1, keepdims=True))
                probs = e / e.sum(axis=1, keepdims=True)
                use_coco91 = probs.shape[1] == 91 and not self._custom_labels
                if not use_coco91 and probs.shape[1] == len(self.labels) + 1:
                    probs = probs[:, :-1]          # 去掉 no-object 类
                confs = probs.max(axis=1)
                ids = probs.argmax(axis=1)
                boxes, scores, kept_ids = [], [], []
                for i in np.flatnonzero(confs >= self.conf):
                    cid = int(ids[i])
                    if use_coco91 and cid not in COCO_CATEGORY_ID_TO_NAME:
                        continue
                    cx, cy, bw, bh = bx[i]
                    if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 1.5:
                        cx, cy, bw, bh = (np.array([cx, cy, bw, bh]) * sz).tolist()
                    x1, y1 = cx - bw / 2, cy - bh / 2
                    if bw > 1 and bh > 1:
                        boxes.append([int(x1), int(y1), int(bw), int(bh)])
                        scores.append(float(confs[i]))
                        kept_ids.append(cid)
                self._add_onnx_boxes(
                    frame, boxes, scores, kept_ids, r, left, top,
                    id_map=COCO_CATEGORY_ID_TO_NAME if use_coco91 else None,
                    backend=backend)
                return frame

        # 2) YOLO26 / RT-DETR 无 NMS 导出：最终检测 (N,6) = x1,y1,x2,y2,score,class
        raw = max(outs, key=lambda a: a.size)
        raw = np.squeeze(raw)
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.ndim != 2:
            return frame
        chan = 4 + len(self.labels)
        is_final6 = (chan != 6 and raw.shape[-1] == 6
                     and np.nanmax(raw[:, 4]) <= 1.0 and np.nanmax(raw[:, 5]) < 100)
        if is_final6:
            det = raw
            boxes, scores, ids = [], [], []
            for row in det:
                if row[4] < self.conf:
                    continue
                x1, y1, x2, y2 = row[:4]
                if x2 > x1 and y2 > y1:
                    boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                    scores.append(float(row[4]))
                    ids.append(int(row[5]))
            self._add_onnx_boxes(frame, boxes, scores, ids, r, left, top, backend=backend)
            return frame

        # 3) YOLOv5/v8/11/26 原始输出：(N,4+nc) 或 (4+nc,N)
        c0, c1 = raw.shape
        if c1 in (chan, chan + 1):
            pass                                   # (N, C)
        elif c0 in (chan, chan + 1):
            raw = raw.T                            # (C, N)
        elif not (c1 <= 200 and c0 > c1):
            raw = raw.T
        nc = raw.shape[1] - 4
        if nc <= 0:
            return frame
        obj_offset = nc - len(self.labels) if nc > len(self.labels) else 0
        cls_scores = raw[:, 4 + obj_offset:]
        if cls_scores.shape[1] == 0:
            return frame
        cls_ids = cls_scores.argmax(axis=1)
        confs = cls_scores.max(axis=1)
        if obj_offset:
            confs = confs * raw[:, 4]        # YOLOv5 的 objectness

        boxes, scores, ids = [], [], []
        for i in np.flatnonzero(confs >= self.conf):
            cx, cy, bw, bh = raw[i, :4]
            boxes.append([int(cx - bw / 2), int(cy - bh / 2), int(bw), int(bh)])
            scores.append(float(confs[i]))
            ids.append(int(cls_ids[i]))
        self._add_onnx_boxes(frame, boxes, scores, ids, r, left, top, backend=backend)
        return frame
