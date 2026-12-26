"""YOLOE 开放词表实例分割节点（文本提示，运行期可切换类别）。

模型（models/yoloe/）：
  yoloe-11s-seg.onnx          输入 images[1,3,640,640] + text_feats[1,16,512]
                              输出 output0[1, 4+16+32, 8400]（框+16类得分+掩码系数）、output1[1,32,160,160]（原型掩码）
  mobileclip/text_model.onnx  MobileCLIP BLT 文本编码器：input_ids[int64, N, 77] -> text_embeds[N, 512]
  clip_tokenizer.json         CLIP BPE 词表（与 SAM3 共用同一份）

说明：YOLOE 分类头把图像特征与文本嵌入做点积，本质是开放词表检测/分割；
15 个固定类别槽位在导出时确定（MAX_CLASSES=16），运行时把当前 labels 的文本特征写入前 k 槽、
其余槽填零，推理后只解析前 k 类。提示通过 /api/yoloe/prompt 更新，无需重启流水线。
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from queue import Empty, Full, Queue
from typing import List, Optional

import cv2
import numpy as np

from ..core import Box, Frame, Node, log, register
from .sam3 import ClipTokenizer

MAX_CLASSES = 16
CTX_LEN = 77
IMG_SIZE = 640

# 运行期提示状态：node_name -> {"labels": [...], "rev": n}
PROMPTS: dict = {}
_PROMPT_LOCK = threading.Lock()


def _norm_labels(value) -> List[str]:
    """把 labels 统一成去空、截断到 MAX_CLASSES 的列表；支持逗号/顿号分隔字符串。"""
    if isinstance(value, str):
        raw = value.replace("，", ",").replace("、", ",").split(",")
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        raw = []
    out: List[str] = []
    for item in raw:
        s = str(item or "").strip()
        if s and s not in out:
            out.append(s)
    return out[:MAX_CLASSES]


def set_prompt(node_name: str, data: dict) -> dict:
    """更新 YOLOE 节点的文本类别提示；返回合并后的完整状态。"""
    with _PROMPT_LOCK:
        st = PROMPTS.setdefault(node_name, {"labels": [], "rev": 0})
        if "labels" in data:
            st["labels"] = _norm_labels(data.get("labels"))
        elif "text" in data:
            st["labels"] = _norm_labels(data.get("text"))
        st["rev"] = int(st.get("rev", 0)) + 1
        return {"labels": list(st["labels"]), "rev": st["rev"]}


def get_prompt(node_name: str) -> dict:
    with _PROMPT_LOCK:
        st = PROMPTS.get(node_name)
        if not st:
            return {"labels": [], "rev": 0}
        return {"labels": list(st["labels"]), "rev": int(st["rev"])}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@register
class YoloESegmenter(Node):
    node_type = "YoloESegmenter"
    node_label = "YOLOE 文本分割"
    category = "algorithm"
    params = [
        {"name": "model_dir", "label": "YOLOE 模型目录", "type": "text", "default": "models/yoloe"},
        {"name": "text_prompt", "label": "默认类别(逗号分隔)", "type": "text", "default": "person"},
        {"name": "conf", "label": "置信度阈值", "type": "number", "default": 0.25, "min": 0, "max": 1},
        {"name": "nms_iou", "label": "NMS IoU", "type": "number", "default": 0.7, "min": 0, "max": 1},
        {"name": "mask_threshold", "label": "掩码阈值", "type": "number", "default": 0.5, "min": 0, "max": 1},
        {"name": "max_instances", "label": "最大实例数", "type": "number", "default": 20, "min": 1},
        {"name": "mask_alpha", "label": "掩码叠加透明度", "type": "number", "default": 0.4, "min": 0, "max": 1},
        {"name": "async_mode", "label": "异步推理(不阻塞画面)", "type": "bool", "default": True},
    ]

    def setup(self) -> None:
        self.model_dir = str(self.kwargs.get("model_dir", "models/yoloe"))
        if not os.path.isabs(self.model_dir):
            self.model_dir = os.path.join(os.getcwd(), self.model_dir)
        self.conf = float(self.kwargs.get("conf", 0.25))
        self.nms_iou = float(self.kwargs.get("nms_iou", 0.7))
        self.mask_thr = float(self.kwargs.get("mask_threshold", 0.5))
        self.max_instances = int(self.kwargs.get("max_instances", 20))
        self.mask_alpha = float(self.kwargs.get("mask_alpha", 0.4))
        self.async_mode = bool(self.kwargs.get("async_mode", True))
        self.default_labels = _norm_labels(self.kwargs.get("text_prompt", "person"))

        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, os.cpu_count() or 4)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model_path = os.path.join(self.model_dir, "yoloe-11s-seg.onnx")
        self.text_path = os.path.join(self.model_dir, "mobileclip", "text_model.onnx")
        tok_path = os.path.join(self.model_dir, "clip_tokenizer.json")
        for p in (self.model_path, self.text_path, tok_path):
            if not os.path.isfile(p):
                raise RuntimeError(f"YOLOE 模型文件缺失: {p}")
        self.text = ort.InferenceSession(self.text_path, so, providers=providers)
        self.det = ort.InferenceSession(self.model_path, so, providers=providers)
        self.tokenizer = ClipTokenizer(tok_path)
        self.text_in = self.text.get_inputs()[0].name
        self.det_in = [i.name for i in self.det.get_inputs()]
        # 固定槽位数从导出的检测模型推断（4 框 + nc + 32 掩码系数）
        out_shape = self.det.get_outputs()[0].shape
        self.det_nc = int(out_shape[1]) - 4 - 32 if len(out_shape) > 1 and isinstance(out_shape[1], int) else MAX_CLASSES
        log("INFO", f"{self.name}: YOLOE 已加载 ({os.path.basename(self.model_path)}, "
                    f"类别槽 {self.det_nc}, 文本编码器 {os.path.basename(self.text_path)})")

        # 初始提示：使用节点默认类别
        st = get_prompt(self.name)
        if st["rev"] == 0 and self.default_labels:
            st = set_prompt(self.name, {"labels": self.default_labels})
        self._feat_cache: dict = {}
        self._feat_lock = threading.Lock()

        self._pending: Queue = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._inf_times: deque = deque(maxlen=60)
        self._inf_ms = 0.0
        self._inf_fps = 0.0
        self._stop_evt = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if self.async_mode:
            self._worker = threading.Thread(target=self._infer_loop, daemon=True, name=f"yoloe-{self.name}")
            self._worker.start()

    def teardown(self) -> None:
        self._stop_evt.set()
        if self._worker:
            self._worker.join(timeout=1.0)

    # -- 文本特征 ----------------------------------------------------------
    def _text_features(self, labels: List[str]) -> np.ndarray:
        """labels -> text_feats[1, NC, 512]；按 labels 元组缓存，重复提示不重复编码。"""
        key = tuple(labels)
        with self._feat_lock:
            cached = self._feat_cache.get(key)
        if cached is not None:
            return cached
        ids = np.zeros((len(labels), CTX_LEN), dtype=np.int64)
        for i, t in enumerate(labels):
            ids[i] = self.tokenizer.encode(t, context_length=CTX_LEN)[0]
        emb = self.text.run(None, {self.text_in: ids})[0]  # [k, 512]
        feats = np.zeros((1, self.det_nc, 512), dtype=np.float32)
        k = min(len(labels), self.det_nc)
        feats[0, :k] = emb[:k]
        with self._feat_lock:
            self._feat_cache[key] = feats
        return feats

    # -- 预处理 / 推理 -----------------------------------------------------
    @staticmethod
    def _letterbox(img: np.ndarray):
        h, w = img.shape[:2]
        s = IMG_SIZE / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (IMG_SIZE - nh) // 2, (IMG_SIZE - nw) // 2
        canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x), s, left, top, nw, nh

    def _infer(self, image: np.ndarray, prompt: dict) -> dict:
        t0 = time.perf_counter()
        labels = _norm_labels(prompt.get("labels") or [])
        h, w = image.shape[:2]
        res = {"masks": [], "scores": [], "boxes": np.zeros((0, 4), dtype=np.float32),
               "labels": labels, "inst_labels": [], "prompt_rev": int(prompt.get("rev", 0) or 0),
               "lat_ms": 0.0, "size": (w, h)}
        if not labels:
            return res
        feats = self._text_features(labels)
        x, s, left, top, nw, nh = self._letterbox(image)
        out0, out1 = self.det.run(None, {self.det_in[0]: x, self.det_in[1]: feats})
        pred = out0[0].T  # [8400, 4+NC+32]
        k = min(len(labels), self.det_nc)
        cls_scores = pred[:, 4:4 + k]
        cid = cls_scores.argmax(axis=1)
        score = cls_scores[np.arange(len(pred)), cid]
        keep = score > self.conf
        if not keep.any():
            res["lat_ms"] = (time.perf_counter() - t0) * 1000.0
            return res
        boxes = pred[keep, :4]
        scores = score[keep]
        cids = cid[keep]
        coeffs = pred[keep, 4 + self.det_nc:4 + self.det_nc + 32]
        # cx,cy,w,h(letterbox) -> xyxy 原图
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - left) / s
        xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - top) / s
        xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2 - left) / s
        xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2 - top) / s
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h)

        # 掩码：coeffs @ proto -> sigmoid -> 640x640 -> 裁掉 letterbox 填充 -> 原图尺寸 -> 阈值
        proto = out1[0].reshape(out1.shape[1], -1)  # [32, 160*160]
        raw = _sigmoid(coeffs @ proto).reshape(-1, out1.shape[2], out1.shape[3])
        n = len(scores)
        masks640 = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.float32)
        for i in range(n):
            masks640[i] = cv2.resize(raw[i], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        masks640 = masks640[:, top:top + nh, left:left + nw]

        # 按类别 NMS
        keep_idx: List[int] = []
        for c in range(k):
            sel = np.where(cids == c)[0]
            if len(sel) == 0:
                continue
            idx = cv2.dnn.NMSBoxes(xyxy[sel].tolist(), scores[sel].tolist(), self.conf, self.nms_iou)
            if len(idx):
                keep_idx.extend([int(sel[j]) for j in np.array(idx).flatten().tolist()])
        keep_idx = sorted(keep_idx, key=lambda i: -float(scores[i]))[:self.max_instances]

        out_masks, out_scores, out_boxes, inst_labels = [], [], [], []
        for i in keep_idx:
            m = cv2.resize(masks640[i], (w, h), interpolation=cv2.INTER_LINEAR) > self.mask_thr
            if not m.any():
                continue
            out_masks.append(m)
            out_scores.append(float(scores[i]))
            out_boxes.append(xyxy[i])
            inst_labels.append(labels[int(cids[i])])
        res.update({
            "masks": out_masks,
            "scores": out_scores,
            "boxes": np.asarray(out_boxes, dtype=np.float32).reshape(-1, 4),
            "inst_labels": inst_labels,
            "lat_ms": (time.perf_counter() - t0) * 1000.0,
        })
        return res

    def _infer_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._pending.get(timeout=0.2)
            except Empty:
                continue
            image, prompt = item
            try:
                res = self._infer(image, prompt)
                with self._lock:
                    self._latest = res
                now = time.perf_counter()
                self._inf_times.append(now)
                self._inf_ms = res["lat_ms"]
                self._inf_fps = (len(self._inf_times) / max(1e-3, self._inf_times[-1] - self._inf_times[0])
                                 if len(self._inf_times) > 1 else 0.0)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                log("ERROR", f"{self.name} 推理失败: {self.error}")

    def _apply(self, frame: Frame, res: dict) -> Frame:
        masks = res.get("masks") or []
        scores = res.get("scores") or []
        boxes = res.get("boxes")
        inst_labels = res.get("inst_labels") or []
        h, w = frame.image.shape[:2]
        if boxes is None or len(boxes) != len(masks):
            boxes = np.zeros((len(masks), 4), dtype=np.float32)
        if res.get("size") != (w, h) and len(masks):
            nh, nw = res["size"][1], res["size"][0]
            masks = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                     for m in masks]
            boxes = boxes * np.array([w / nw, h / nh, w / nw, h / nh], dtype=np.float32)
        frame.boxes = []
        for i in range(len(masks)):
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            label = inst_labels[i] if i < len(inst_labels) else "yoloe"
            frame.add_box(label, float(scores[i]), x1, y1, x2, y2, segment=True, yoloe_instance=i)
        if len(masks) and self.mask_alpha > 0:
            img = frame.image.copy()
            palette = [(0, 200, 255), (255, 128, 0), (0, 255, 128), (255, 0, 255),
                       (128, 255, 0), (0, 128, 255), (255, 255, 0), (180, 180, 255)]
            for i, m in enumerate(masks):
                color = np.array(palette[i % len(palette)], dtype=np.float32)
                sel = m.astype(bool)
                if not sel.any():
                    continue
                img[sel] = (img[sel].astype(np.float32) * (1 - self.mask_alpha)
                            + color * self.mask_alpha).astype(np.uint8)
                contours, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, contours, -1, tuple(int(c) for c in color), 2)
            frame.image = img
        frame.meta["yoloe"] = {
            "instances": int(len(masks)),
            "labels": list(res.get("labels") or []),
            "lat_ms": round(float(res.get("lat_ms", 0)), 1),
            "prompt_rev": int(res.get("prompt_rev", 0) or 0),
        }
        frame.meta["det_ms"] = round(float(res.get("lat_ms", 0)), 1)
        frame.meta["det_fps"] = round(float(self._inf_fps), 1)
        return frame

    def process(self, frame: Frame) -> Frame:
        prompt = get_prompt(self.name)
        if self.async_mode:
            try:
                self._pending.put_nowait((frame.image.copy(), prompt))
            except Full:
                try:
                    self._pending.get_nowait()
                    self._pending.put_nowait((frame.image.copy(), prompt))
                except Exception:
                    pass
            with self._lock:
                res = self._latest
            if res is not None:
                return self._apply(frame, res)
            return frame
        res = self._infer(frame.image, prompt)
        return self._apply(frame, res)
