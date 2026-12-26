"""SAM 3 概念分割节点：文本 / 正点 / 负点 / 矩形框 / 掩码涂抹提示。

模型采用拆分 ONNX（INT8 量化，约 930MB）：
  sam3_image_encoder.onnx   输入 image(uint8[3,1008,1008]) -> 6 个视觉特征
  sam3_language_encoder.onnx 输入 tokens(int64[1,32]) -> 3 个文本特征
  sam3_decoder.onnx         融合视觉 + 文本 + 几何提示 -> boxes/scores/masks

几何提示的编码遵循 SAM3 Prompt 契约：点/框都转成归一化 [cx,cy,w,h]，
box_masks 中 False 表示有效槽位，True 表示 padding。
掩码涂抹提示通过在其内部/外部采样正负点注入同一几何提示通道。

运行期提示状态由 Web API /api/sam3/prompt 更新，无需重启流水线。
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections import deque
from queue import Queue, Full
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core import Box, Frame, Node, log, register

# 运行期提示状态：node_name -> prompt dict，供 Web API 实时改写
PROMPTS: Dict[str, dict] = {}
_PROMPT_LOCK = threading.Lock()


def set_prompt(node_name: str, data: dict) -> dict:
    """更新指定 SAM3 节点的提示状态；返回合并后的完整状态。"""
    with _PROMPT_LOCK:
        st = PROMPTS.setdefault(node_name, {
            "text": "", "points": [], "boxes": [], "mask": "",
            "mask_points": [], "image_w": 0, "image_h": 0, "mode": "text", "rev": 0,
        })
        for k in ("text", "points", "boxes", "mask", "mask_points", "image_w", "image_h", "mode"):
            if k in data:
                st[k] = data[k]
        st["rev"] = int(st.get("rev", 0)) + 1
        return dict(st)


def get_prompt(node_name: str) -> dict:
    with _PROMPT_LOCK:
        return dict(PROMPTS.get(node_name, {
            "text": "", "points": [], "boxes": [], "mask": "",
            "mask_points": [], "image_w": 0, "image_h": 0, "mode": "text", "rev": 0,
        }))


# ---------------------------------------------------------------------------
# CLIP BPE 分词器（与 clip_tokenizer.json 配套，零第三方依赖）
# ---------------------------------------------------------------------------
class ClipTokenizer:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.encoder: Dict[str, int] = d["encoder"]
        # clip_tokenizer.json 的 byte_encoder 键是十进制字节值字符串（如 "33": "!"）
        self.byte_encoder: Dict[int, str] = {int(k): v for k, v in d["byte_encoder"].items()}
        merges = d["merges"]
        self.merges: Dict[Tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ") if isinstance(m, str) else list(m)
            if len(parts) == 2:
                self.merges[(parts[0], parts[1])] = i
        self.bpe_cache: Dict[str, List[int]] = {}

    def _bpe(self, token: str) -> List[str]:
        if token in self.bpe_cache:
            return self.bpe_cache[token]
        # CLIP BPE：词尾标记附在最后一个字符上（对应 merges 中的 "per son</w>" 形式）
        word = tuple(token[:-1]) + (token[-1] + "</w>",) if token else tuple("</w>")
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self.merges.get(p, 1 << 30))
            if bigram not in self.merges:
                break
            first, second = bigram
            new: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == bigram:
                    new.append(first + second)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
        out = list(word)
        self.bpe_cache[token] = out
        return out

    def encode(self, text: str, context_length: int = 32) -> np.ndarray:
        s = (text or "").strip().lower()
        # CLIP 标准分词：英文/Unicode 词、数字、标点分组
        parts = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[^\W_]+|[0-9]|[^\s\w]", s)
        ids: List[int] = []
        for part in parts:
            mapped = "".join(self.byte_encoder.get(b, "") for b in part.encode("utf-8"))
            if not mapped:
                continue
            for piece in self._bpe(mapped):
                ids.append(self.encoder.get(piece, 49407))
        ids = [49406] + ids[:max(0, context_length - 2)] + [49407]
        ids = ids[:context_length]
        ids += [0] * (context_length - len(ids))
        return np.asarray([ids], dtype=np.int64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def _box_iou_nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> List[int]:
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="stable")
    kept: List[int] = []
    while len(order):
        cur = int(order[0])
        kept.append(cur)
        if len(order) == 1:
            break
        rest = order[1:]
        ix = np.maximum(0.0, np.minimum(x2[cur], x2[rest]) - np.maximum(x1[cur], x1[rest]))
        iy = np.maximum(0.0, np.minimum(y2[cur], y2[rest]) - np.maximum(y1[cur], y1[rest]))
        inter = ix * iy
        union = areas[cur] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= thr]
    return kept


@register
class Sam3Segmenter(Node):
    node_type = "Sam3Segmenter"
    node_label = "SAM3 概念分割"
    category = "algorithm"
    params = [
        {"name": "model_dir", "label": "SAM3 模型目录", "type": "text", "default": "models/sam3"},
        {"name": "text_prompt", "label": "默认文本提示", "type": "text", "default": "person"},
        {"name": "conf", "label": "置信度阈值", "type": "number", "default": 0.5, "min": 0, "max": 1},
        {"name": "mask_threshold", "label": "掩码阈值", "type": "number", "default": 0.5, "min": 0, "max": 1},
        {"name": "nms_iou", "label": "NMS IoU", "type": "number", "default": 0.7, "min": 0, "max": 1},
        {"name": "max_instances", "label": "最大实例数", "type": "number", "default": 20, "min": 1},
        {"name": "mask_alpha", "label": "掩码叠加透明度", "type": "number", "default": 0.4, "min": 0, "max": 1},
        {"name": "async_mode", "label": "异步推理(不阻塞画面)", "type": "bool", "default": True},
    ]

    def setup(self) -> None:
        self.model_dir = str(self.kwargs.get("model_dir", "models/sam3"))
        if not os.path.isabs(self.model_dir):
            self.model_dir = os.path.join(os.getcwd(), self.model_dir)
        self.default_text = str(self.kwargs.get("text_prompt", "person"))
        self.conf = float(self.kwargs.get("conf", 0.5))
        self.mask_thr = float(self.kwargs.get("mask_threshold", 0.5))
        self.nms_iou = float(self.kwargs.get("nms_iou", 0.7))
        self.max_instances = int(self.kwargs.get("max_instances", 20))
        self.mask_alpha = float(self.kwargs.get("mask_alpha", 0.4))
        self.async_mode = bool(self.kwargs.get("async_mode", True))

        import onnxruntime as ort
        # 默认 CPU：GPU 需 CUDA13 + cuDNN9，缺失依赖时 CUDA EP 会刷警告并回退
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (
            os.environ.get("WF_SAM3_CUDA") == "1"
            and "CUDAExecutionProvider" in ort.get_available_providers()) else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, os.cpu_count() or 4)
        files = {
            "enc": "sam3_image_encoder.onnx",
            "lang": "sam3_language_encoder.onnx",
            "dec": "sam3_decoder.onnx",
            "tok": "clip_tokenizer.json",
        }
        for key, name in files.items():
            p = os.path.join(self.model_dir, name)
            if not os.path.isfile(p):
                raise RuntimeError(f"SAM3 模型文件缺失: {p}")
        self.enc = ort.InferenceSession(os.path.join(self.model_dir, files["enc"]), so, providers=providers)
        self.lang = ort.InferenceSession(os.path.join(self.model_dir, files["lang"]), so, providers=providers)
        self.dec = ort.InferenceSession(os.path.join(self.model_dir, files["dec"]), so, providers=providers)
        self.tokenizer = ClipTokenizer(os.path.join(self.model_dir, files["tok"]))
        self.enc_name = self.enc.get_inputs()[0].name
        self.lang_name = self.lang.get_inputs()[0].name
        self.dec_inputs = {i.name for i in self.dec.get_inputs()}
        self.dec_outputs = [o.name for o in self.dec.get_outputs()]
        self.enc_size = self.enc.get_inputs()[0].shape
        self.enc_h = int(self.enc_size[1] if len(self.enc_size) == 3 else self.enc_size[2]) or 1008
        self.enc_w = int(self.enc_size[2] if len(self.enc_size) == 3 else self.enc_size[3]) or 1008
        self.enc_float = "float" in self.enc.get_inputs()[0].type
        cap = next((i.shape[0] for i in self.dec.get_inputs() if i.name == "box_coords"), None)
        self.geom_capacity = int(cap) if isinstance(cap, int) and cap > 0 else 8
        # 交互分支（SAM3 tracker）：按需懒加载，支持多点 / 多负点 / 多框 / 掩码涂抹采样点
        tdir = os.path.join(self.model_dir, "tracker")
        self.tracker_enc_path = os.path.join(tdir, "vision_encoder_q4f16.onnx")
        self.tracker_dec_path = os.path.join(tdir, "prompt_encoder_mask_decoder_int8.onnx")
        self.has_tracker = (os.path.isfile(self.tracker_enc_path)
                            and os.path.isfile(self.tracker_dec_path))
        self.tracker_enc = None
        self.tracker_dec = None
        log("INFO", f"{self.name}: SAM3 已加载 ({', '.join(providers)}, 输入 {self.enc_w}x{self.enc_h}, "
                    f"几何提示槽 {self.geom_capacity}, 交互分支={'可用' if self.has_tracker else '未安装'})")

        # 初始提示（使用节点默认文本）
        st = get_prompt(self.name)
        if st["rev"] == 0 and self.default_text:
            st = set_prompt(self.name, {"text": self.default_text, "mode": "text"})
        self._cache_rev = -1
        self._cache_text = ""
        self._lang_out = None
        self._pending: Queue = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._inf_times: deque = deque(maxlen=60)
        self._inf_ms = 0.0
        self._inf_fps = 0.0
        self._stop_evt = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if self.async_mode:
            self._worker = threading.Thread(target=self._infer_loop, daemon=True, name=f"sam3-{self.name}")
            self._worker.start()

    def teardown(self) -> None:
        self._stop_evt.set()
        if self._worker:
            self._worker.join(timeout=1.0)

    def _language(self, text: str):
        if text == self._cache_text and self._lang_out is not None:
            return self._lang_out
        tokens = self.tokenizer.encode(text, context_length=32).astype(np.int32)
        self._lang_out = self.lang.run(None, {self.lang_name: tokens})
        self._cache_text = text
        return self._lang_out

    def _mask_to_prompts(self, mask_b64: str, iw: int, ih: int) -> Tuple[List[List[float]], List[int]]:
        """把涂抹掩码 PNG 采样为若干正/负点提示，注入统一的几何提示通道。"""
        try:
            raw = base64.b64decode(mask_b64.split(",")[-1])
            arr = np.frombuffer(raw, np.uint8)
            m = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if m is None:
                return [], []
            m = cv2.resize(m, (iw, ih), interpolation=cv2.INTER_NEAREST) > 127
            ys, xs = np.where(m)
            if len(xs) == 0:
                return [], []
            # 正点：涂抹区域内均匀采样最多 4 个
            idx = np.linspace(0, len(xs) - 1, min(4, len(xs))).astype(int)
            coords = [[float(xs[i]), float(ys[i])] for i in idx]
            labels = [1] * len(coords)
            # 负点：区域外均匀采样 2 个
            outside = ~m
            oy, ox = np.where(outside)
            if len(ox) > 0:
                idx2 = np.linspace(0, len(ox) - 1, min(2, len(ox))).astype(int)
                coords += [[float(ox[i]), float(oy[i])] for i in idx2]
                labels += [0] * len(idx2)
            return coords, labels
        except Exception:
            return [], []

    def _ensure_tracker(self) -> None:
        if self.tracker_enc is not None:
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (
            os.environ.get("WF_SAM3_CUDA") == "1"
            and "CUDAExecutionProvider" in ort.get_available_providers()) else ["CPUExecutionProvider"]
        self.tracker_enc = ort.InferenceSession(self.tracker_enc_path, opts, providers=prov)
        self.tracker_dec = ort.InferenceSession(self.tracker_dec_path, opts, providers=prov)
        log("INFO", f"{self.name}: 交互分支已加载（多点/多框/掩码涂抹）")

    def _use_interactive(self, prompt: dict) -> bool:
        if not self.has_tracker:
            return False
        geo = (len(prompt.get("points") or []) + len(prompt.get("boxes") or [])
               + len(prompt.get("mask_points") or []))
        mode = str(prompt.get("mode") or "text")
        return geo > 1 and mode in ("pos", "neg", "box", "mask", "auto")

    def _infer_interactive(self, image: np.ndarray, prompt: dict) -> dict:
        """SAM3 tracker 交互分支：任意数量正/负点、多框，输出 3 个候选掩码中最佳的一个。"""
        self._ensure_tracker()
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.enc_w, self.enc_h), interpolation=cv2.INTER_LINEAR)
        x = (((rgb.astype(np.float32) / 255.0) - 0.5) / 0.5).transpose(2, 0, 1)[None]
        emb = self.tracker_enc.run(None, {"pixel_values": np.ascontiguousarray(x)})

        sx = self.enc_w / max(1, int(prompt.get("image_w") or w))
        sy = self.enc_h / max(1, int(prompt.get("image_h") or h))
        pts, lbs, boxes = [], [], []
        for b in (prompt.get("boxes") or []):
            if len(b) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in b]
            boxes.append([min(x1, x2) * sx, min(y1, y2) * sy, max(x1, x2) * sx, max(y1, y2) * sy])
        for p in (prompt.get("points") or []) + (prompt.get("mask_points") or []):
            pts.append([float(p.get("x", 0)) * sx, float(p.get("y", 0)) * sy])
            lbs.append(1 if int(p.get("label", 1)) == 1 else -1)
        p_arr = np.asarray(pts, dtype=np.float32).reshape(1, 1, len(pts), 2)
        l_arr = np.asarray(lbs, dtype=np.int64).reshape(1, 1, len(lbs))
        b_arr = np.asarray(boxes, dtype=np.float32).reshape(1, len(boxes), 4)
        feed = {
            "input_points": p_arr, "input_labels": l_arr, "input_boxes": b_arr,
            "image_embeddings.0": emb[0], "image_embeddings.1": emb[1], "image_embeddings.2": emb[2],
        }
        out = self.tracker_dec.run(None, feed)
        iou = np.asarray(out[0])[0, 0]              # [3]
        pred = np.asarray(out[1])[0, 0]             # [3, 288, 288]
        obj = _sigmoid(np.asarray(out[2])[0, 0, 0]) # 标量
        scores = iou * float(obj)
        best = int(np.argmax(scores))
        score = float(scores[best])
        if score < self.conf:
            return {"masks": np.zeros((0, h, w), dtype=bool), "scores": np.zeros((0,), dtype=np.float32),
                    "boxes": np.zeros((0, 4), dtype=np.float32), "text": "interactive",
                    "prompt_rev": prompt.get("rev", 0), "lat_ms": (time.perf_counter() - t0) * 1000.0,
                    "size": (w, h)}
        mh, mw = pred.shape[1], pred.shape[2]
        mask = _sigmoid(cv2.resize(pred[best].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)) > self.mask_thr
        ys, xs = np.where(mask)
        bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32) if len(xs) else np.zeros(4, dtype=np.float32)
        return {"masks": mask[None], "scores": np.array([score], dtype=np.float32),
                "boxes": bbox[None], "text": "interactive",
                "prompt_rev": prompt.get("rev", 0), "lat_ms": (time.perf_counter() - t0) * 1000.0,
                "size": (w, h)}

    def _infer(self, image: np.ndarray, prompt: dict) -> dict:
        if self._use_interactive(prompt):
            return self._infer_interactive(image, prompt)
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.enc_w, self.enc_h), interpolation=cv2.INTER_LINEAR)
        chw = rgb.transpose(2, 0, 1)
        inp = (((chw.astype(np.float32) / 255.0) - 0.5) / 0.5 if self.enc_float
               else np.ascontiguousarray(chw, dtype=np.uint8))
        vis = self.enc.run(None, {self.enc_name: np.ascontiguousarray(inp)})
        text = (prompt.get("text") or "").strip() or self.default_text or "visual"
        lm, lf, le = self._language(text)

        # 坐标换算：前端提示坐标系 -> 当前帧坐标系
        sx = w / max(1, int(prompt.get("image_w") or w))
        sy = h / max(1, int(prompt.get("image_h") or h))
        boxes_geo: List[List[float]] = []
        labels_geo: List[int] = []
        for b in (prompt.get("boxes") or [])[:self.geom_capacity]:
            x1, y1, x2, y2 = [float(v) for v in b]
            x1, x2 = min(x1, x2) * sx, max(x1, x2) * sx
            y1, y2 = min(y1, y2) * sy, max(y1, y2) * sy
            boxes_geo.append([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                              max(1e-4, (x2 - x1) / w), max(1e-4, (y2 - y1) / h)])
            labels_geo.append(1)
        for p in (prompt.get("points") or []):
            if len(boxes_geo) + len(labels_geo) >= self.geom_capacity:
                break
            x, y = float(p.get("x", 0)) * sx, float(p.get("y", 0)) * sy
            boxes_geo.append([x / w, y / h, 0.01, 0.01])
            labels_geo.append(1 if int(p.get("label", 1)) == 1 else 0)
        mask_pts = prompt.get("mask_points") or []
        if mask_pts and len(boxes_geo) + len(labels_geo) < self.geom_capacity:
            for p in mask_pts:
                if len(boxes_geo) + len(labels_geo) >= self.geom_capacity:
                    break
                x, y = float(p.get("x", 0)) * sx, float(p.get("y", 0)) * sy
                boxes_geo.append([x / w, y / h, 0.01, 0.01])
                labels_geo.append(1 if int(p.get("label", 1)) == 1 else 0)
        elif prompt.get("mask") and len(boxes_geo) + len(labels_geo) < self.geom_capacity:
            mc, ml = self._mask_to_prompts(prompt["mask"], int(prompt.get("image_w") or w),
                                           int(prompt.get("image_h") or h))
            for c, lb in zip(mc, ml):
                if len(boxes_geo) + len(labels_geo) >= self.geom_capacity:
                    break
                x, y = c[0] * sx, c[1] * sy
                boxes_geo.append([x / w, y / h, 0.01, 0.01])
                labels_geo.append(lb)

        # 该量化导出的 decoder 几何槽容量为 1：按 框 > 点 > 掩码点 的优先级保留一个几何提示
        if len(boxes_geo) > self.geom_capacity:
            boxes_geo = boxes_geo[:self.geom_capacity]
            labels_geo = labels_geo[:self.geom_capacity]
        n = len(boxes_geo)
        bc = np.zeros((self.geom_capacity, 1, 4), dtype=np.float32)
        bl = np.ones((self.geom_capacity, 1), dtype=np.int32)
        bm = np.ones((1, self.geom_capacity), dtype=np.bool_)
        if n:
            bc[:n, 0] = np.asarray(boxes_geo, dtype=np.float32)
            bl[:n, 0] = np.asarray(labels_geo, dtype=np.int32)
            bm[0, :n] = False

        feed = {
            "original_height": np.array(h, dtype=np.int32),
            "original_width": np.array(w, dtype=np.int32),
            "vision_pos_enc_0": vis[0], "vision_pos_enc_1": vis[1], "vision_pos_enc_2": vis[2],
            "backbone_fpn_0": vis[3], "backbone_fpn_1": vis[4], "backbone_fpn_2": vis[5],
            "language_mask": lm, "language_features": lf, "language_embeds": le,
            "box_coords": bc, "box_labels": bl, "box_masks": bm,
        }
        feed = {k: v for k, v in feed.items() if k in self.dec_inputs}
        outs = self.dec.run(None, feed)
        names = self.dec_outputs
        raw = dict(zip(names, outs))

        if "pred_logits" in raw:
            logits = np.asarray(raw["pred_logits"])[0].reshape(-1)
            presence = np.asarray(raw["presence_logit_dec"]).reshape(-1)[0]
            scores = _sigmoid(logits) * _sigmoid(presence)
            raw_masks = np.asarray(raw["pred_masks"])[0]
            masks = np.stack([
                _sigmoid(cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)) > self.mask_thr
                for m in raw_masks
            ])
            cx, cy, bw, bh = np.asarray(raw["pred_boxes"])[0].T
            det_boxes = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                  (cx + bw / 2) * w, (cy + bh / 2) * h], axis=-1)
        else:
            # 旧导出：已过滤的 boxes/scores/masks
            det_boxes = np.asarray(outs[0], dtype=np.float32).reshape(-1, 4)
            scores = np.asarray(outs[1], dtype=np.float32).reshape(-1)
            masks = np.asarray(outs[2], dtype=bool)
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            if len(masks) and masks.shape[1:] != (h, w):
                masks = np.stack([
                    cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    for m in masks
                ])

        keep = np.flatnonzero(np.isfinite(scores) & (scores > self.conf))
        if len(keep):
            keep = keep[np.argsort(-scores[keep], kind="stable")]
            masks, scores, det_boxes = masks[keep], scores[keep], det_boxes[keep]
            if self.nms_iou > 0 and len(det_boxes) > 1:
                k = _box_iou_nms(det_boxes.astype(np.float32), scores.astype(np.float32), self.nms_iou)
                masks, scores, det_boxes = masks[k], scores[k], det_boxes[k]
            masks, scores, det_boxes = masks[:self.max_instances], scores[:self.max_instances], det_boxes[:self.max_instances]
        else:
            masks = np.zeros((0, h, w), dtype=bool)
            scores = np.zeros((0,), dtype=np.float32)
            det_boxes = np.zeros((0, 4), dtype=np.float32)
        dt = (time.perf_counter() - t0) * 1000.0
        return {"masks": masks, "scores": scores, "boxes": det_boxes, "text": text,
                "prompt_rev": prompt.get("rev", 0), "lat_ms": dt, "size": (w, h)}

    def _infer_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._pending.get(timeout=0.2)
            except Exception:
                continue
            image, prompt = item
            try:
                res = self._infer(image, prompt)
                with self._lock:
                    self._latest = res
                now = time.perf_counter()
                self._inf_times.append(now)
                self._inf_ms = res["lat_ms"]
                self._inf_fps = len(self._inf_times) / max(
                    0.001, self._inf_times[-1] - self._inf_times[0]) if len(self._inf_times) > 1 else 0.0
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                log("ERROR", f"{self.name} 推理失败: {self.error}")

    def _apply(self, frame: Frame, res: dict) -> Frame:
        masks = res["masks"]
        scores = res["scores"]
        boxes = res["boxes"]
        h, w = frame.image.shape[:2]
        if res.get("size") != (w, h) and len(masks):
            # 帧尺寸变化：缩放缓存掩码与框
            nh, nw = res["size"][1], res["size"][0]
            masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                              for m in masks]) if len(masks) else masks
            boxes = boxes * np.array([w / nw, h / nh, w / nw, h / nh], dtype=np.float32)
        branch = "interactive" if res.get("text") == "interactive" else "concept+geometry"
        label = "sam3" if branch == "interactive" else (res.get("text") or "sam3")
        frame.boxes = []
        for i in range(len(masks)):
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            frame.add_box(label, float(scores[i]), x1, y1, x2, y2,
                          sam3_instance=i, segment=True)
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
        frame.meta["sam3"] = {
            "instances": int(len(masks)),
            "branch": branch,
            "lat_ms": round(float(res.get("lat_ms", 0)), 1),
            "text": label,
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
