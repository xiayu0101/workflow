"""多算法目标跟踪节点：SORT / ByteTrack / DeepSORT / OC-SORT / BoT-SORT。

接在 ObjectDetector 之后，把 frame.boxes 里的检测框关联成带 track_id 的轨迹，
供 WebDisplay 显示（画面上以不同颜色标注 #ID）或下游节点消费。

- 全部算法零新增必需依赖：仅需 numpy + OpenCV，scipy 用于匈牙利最优匹配（无则贪心）。
- DeepSORT / BoT-SORT 默认用轻量 HSV 颜色直方图 + 空间颜色作为外观特征；
  若填了 `reid_model`（ReID ONNX 模型路径），会自动用 onnxruntime 提取嵌入向量。
- 兼容异步检测：同一批缓存框被连续多帧重复携带时复用上次关联结果，
  但空检测帧仍走正常 miss 推进轨迹年龄，避免目标消失后轨迹永不过期。
"""
from __future__ import annotations

import copy
import os

import cv2
import numpy as np

from ..core import Box, Frame, Node, log, register

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:                      # 零依赖兜底
    linear_sum_assignment = None

# 4 维测量（cx, cy, w, h）的卡方 95% 分位，用于 DeepSORT 马氏距离门控
_CHI2_4D = 9.488


# ---------------------------------------------------------------------------
# 基础几何与匹配
# ---------------------------------------------------------------------------
def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _to_cxcyah(box):
    x1, y1, x2, y2 = box
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h


def _from_cxcyah(cx, cy, w, h):
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def _match(cost, thr: float):
    """匈牙利一对一匹配，返回 [(row, col), ...]；cost[r][c] <= thr 视为可接受。"""
    if not cost or not cost[0]:
        return []
    C = np.asarray(cost, dtype=np.float64)
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(C)
        return [(int(r), int(c)) for r, c in zip(rows, cols) if C[r, c] <= thr]
    # 贪心兜底：按代价从低到高配对
    pairs = sorted((float(C[r][c]), r, c)
                   for r in range(C.shape[0]) for c in range(C.shape[1]))
    used_r, used_c, out = set(), set(), []
    for val, r, c in pairs:
        if val > thr or r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        out.append((r, c))
    return out


def _match_iou(track_boxes, dets, thr: float):
    """按 IoU 做一对一匹配（cost = -IoU，可接受条件 IoU >= thr）。"""
    if not track_boxes or not dets:
        return []
    costs = [[-_iou(tb, b.coord) for b in dets] for tb in track_boxes]
    return _match(costs, -thr)


def _cosine_dist(a, b) -> float:
    if a is None or b is None:
        return 1.0
    return float(np.clip(1.0 - np.dot(a, b), 0.0, 2.0))


# ---------------------------------------------------------------------------
# 8 维恒速卡尔曼滤波（ByteTrack / DeepSORT / BoT-SORT 共用）
# ---------------------------------------------------------------------------
class _Kalman:
    """状态 [cx, cy, w, h, vx, vy, vw, vh]，观测 [cx, cy, w, h]。"""

    def __init__(self, box, dt: float = 1.0):
        cx, cy, w, h = _to_cxcyah(box)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], np.float64)
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = dt
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)
        sp, sv = 1.0 / 20.0, 1.0 / 160.0
        self.P = np.diag(
            [(sp * h) ** 2] * 2 + [(sp * w) ** 2] * 2
            + [(sv * h) ** 2] * 2 + [(sv * w) ** 2] * 2
        )
        self.Q = np.diag(
            [(sp * h / 4) ** 2] * 2 + [(sp * w / 4) ** 2] * 2
            + [(sv * h / 10) ** 2] * 2 + [(sv * w / 10) ** 2] * 2
        )
        self.R = np.diag([(sp * h) ** 2] * 2 + [(sp * w) ** 2] * 2)
        self.S = self.H @ self.P @ self.H.T + self.R
        self.S_inv = np.linalg.inv(self.S)

    def predict(self, shift=(0.0, 0.0)):
        self.x = self.F @ self.x
        self.x[0] += shift[0]
        self.x[1] += shift[1]
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.S = self.H @ self.P @ self.H.T + self.R
        self.S_inv = np.linalg.inv(self.S)
        return _from_cxcyah(*self.x[:4])

    def update(self, box):
        m = np.array(_to_cxcyah(box), np.float64)
        y = m - self.H @ self.x
        K = self.P @ self.H.T @ self.S_inv
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.S = self.H @ self.P @ self.H.T + self.R
        self.S_inv = np.linalg.inv(self.S)
        return _from_cxcyah(*self.x[:4])

    def mahalanobis(self, box) -> float:
        y = np.array(_to_cxcyah(box), np.float64) - self.H @ self.x
        return float(max(0.0, y @ self.S_inv @ y))


# ---------------------------------------------------------------------------
# 轨迹
# ---------------------------------------------------------------------------
class _Track:
    """一条轨迹：位置、类别、外观特征、速度与命中/丢失计数。"""

    __slots__ = ("id", "label", "conf", "box", "age", "hits", "streak", "vel",
                 "kalman", "feat", "obs")

    def __init__(self, tid: int, label: str, conf: float, box,
                 kalman=False, feat=None):
        self.id = tid
        self.label = label
        self.conf = conf
        self.box = tuple(float(v) for v in box)
        self.age = 0           # 连续未匹配帧数
        self.hits = 1          # 累计命中帧数
        self.streak = 1        # 连续命中帧数
        self.vel = (0.0, 0.0)  # 中心点位移（恒速预测）
        self.kalman = _Kalman(box) if kalman else None
        self.feat = feat
        self.obs = []          # OC-SORT 观测历史（中心点）

    def predict(self, shift=(0.0, 0.0)):
        if self.kalman is not None:
            return self.kalman.predict(shift)
        if self.age == 0:
            return self.box
        vx, vy = self.vel
        return (self.box[0] + vx, self.box[1] + vy,
                self.box[2] + vx, self.box[3] + vy)

    def update(self, label: str, conf: float, box, feat=None, update_feat=True):
        cx0, cy0 = _center(self.box)
        cx1, cy1 = _center(box)
        self.vel = (0.5 * self.vel[0] + 0.5 * (cx1 - cx0),
                    0.5 * self.vel[1] + 0.5 * (cy1 - cy0))
        self.label, self.conf = label, conf
        self.box = tuple(float(v) for v in box)
        if self.kalman is not None:
            self.kalman.update(self.box)
        if update_feat and feat is not None:
            if self.feat is None:
                self.feat = feat
            else:
                self.feat = 0.7 * self.feat + 0.3 * feat
                n = np.linalg.norm(self.feat)
                if n > 0:
                    self.feat = self.feat / n
        self.obs.append((cx1, cy1))
        if len(self.obs) > 30:
            self.obs.pop(0)
        self.age, self.hits, self.streak = 0, self.hits + 1, self.streak + 1

    def touch(self):
        """ByteTrack 低置信度框续命：不更新状态/外观，只重置 age。"""
        self.age = 0
        self.streak += 1

    def miss(self):
        self.age += 1
        self.streak = 0


# ---------------------------------------------------------------------------
# 外观特征：可选 ReID ONNX，否则用轻量 HSV 直方图 + 3x3 空间颜色
# ---------------------------------------------------------------------------
def _extract_feature(img, box, reid_sess=None):
    h, w = img.shape[:2]
    x1, y1 = max(0, min(w, int(round(box[0])))), max(0, min(h, int(round(box[1]))))
    x2, y2 = max(x1 + 1, min(w, int(round(box[2])))), max(y1 + 1, min(h, int(round(box[3]))))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if reid_sess is not None:
        try:
            resize = cv2.resize(crop, (64, 128))[..., ::-1].astype(np.float32) / 255.0
            resize = (resize - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
                [0.229, 0.224, 0.225], np.float32)
            blob = np.ascontiguousarray(resize.transpose(2, 0, 1)[None])
            inp = reid_sess.get_inputs()[0].name
            out = reid_sess.run(None, {inp: blob})[0]
            vec = np.asarray(out, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(vec))
            return vec / n if n > 0 else None
        except Exception:
            pass
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).reshape(-1)
    spatial = cv2.resize(crop, (3, 3)).astype(np.float32).reshape(-1) / 255.0
    vec = np.concatenate([hist, spatial]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else None


def _cmc_shift(prev_img, cur_img):
    """BoT-SORT 相机运动补偿：相位相关估计全局平移 (dx, dy)。"""
    if prev_img is None or cur_img is None or prev_img.shape != cur_img.shape:
        return (0.0, 0.0)
    try:
        a = cv2.resize(cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        b = cv2.resize(cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        a -= a.mean()
        b -= b.mean()
        win = cv2.createHanningWindow((160, 90), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
        if abs(dx) > 40 or abs(dy) > 40 or not (np.isfinite(dx) and np.isfinite(dy)):
            return (0.0, 0.0)
        return (dx * prev_img.shape[1] / 160.0, dy * prev_img.shape[0] / 90.0)
    except Exception:
        return (0.0, 0.0)


@register
class ObjectTracker(Node):
    """多算法目标跟踪：SORT / ByteTrack / DeepSORT / OC-SORT / BoT-SORT。"""

    node_type = "ObjectTracker"
    node_label = "目标跟踪"
    category = "algorithm"
    params = [
        {"name": "algorithm", "label": "跟踪算法", "type": "select",
         "options": ["sort", "bytetrack", "deepsort", "ocsort", "botsort"],
         "default": "sort"},
        {"name": "max_age", "label": "轨迹保留帧数", "type": "number", "default": 30, "min": 1},
        {"name": "min_hits", "label": "确认前命中次数", "type": "number", "default": 1, "min": 1},
        {"name": "iou_threshold", "label": "关联 IoU 阈值", "type": "number",
         "default": 0.3, "min": 0, "max": 1},
        {"name": "same_label", "label": "仅关联同类目标", "type": "bool", "default": True},
        # 以下参数仅对对应算法生效，when 控制前端只显示当前算法需要的配置
        {"name": "track_thresh", "label": "高置信度阈值", "type": "number",
         "default": 0.5, "min": 0, "max": 1,
         "when": {"algorithm": ["bytetrack", "deepsort", "ocsort", "botsort"]}},
        {"name": "low_thresh", "label": "低置信度下限", "type": "number",
         "default": 0.1, "min": 0, "max": 1,
         "when": {"algorithm": ["bytetrack", "ocsort", "botsort"]}},
        {"name": "appearance_weight", "label": "外观权重", "type": "number",
         "default": 0.5, "min": 0, "max": 1,
         "when": {"algorithm": ["deepsort", "botsort"]}},
        {"name": "reid_model", "label": "ReID ONNX(空=颜色特征)", "type": "text", "default": "",
         "picker": "model",
         "when": {"algorithm": ["deepsort", "botsort"]}},
        {"name": "cmc", "label": "相机运动补偿", "type": "bool", "default": True,
         "when": {"algorithm": "botsort"}},
    ]

    def setup(self):
        self.algorithm = str(self.kwargs.get("algorithm", "sort")).lower()
        if self.algorithm not in ("sort", "bytetrack", "deepsort", "ocsort", "botsort"):
            log("WARN", f"{self.name} 未知跟踪算法 {self.algorithm}，回退 sort")
            self.algorithm = "sort"
        self.max_age = max(1, int(self.kwargs.get("max_age", 30)))
        self.min_hits = max(1, int(self.kwargs.get("min_hits", 1)))
        self.iou_threshold = float(self.kwargs.get("iou_threshold", 0.3))
        self.same_label = bool(self.kwargs.get("same_label", True))
        self.track_thresh = float(self.kwargs.get("track_thresh", 0.5))
        self.low_thresh = float(self.kwargs.get("low_thresh", 0.1))
        self.appearance_weight = float(self.kwargs.get("appearance_weight", 0.5))
        self.cmc = bool(self.kwargs.get("cmc", True))
        reid_path = str(self.kwargs.get("reid_model") or "").strip()
        self.reid_sess = None
        if reid_path and os.path.isfile(reid_path) and self.algorithm in ("deepsort", "botsort"):
            try:
                import onnxruntime as ort
                self.reid_sess = ort.InferenceSession(reid_path, providers=["CPUExecutionProvider"])
                log("INFO", f"{self.name} ReID ONNX 已加载: {reid_path}")
            except Exception as exc:
                log("WARN", f"{self.name} ReID 加载失败，改用颜色特征: {type(exc).__name__}: {exc}")
        self.tracks: list = []
        self._next_id = 1
        self._last_sig = None
        self._last_result: list = []
        self._prev_img = None
        log("INFO", f"{self.name} 目标跟踪已就绪 (算法={self.algorithm}, max_age={self.max_age}, "
                    f"min_hits={self.min_hits}, iou={self.iou_threshold}, "
                    f"特征={'ReID' if self.reid_sess else '颜色直方图'})")

    def teardown(self):
        self.tracks.clear()
        self._prev_img = None
        self.reid_sess = None

    # -- 主流程 -------------------------------------------------------------
    def process(self, frame: Frame) -> Frame:
        dets = list(frame.boxes)
        # 异步检测下同一批缓存框会被连续多帧重复携带：签名不变时直接复用上次结果，
        # 避免把「画面帧」当成「检测帧」推进轨迹年龄/速度。
        sig = tuple((b.label, int(round(b.x1)), int(round(b.y1)),
                     int(round(b.x2)), int(round(b.y2))) for b in dets)
        # 空检测帧必须正常推进轨迹 age，否则目标消失后轨迹永远不会过期
        if dets and sig == self._last_sig:
            frame.boxes = [copy.copy(b) for b in self._last_result]
            return frame
        self._last_sig = sig

        feats = None
        if self.algorithm in ("deepsort", "botsort"):
            feats = [_extract_feature(frame.image, b.coord, self.reid_sess) for b in dets]

        shift = (0.0, 0.0)
        if self.algorithm == "botsort" and self.cmc:
            shift = _cmc_shift(self._prev_img, frame.image)
            self._prev_img = frame.image

        fn = getattr(self, "_step_" + self.algorithm)
        fn(frame, dets, feats, shift)

        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        out = []
        for t in self.tracks:
            if t.age == 0 and t.hits >= self.min_hits:
                out.append(Box(t.label, t.conf, *t.box,
                               extra={"track_id": t.id, "hits": t.hits,
                                      "tracker": self.algorithm}))
        self._last_result = out
        frame.boxes = [copy.copy(b) for b in out]
        return frame

    # -- 公共工具 -----------------------------------------------------------
    def _groups(self, dets, low=False):
        """按类别分组，返回 {group_key: [det_idx, ...]}。"""
        groups: dict = {}
        for i, b in enumerate(dets):
            if low and not (self.low_thresh <= b.conf < self.track_thresh):
                continue
            if not low and b.conf < self.track_thresh:
                continue
            groups.setdefault(b.label if self.same_label else "", []).append(i)
        return groups

    def _available_tracks(self, label):
        return [i for i, t in enumerate(self.tracks)
                if (not self.same_label or t.label == label)]

    def _new_track(self, b, feat=None, kalman=False):
        t = _Track(self._next_id, b.label, b.conf, b.coord,
                   kalman=kalman, feat=feat)
        self._next_id += 1
        self.tracks.append(t)
        return t

    def _finish_misses(self, matched_t, matched_b, dets, feats=None):
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.miss()
        if self.algorithm == "sort":
            for i, b in enumerate(dets):
                if i not in matched_b:
                    self._new_track(b)
        else:
            for i, b in enumerate(dets):
                if i not in matched_b and b.conf >= self.track_thresh:
                    self._new_track(b, feat=(feats[i] if feats else None),
                                    kalman=(self.algorithm in
                                            ("bytetrack", "deepsort", "botsort")))

    # -- 1) SORT：IoU + 恒速预测，保持原有行为 -------------------------------
    def _step_sort(self, frame, dets, feats, shift):
        groups: dict = {}
        for i, b in enumerate(dets):
            groups.setdefault(b.label if self.same_label else "", []).append(i)

        matched_t, matched_b = set(), set()
        for _, idxs in groups.items():
            sub_tracks = [i for i, t in enumerate(self.tracks)
                          if i not in matched_t
                          and (not self.same_label or t.label == dets[idxs[0]].label)]
            sub_boxes = [dets[i] for i in idxs]
            for tr_i, sb_i in _match_iou([self.tracks[i].predict() for i in sub_tracks],
                                         sub_boxes, self.iou_threshold):
                ti, bi = sub_tracks[tr_i], idxs[sb_i]
                self.tracks[ti].update(dets[bi].label, dets[bi].conf, dets[bi].coord)
                matched_t.add(ti)
                matched_b.add(bi)
        self._finish_misses(matched_t, matched_b, dets)

    # -- 2) ByteTrack：Kalman + 高低置信度双阶段关联 -------------------------
    def _step_bytetrack(self, frame, dets, feats, shift):
        matched_t, matched_b = set(), set()
        preds = [t.predict() for t in self.tracks]

        for stage, low in enumerate((False, True)):
            thr = self.iou_threshold if not low else min(self.iou_threshold, 0.5)
            for _, idxs in self._groups(dets, low=low).items():
                sub_t = [i for i in self._available_tracks(dets[idxs[0]].label)
                         if i not in matched_t]
                if not sub_t:
                    continue
                sub_boxes = [dets[i] for i in idxs]
                pairs = _match_iou([preds[i] for i in sub_t], sub_boxes, thr)
                for tr_i, sb_i in pairs:
                    ti, bi = sub_t[tr_i], idxs[sb_i]
                    b = dets[bi]
                    if low:
                        self.tracks[ti].touch()   # 低置信度框不污染状态
                    else:
                        self.tracks[ti].update(b.label, b.conf, b.coord)
                    matched_t.add(ti)
                    matched_b.add(bi)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.miss()
        for i, b in enumerate(dets):
            if i not in matched_b and b.conf >= self.track_thresh:
                self._new_track(b, kalman=True)

    # -- 3) DeepSORT：级联匹配 + 马氏运动门控 + 外观余弦距离 -----------------
    def _step_deepsort(self, frame, dets, feats, shift):
        matched_t, matched_b = set(), set()
        preds = [t.predict() for t in self.tracks]

        # 按轨迹年龄从小到大级联（DeepSORT matching cascade）
        for age in range(0, self.max_age + 1):
            candidates = [i for i, t in enumerate(self.tracks)
                          if i not in matched_t and t.age == age]
            if not candidates:
                continue
            for _, idxs in self._groups(dets).items():
                sub_t = [i for i in candidates
                         if not self.same_label or self.tracks[i].label == dets[idxs[0]].label]
                if not sub_t:
                    continue
                cost = []
                for ti in sub_t:
                    row = []
                    for bi in idxs:
                        maha = self.tracks[ti].kalman.mahalanobis(dets[bi].coord)
                        if maha > _CHI2_4D:
                            row.append(1e6)       # 运动门控拒绝
                        else:
                            app = _cosine_dist(self.tracks[ti].feat, feats[bi])
                            row.append(self.appearance_weight * app
                                       + (1 - self.appearance_weight) * (maha / _CHI2_4D))
                    cost.append(row)
                for tr_i, sb_i in _match(cost, 1.0):
                    ti, bi = sub_t[tr_i], idxs[sb_i]
                    b = dets[bi]
                    self.tracks[ti].update(b.label, b.conf, b.coord, feats[bi])
                    matched_t.add(ti)
                    matched_b.add(bi)

        # 级联后对长时间丢失轨迹补一次 IoU 关联
        for _, idxs in self._groups(dets).items():
            sub_t = [i for i in self._available_tracks(dets[idxs[0]].label)
                     if i not in matched_t and self.tracks[i].age > 0]
            if not sub_t:
                continue
            for tr_i, sb_i in _match_iou([preds[i] for i in sub_t],
                                         [dets[i] for i in idxs], self.iou_threshold):
                ti, bi = sub_t[tr_i], idxs[sb_i]
                b = dets[bi]
                self.tracks[ti].update(b.label, b.conf, b.coord, feats[bi])
                matched_t.add(ti)
                matched_b.add(bi)

        self._finish_misses(matched_t, matched_b, dets, feats)

    # -- 4) OC-SORT：观测中心动量 + 虚拟轨迹恢复 -----------------------------
    def _step_ocsort(self, frame, dets, feats, shift):
        matched_t, matched_b = set(), set()
        preds = []
        for t in self.tracks:
            if t.kalman is not None:
                t.kalman = None
            vx, vy = t.vel
            if t.age > 0 and len(t.obs) >= 2:
                # 观测中心动量：用最后两次观测位移替代恒速预测
                vx = (t.obs[-1][0] - t.obs[-2][0]) * min(t.age, 5)
                vy = (t.obs[-1][1] - t.obs[-2][1]) * min(t.age, 5)
            p = t.predict()
            preds.append((p[0] + vx, p[1] + vy, p[2] + vx, p[3] + vy))

        for stage, low in enumerate((False, True)):
            thr = self.iou_threshold if not low else min(self.iou_threshold, 0.5)
            for _, idxs in self._groups(dets, low=low).items():
                sub_t = [i for i in self._available_tracks(dets[idxs[0]].label)
                         if i not in matched_t]
                if not sub_t:
                    continue
                sub_boxes = [dets[i] for i in idxs]
                pairs = _match_iou([preds[i] for i in sub_t], sub_boxes, thr)
                for tr_i, sb_i in pairs:
                    ti, bi = sub_t[tr_i], idxs[sb_i]
                    b = dets[bi]
                    if low:
                        self.tracks[ti].touch()
                    else:
                        self.tracks[ti].update(b.label, b.conf, b.coord)
                    matched_t.add(ti)
                    matched_b.add(bi)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.miss()
        for i, b in enumerate(dets):
            if i not in matched_b and b.conf >= self.track_thresh:
                self._new_track(b)

    # -- 5) BoT-SORT：CMC + 双阶段 + 外观/IoU 融合 + 方向一致性 --------------
    def _step_botsort(self, frame, dets, feats, shift):
        matched_t, matched_b = set(), set()
        preds = [t.predict(shift) for t in self.tracks]

        # 第一阶段：高置信度，IoU 与外观余弦距离融合 + 方向一致性校验
        for _, idxs in self._groups(dets, low=False).items():
            sub_t = [i for i in self._available_tracks(dets[idxs[0]].label)
                     if i not in matched_t]
            if not sub_t:
                continue
            cost = []
            for ti in sub_t:
                t = self.tracks[ti]
                row = []
                for bi in idxs:
                    b = dets[bi]
                    iou = _iou(preds[ti], b.coord)
                    app = _cosine_dist(t.feat, feats[bi]) if t.feat is not None else None
                    if app is not None:
                        score = ((1 - self.appearance_weight) * iou
                                 + self.appearance_weight * (1 - app))
                    else:
                        score = iou
                    # 方向一致性：速度方向与观测位移方向相反时降权
                    if t.age == 0 and (abs(t.vel[0]) + abs(t.vel[1])) > 2:
                        dx, dy = _center(b.coord)[0] - _center(t.box)[0], \
                                 _center(b.coord)[1] - _center(t.box)[1]
                        vn = np.hypot(*t.vel)
                        dn = np.hypot(dx, dy)
                        if vn > 0 and dn > 0:
                            cos = (t.vel[0] * dx + t.vel[1] * dy) / (vn * dn)
                            if cos < -0.3:
                                score *= 0.5
                    row.append(-score)
                cost.append(row)
            for tr_i, sb_i in _match(cost, -self.iou_threshold * 0.6):
                ti, bi = sub_t[tr_i], idxs[sb_i]
                b = dets[bi]
                self.tracks[ti].update(b.label, b.conf, b.coord, feats[bi])
                matched_t.add(ti)
                matched_b.add(bi)

        # 第二阶段：低置信度框 IoU 续命（ByteTrack 机制）
        for _, idxs in self._groups(dets, low=True).items():
            sub_t = [i for i in self._available_tracks(dets[idxs[0]].label)
                     if i not in matched_t]
            if not sub_t:
                continue
            for tr_i, sb_i in _match_iou([preds[i] for i in sub_t],
                                         [dets[i] for i in idxs],
                                         min(self.iou_threshold, 0.5)):
                ti, bi = sub_t[tr_i], idxs[sb_i]
                self.tracks[ti].touch()
                matched_t.add(ti)
                matched_b.add(bi)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.miss()
        for i, b in enumerate(dets):
            if i not in matched_b and b.conf >= self.track_thresh:
                self._new_track(b, feat=feats[i], kalman=True)
