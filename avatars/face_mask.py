# -*- coding: utf-8 -*-
"""384 贴回的掩码混合。

移植自 hyfevian/wav2lip384 `inference.py::FaceStabilizer.blend_frames`，并做两点生产化调整：

1. dlib 68 点脸轮廓（0..17）之外，向下扩展 neck-lower 到 bbox 底边。
   官方纯轮廓掩码在 4K 上会让下巴运动只剩硬贴的 ~83%，出现“嘴动下巴不动”；
   加上向下扩展后实测 99.8%，与硬贴一致。
2. 色差匹配用核心区 mean/std + 256 项 LUT，混合用 cv2.blendLinear；
   官方逐通道 float 运算约 8.8ms，这里约 7.4ms（bbox 420x543）。
   官方默认的全帧拉普拉斯平滑在 4K 上约 280ms/帧，不移植。

掩码外一律保留原帧：头发、额头、耳朵、背景不会出现贴图框。
"""

import os
import threading

import cv2
import numpy as np

from utils.logger import logger

_LOCK = threading.Lock()
_PREDICTOR = None
_PREDICTOR_ERROR = None
_WARNED = False

DEFAULT_PREDICTOR = "./models/dlib/shape_predictor_68_face_landmarks.dat"


def _mode():
    return (os.environ.get("ZL_WAV2LIP_MASK") or "auto").strip().lower()


def enabled_for(face_size, mode=None):
    """auto：只对 384 人脸启用；all/on：所有 wav2lip 形象；off：保持整块硬贴。

    light：只对 256/96 的 2D Wav2Lip 做“脸轮廓羽化 + 色差”轻量掩码，
    不加脖子/眼鼻孔/唇色 ring，用来消 720/1080 hard paste 的 bbox 硬接缝。
    mode 可由 avatar.json effective_params.wav2lip_mask 覆盖；None 时读全局 env。
    """
    mode = (mode or _mode() or "auto").strip().lower()
    if mode in ("0", "off", "false", "no"):
        return False
    if mode in ("1", "on", "all", "true", "yes"):
        return True
    if mode == "light":
        return 0 < int(face_size or 0) <= 256
    if mode in ("official", "official384", "face_stabilizer"):
        return int(face_size or 0) >= 384
    return int(face_size or 0) >= 384


def _predictor():
    global _PREDICTOR, _PREDICTOR_ERROR
    if _PREDICTOR is not None or _PREDICTOR_ERROR is not None:
        return _PREDICTOR
    with _LOCK:
        if _PREDICTOR is not None or _PREDICTOR_ERROR is not None:
            return _PREDICTOR
        path = os.environ.get("ZL_DLIB_LANDMARKS") or DEFAULT_PREDICTOR
        try:
            import dlib

            if not os.path.exists(path):
                raise FileNotFoundError(path)
            _PREDICTOR = dlib.shape_predictor(path)
            logger.info("[face_mask] dlib 68 点模型已加载: %s", path)
        except Exception as exc:  # noqa: BLE001
            _PREDICTOR_ERROR = str(exc)
            logger.warning("[face_mask] dlib 不可用，掩码降级为几何形状: %s", exc)
    return _PREDICTOR


def _landmark_mask(pred_bgr):
    """脸轮廓 + 脖子扩展 + 底角窗口 + 眼睛孔。返回 (uint8 掩码, 68 点) 或 (None, None)。"""
    h, w = pred_bgr.shape[:2]
    predictor = _predictor()
    if predictor is None or not w or not h:
        return None, None

    import dlib

    gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    with _LOCK:
        shape = predictor(gray, dlib.rectangle(0, 0, w - 1, h - 1))
    pts = np.array([[shape.part(k).x, shape.part(k).y] for k in range(68)], np.float32)

    base = np.zeros((h, w), np.uint8)
    cv2.fillPoly(base, [pts[0:17].astype(np.int32)], 255)
    if not base.any():
        return None, None

    # neck-lower：jaw 有像素的列，从下巴往下填到 bbox 底边。
    neck = np.maximum.accumulate(base, axis=0)
    chin_y = int(pts[8][1])
    neck[: max(0, chin_y - 2)] = 0
    mask = np.maximum(base, neck)

    # 先模糊、再收边：模糊的 reflect 边界会把底边抬回 ~0.5，
    # 顺序反过来（ramp -> blur）会让 bbox 底边留下一条可见过渡。
    # fade 自适应：模型输出的下巴可能贴近 bbox 底边（实测有帧 chin 距底仅 5px），
    # 固定 13px 会把下巴一起压掉；这里保证 fade 至少留出下巴以上 6px。
    mask = cv2.GaussianBlur(mask, (31, 31), 15)
    fade = int(min(13, max(2, h - chin_y)))
    if fade > 1:
        ramp = np.ones((h, 1), np.float32)
        ramp[-fade:, 0] = np.linspace(1.0, 0.0, fade)
        mask = (mask.astype(np.float32) * ramp).astype(np.uint8)

    # 脖子扩展会把 bbox 底部左右外角的背景也混进来（绿幕/墙面压暗成黑影）。
    # 只压外角：x < 0.20W / x > 0.80W 淡出，y 从下巴上方 20px 才生效；
    # 下巴 ROI 的 alpha 与不加窗口时逐像素一致，不影响下巴形状。
    xz = max(8, int(w * 0.20))
    win_fade = 30.0
    xs = np.arange(w, dtype=np.float32)[None, :]
    wx = np.minimum(
        np.clip((xs - xz) / win_fade, 0.0, 1.0),
        np.clip((w - xz - xs) / win_fade, 0.0, 1.0),
    )
    ys = np.arange(h, dtype=np.float32)[:, None]
    vy = np.clip((ys - (chin_y - 20)) / win_fade, 0.0, 1.0)
    win = 1.0 - (1.0 - wx) * vy
    mask = (mask.astype(np.float32) * win).astype(np.uint8)

    # 保留原眼：下颌闭合弦高于眼睛（pts[0:17] 会覆盖眼睛），
    # 挖掉双眼+眉毛，避免模型把眼睛换成糊的/错的输出。
    hole = np.zeros((h, w), np.uint8)
    for idxs in (
        range(36, 42),  # 左眼
        range(42, 48),  # 右眼
        range(17, 22),  # 左眉
        range(22, 27),  # 右眉
        range(27, 36),  # 鼻子：张嘴时模型会把鼻子带着轻微位移，保留 4K 原鼻
    ):
        cv2.fillPoly(hole, [pts[list(idxs)].astype(np.int32)], 255)
    if hole.any():
        k = max(7, int(w * 0.05)) | 1
        hole = cv2.dilate(hole, np.ones((k, k), np.uint8))
        hole = cv2.GaussianBlur(hole, (31, 31), 0).astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) * (1.0 - hole)).astype(np.uint8)

    return mask, pts


def _light_landmark_mask(pred_bgr):
    """256/96 轻量掩码：只取 dlib 脸轮廓 + 羽化，不加脖子/眼鼻/唇色。

    目标只是把 hard paste 的 bbox 硬接缝羽化掉；嘴型/颜色仍完全由 256 模型输出，
    避免 4K 那套脖子扩展/挖孔在小脸上引入新的嘴周蒙版。
    """
    h, w = pred_bgr.shape[:2]
    predictor = _predictor()
    if predictor is None or not w or not h:
        return None, None
    import dlib

    gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    with _LOCK:
        shape = predictor(gray, dlib.rectangle(0, 0, w - 1, h - 1))
    pts = np.array([[shape.part(k).x, shape.part(k).y] for k in range(68)], np.float32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts[0:17].astype(np.int32)], 255)
    if not mask.any():
        return None, None
    mask = cv2.GaussianBlur(mask, (31, 31), 15)
    return mask, pts


def _face_contour_mask(pred_bgr):
    """官方 `_wav2lip384/FaceStabilizer` 的脸轮廓 mask：只取 0..17，不加脖子/眼鼻。

    官方 `margin=0.1` 在像素上是极小内缩，这里按 0 处理；`GaussianBlur(31,15)`。
    相比我们的 neck-lower 扩展，mask 在脸轮廓处自然淡出，不会在 bbox 底边截断下巴。
    """
    h, w = pred_bgr.shape[:2]
    predictor = _predictor()
    if predictor is None or not w or not h:
        return None, None
    import dlib

    gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    with _LOCK:
        shape = predictor(gray, dlib.rectangle(0, 0, w - 1, h - 1))
    pts = np.array([[shape.part(k).x, shape.part(k).y] for k in range(68)], np.float32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts[0:17].astype(np.int32)], 255)
    if not mask.any():
        return None, None
    mask = cv2.GaussianBlur(mask, (31, 31), 15)
    return mask, pts


def _geometry_mask(h, w):
    """dlib 不可用时的兜底：下半脸椭圆 + 脖子梯形，仍保留下巴跟随。"""
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        mask,
        (int(w * 0.5), int(h * 0.66)),
        (max(4, int(w * 0.42)), max(4, int(h * 0.34))),
        0,
        0,
        360,
        255,
        -1,
    )
    poly = np.array(
        [
            [int(w * 0.28), int(h * 0.62)],
            [int(w * 0.72), int(h * 0.62)],
            [int(w * 0.72), h - 1],
            [int(w * 0.28), h - 1],
        ],
        np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    return cv2.GaussianBlur(mask, (31, 31), 15)


def _color_match(pred, orig, mask):
    """核心区逐通道 mean/std 对齐，用 LUT 实现；sp≈0 的通道跳过。"""
    core = (mask > 128).astype(np.uint8) * 255
    if int(cv2.countNonZero(core)) < 200:
        return pred
    try:
        mo, so = cv2.meanStdDev(orig, mask=core)
        mp, sp = cv2.meanStdDev(pred, mask=core)
    except cv2.error:
        return pred
    mo, so = mo.ravel(), so.ravel()
    mp, sp = mp.ravel(), sp.ravel()
    out = pred.copy()
    table = np.arange(256, dtype=np.float32)
    for c in range(3):
        if sp[c] < 1e-3:
            continue
        lut = np.clip((table - mp[c]) * (so[c] / sp[c]) + mo[c], 0, 255).astype(np.uint8)
        out[..., c] = cv2.LUT(pred[..., c], lut)
    return out


def _lip_match(pred, orig, pts):
    """嘴唇色差匹配：只碰唇皮肤，不碰嘴内/牙齿/唇周皮肤。

    旧实现把 pts[48:68] 直接 fillPoly：外唇 48..59 和内唇 60..67 连成一个自交
    多边形，统计里混入牙齿/口腔高光；张嘴时 mean/std 偏移会把唇色和唇周一起提亮，
    出现白色光圈。现在改为：
    - 外唇 48..59 减内唇 60..67（再膨胀）→ 只取唇皮肤 ring，排除牙齿/口腔；
    - mean/std 只在 ring 上统计，std 比夹 0.9~1.15、色偏夹 ±15，避免高对比放大；
    - 只在外唇 ring 内（收 3px + 小羽化）应用，默认强度 0.5。
    可用 ZL_WAV2LIP_LIP_MATCH=0 关闭；ZL_WAV2LIP_LIP_MATCH_STRENGTH 调强度。
    """
    if os.environ.get("ZL_WAV2LIP_LIP_MATCH", "1").strip().lower() in ("0", "off", "false", "no"):
        return pred
    try:
        strength = float(os.environ.get("ZL_WAV2LIP_LIP_MATCH_STRENGTH", "0.5") or 0.5)
    except (TypeError, ValueError):
        strength = 0.5
    strength = min(1.0, max(0.0, strength))
    if strength <= 0:
        return pred

    h, w = pred.shape[:2]
    outer = np.zeros((h, w), np.uint8)
    cv2.fillPoly(outer, [pts[48:60].astype(np.int32)], 255)
    inner = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inner, [pts[60:68].astype(np.int32)], 255)
    # 内唇再膨胀，确保牙齿/口腔/唇内侧阴影不进入统计
    inner = cv2.dilate(inner, np.ones((7, 7), np.uint8))
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(inner))
    if int(cv2.countNonZero(ring)) < 100:
        return pred

    try:
        mo, so = cv2.meanStdDev(orig, mask=ring)
        mp, sp = cv2.meanStdDev(pred, mask=ring)
    except cv2.error:
        return pred
    mo, so = mo.ravel(), np.maximum(so.ravel(), 1e-3)
    mp, sp = mp.ravel(), np.maximum(sp.ravel(), 1e-3)
    adj = pred.copy()
    table = np.arange(256, dtype=np.float32)
    for c in range(3):
        ratio = float(np.clip(so[c] / sp[c], 0.9, 1.15))
        shift = float(np.clip(mo[c] - mp[c], -15.0, 15.0))
        lut = np.clip((table - mp[c]) * ratio + mp[c] + shift, 0, 255).astype(np.uint8)
        adj[..., c] = cv2.LUT(pred[..., c], lut)
    # 只在外唇 ring 内部收 3px + 小羽化；唇周皮肤 alpha=0，不会再出现白边/光圈
    ring_inner = cv2.erode(ring, np.ones((3, 3), np.uint8))
    feather = cv2.GaussianBlur(ring_inner, (5, 5), 0).astype(np.float32) / 255.0 * strength
    out = pred.astype(np.float32) * (1.0 - feather[..., None]) + adj.astype(np.float32) * feather[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_detail(pred, orig, pts):
    """把原帧的高频细节回填到模型输出（只补纹理，不动颜色/低频）。

    只在脸颊/下颌外侧生效：避开嘴（防止双唇）和下巴（防止双下巴/重影）。
    """
    h, w = pred.shape[:2]
    mouth = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mouth, [pts[48:68].astype(np.int32)], 255)
    k = max(9, int(w * 0.12)) | 1
    mouth = cv2.dilate(mouth, np.ones((k, k), np.uint8))
    mouth = cv2.GaussianBlur(mouth, (31, 31), 0).astype(np.float32) / 255.0

    guard = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        guard,
        (int(pts[8][0]), int(pts[8][1]) - 5),
        (max(10, int(w * 0.18)), max(8, int(h * 0.10))),
        0,
        0,
        360,
        255,
        -1,
    )
    guard = cv2.GaussianBlur(guard, (31, 31), 0).astype(np.float32) / 255.0

    detail = orig.astype(np.float32) - cv2.GaussianBlur(orig, (0, 0), 1.5).astype(np.float32)
    weight = (0.8 * (1.0 - mouth) * (1.0 - guard))[..., None]
    return np.clip(pred.astype(np.float32) + detail * weight, 0, 255).astype(np.uint8)


class MaskBlender:
    """每个 avatar 实例一个，保存逐帧掩码 EMA 状态；predictor 全局共享。"""

    def __init__(self, mode=None):
        try:
            alpha = float(os.environ.get("ZL_WAV2LIP_MASK_ALPHA", "1.0"))
        except (TypeError, ValueError):
            alpha = 1.0
        self.alpha = min(1.0, max(0.0, alpha))
        mode = (mode or _mode() or "auto").strip().lower()
        self.mode = mode
        self.light = mode == "light"
        self.official = mode in ("official", "official384", "face_stabilizer")
        self._prev_mask = None
        self._prev_mask_small = None
        # 会话构造时预加载 dlib，避免第一句话第一帧 500~700ms 的加载尖峰
        try:
            _predictor()
        except Exception:
            pass

    def blend_384(self, pred_small, pred_bbox, orig):
        """官方 384 快速贴回：dlib/mask 在 384×384 上做，再 resize 到 bbox。

        对齐 `_wav2lip384/inference.py::FaceStabilizer.blend_frames`：
        - dlib 只跑 384 预测脸（不是 4K bbox），成本从 55~64ms 降到 ~15~25ms；
        - 脸轮廓 mask + GaussianBlur，再放大到 bbox；
        - 逐通道 mean/std 色差匹配后向量化混合。
        脖子扩展在 384 上做（很便宜）；眼/鼻孔、唇色 ring、高频 detail 默认不做。
        """
        global _WARNED
        try:
            pred_small = np.asarray(pred_small, dtype=np.uint8)
            if pred_small.ndim == 2:
                pred_small = cv2.cvtColor(pred_small, cv2.COLOR_GRAY2BGR)
            if pred_small.ndim != 3:
                return None
            h, w = pred_small.shape[:2]
            if self.official:
                # 4K 还原官方 FaceStabilizer：只取脸轮廓 0..17，不加脖子/眼鼻/底角窗口
                mask, pts = _face_contour_mask(pred_small)
                if mask is None:
                    mask = _geometry_mask(h, w)
            else:
                predictor = _predictor()
                if predictor is not None:
                    import dlib

                    gray = cv2.cvtColor(pred_small, cv2.COLOR_BGR2GRAY)
                    with _LOCK:
                        shape = predictor(gray, dlib.rectangle(0, 0, w - 1, h - 1))
                    pts = np.array(
                        [[shape.part(k).x, shape.part(k).y] for k in range(68)], np.float32
                    )
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [pts[0:17].astype(np.int32)], 255)
                    # 脖子：jaw 有像素的列从下巴往下填到底边（384 上几乎零成本）
                    neck = np.maximum.accumulate(mask, axis=0)
                    chin_y = int(pts[8][1])
                    neck[: max(0, chin_y - 2)] = 0
                    mask = np.maximum(mask, neck)
                    fade = int(min(13, max(2, h - chin_y)))
                    if fade > 1:
                        ramp = np.ones((h, 1), np.float32)
                        ramp[-fade:, 0] = np.linspace(1.0, 0.0, fade)
                        mask = (mask.astype(np.float32) * ramp).astype(np.uint8)
                    mask = cv2.GaussianBlur(mask, (31, 31), 15)
                    # 保留原眼/眉/鼻（384 上成本很低），避免模型把眼睛换糊
                    hole = np.zeros((h, w), np.uint8)
                    for idxs in (
                        range(36, 42), range(42, 48),
                        range(17, 22), range(22, 27),
                        range(27, 36),
                    ):
                        cv2.fillPoly(hole, [pts[list(idxs)].astype(np.int32)], 255)
                    if hole.any():
                        k = max(7, int(w * 0.05)) | 1
                        hole = cv2.dilate(hole, np.ones((k, k), np.uint8))
                        hole = cv2.GaussianBlur(hole, (31, 31), 0).astype(np.float32) / 255.0
                        mask = (mask.astype(np.float32) * (1.0 - hole)).astype(np.uint8)
                    # 底角窗口：脖子扩展会把 bbox 底部左右外角背景混进来
                    xz = max(8, int(w * 0.20))
                    win_fade = 30.0
                    xs = np.arange(w, dtype=np.float32)[None, :]
                    wx = np.minimum(
                        np.clip((xs - xz) / win_fade, 0.0, 1.0),
                        np.clip((w - xz - xs) / win_fade, 0.0, 1.0),
                    )
                    ys = np.arange(h, dtype=np.float32)[:, None]
                    vy = np.clip((ys - (chin_y - 20)) / win_fade, 0.0, 1.0)
                    win = 1.0 - (1.0 - wx) * vy
                    mask = (mask.astype(np.float32) * win).astype(np.uint8)
                else:
                    mask = _geometry_mask(h, w)

            if (
                self.alpha < 1.0
                and self._prev_mask_small is not None
                and self._prev_mask_small.shape == mask.shape
            ):
                mask = (
                    self.alpha * mask.astype(np.float32)
                    + (1.0 - self.alpha) * self._prev_mask_small.astype(np.float32)
                ).astype(np.uint8)
            self._prev_mask_small = mask

            mask = cv2.resize(
                mask, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32) / 255.0

            mean_o, std_o = cv2.meanStdDev(orig)
            mean_p, std_p = cv2.meanStdDev(pred_bbox)
            mean_o = mean_o.reshape(1, 1, 3).astype(np.float32)
            std_o = std_o.reshape(1, 1, 3).astype(np.float32)
            mean_p = mean_p.reshape(1, 1, 3).astype(np.float32)
            std_p = std_p.reshape(1, 1, 3).astype(np.float32)
            scale = np.where(std_p > 1.0, std_o / np.maximum(std_p, 1e-3), 1.0)
            scale = np.clip(scale, 0.9, 1.15)
            pred_n = np.clip(
                (pred_bbox.astype(np.float32) - mean_p) * scale + mean_o, 0, 255
            ).astype(np.uint8)
            # C++ 混合，比 numpy 三通道 float 逐像素快；mask 是单通道 0..1
            return cv2.blendLinear(pred_n, orig, mask, 1.0 - mask)
        except Exception as exc:  # noqa: BLE001
            if not _WARNED:
                _WARNED = True
                logger.warning("[face_mask] 384 快速混合失败，回退整块贴回: %s", exc)
            return None

    def _build_mask(self, pred):
        if self.official:
            mask, pts = _face_contour_mask(pred)
        elif self.light:
            mask, pts = _light_landmark_mask(pred)
        else:
            mask, pts = _landmark_mask(pred)
        if mask is None:
            mask, pts = _geometry_mask(pred.shape[0], pred.shape[1]), None
        if self.alpha < 1.0 and self._prev_mask is not None:
            if self._prev_mask.shape == mask.shape:
                mask = (
                    self.alpha * mask.astype(np.float32)
                    + (1.0 - self.alpha) * self._prev_mask.astype(np.float32)
                ).astype(np.uint8)
        self._prev_mask = mask
        return mask, pts

    def blend(self, pred, orig):
        """返回 bbox 尺寸的合成图；失败返回 None（调用方回退硬贴）。"""
        global _WARNED
        try:
            if pred.shape != orig.shape:
                return None
            mask, pts = self._build_mask(pred)
            colored = _color_match(pred, orig, mask)
            if pts is not None and not self.light and not self.official:
                colored = _lip_match(colored, orig, pts)
                colored = _add_detail(colored, orig, pts)
            alpha = mask.astype(np.float32) / 255.0
            return cv2.blendLinear(colored, orig, alpha, 1.0 - alpha)
        except Exception as exc:  # noqa: BLE001
            if not _WARNED:
                _WARNED = True
                logger.warning("[face_mask] 掩码混合失败，回退整块贴回: %s", exc)
            return None
