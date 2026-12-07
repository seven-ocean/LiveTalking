# -*- coding: utf-8 -*-
"""Wav2Lip 384（实验）独立推理。

与现有 256 自定义 Wav2Lip 完全隔离：
- 权重：models/wav2lip/wav2lip384.pth（qiaoan/Wav2Lip384，SAM + conv_384 架构，507 key）
- 人脸裁剪：384x384
- 运行时：本模块注册为 avatar/wav2lip_384，不影响 avatar/wav2lip

当前走 PyTorch/MACA 推理；需要 ONNX 时再单独导出 wav2lip384.onnx。
"""

import os
import json

import torch

from registry import register
from utils.logger import logger
from avatars.wav2lip_avatar import (
    LipReal as _LipReal,
    device,
    load_avatar,
    load_onnx_model,
    warm_up,
)
from avatars.wav2lip.models.wav2lip import Wav2Lip as _Wav2Lip384


def load_model(path):
    """加载 384 模型（去掉 optimizer / module. 前缀，严格校验 key/shape）。"""
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model = _Wav2Lip384()
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    logger.info("[wav2lip_384] loaded %s (%d keys)", path, len(state_dict))
    return model


@register("avatar", "wav2lip_384")
class LipReal384(_LipReal):
    """复用现有 Wav2Lip 的 Mel 特征、paste-back 和讲解片段逻辑，只换 384 模型。

    PyTorch/MACA 和静态 batch ONNX 都支持 batch>1：
    - PyTorch bs4 约 7.7ms/帧、bs1 约 13.6ms/帧；
    - ONNX 用 scripts/export_wav2lip384_onnx.py 导出的 wav2lip384_bsN.onnx
      （SAM reduce 按样本拆，绕开 MACA ReduceMax batch>1 的 xnack/ATU fault），
      bs4 实测约 7.0ms/帧。
    默认 ZL_WAV2LIP384_BATCH=4；ONNX 静态模型的 batch 以模型输入为准。
    """

    def __init__(self, opt, model, avatar):
        super().__init__(opt, model, avatar)
        # 能力中心 wav2lip384_batch 由 app._load_model_weights 挂到 model 上；env 兜底
        try:
            want = int(getattr(model, "_wav2lip384_batch", 0) or 0)
        except (TypeError, ValueError):
            want = 0
        if not want:
            try:
                want = int(os.environ.get("ZL_WAV2LIP384_BATCH", "4") or 4)
            except (TypeError, ValueError):
                want = 4
        want = max(1, min(16, want))
        # 静态 batch ONNX 模型：必须用模型自己的 batch（wav2lip384_bsN.onnx）
        _model_batch = getattr(model, "model_batch", None)
        if callable(_model_batch):
            try:
                _mb = _model_batch()
            except Exception:
                _mb = None
            if _mb:
                want = int(_mb)
        if want > 1 and not self._batch_selftest(want):
            want = 1
        self.batch_size = want
        # 384 必须用官方 inference.py 的 mel 预处理（1.25 缩放 + 居中 T=5），
        # 256 的 MelASR 会让 384 口型慢约 2 帧、张口幅度偏小，看起来“不像本人”。
        from avatars.audio_features.mel import MelASR384

        self.asr = MelASR384(opt, self)
        self.asr.batch_size = want
        self.asr.warm_up()
        logger.info("[wav2lip_384] batch_size=%d", want)
        # 提前加载 dlib/混合器，避免第一句话第一帧 500~700ms 的模型加载尖峰。
        # 形象级 mask 模式：avatar.json effective_params.wav2lip_mask
        #   official（脸轮廓，不加脖子/眼鼻/底边窗口）在 4K 会面部变形，已弃用；
        #   1080p 与 4K 当前都用 fast（带脖子/眼鼻/底角窗口）。
        try:
            from avatars.face_mask import MaskBlender, enabled_for

            _mask_mode = None
            try:
                with open(os.path.join('data', 'avatars', opt.avatar_id, 'avatar.json'),
                          encoding='utf-8') as f:
                    _meta = json.load(f)
                _mask_mode = (_meta.get('effective_params') or {}).get('wav2lip_mask')
            except Exception:
                _mask_mode = None
            if enabled_for(384):
                self._mask_blender = MaskBlender(mode=_mask_mode)
                logger.info("[wav2lip_384] face mask blender 预热完成 mode=%s",
                            _mask_mode or "auto")
        except Exception as exc:  # noqa: BLE001
            logger.warning("[wav2lip_384] face mask 预热失败: %s", exc)

    def _batch_selftest(self, bs):
        """启动时验证目标 batch 是否能跑；失败回退 1，避免 render 线程反复崩。"""
        try:
            with torch.no_grad():
                mel = torch.zeros(bs, 1, 80, 16, device=device)
                img = torch.zeros(bs, 6, 384, 384, device=device)
                self.model(mel, img)
            logger.info("[wav2lip_384] batch=%d 自检通过", bs)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("[wav2lip_384] batch=%d 自检失败，回退 batch=1: %s", bs, exc)
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return False

    def inference_batch(self, index, audiofeat_batch):
        pred = super().inference_batch(index, audiofeat_batch)
        # 临时诊断：确认 384 会话里模型确实在改嘴，而不是一直输出静态帧
        try:
            import numpy as np

            self._dbg384 = getattr(self, "_dbg384", 0) + 1
            if self._dbg384 <= 3 or self._dbg384 % 100 == 0:
                face = np.asarray(
                    self.face_list_cycle[index % len(self.face_list_cycle)],
                    dtype=np.float32,
                )
                arr = np.asarray(pred, dtype=np.float32)
                delta = float(np.abs(arr[0] - face).mean()) if arr.ndim == 4 else float(np.abs(arr - face).mean())
                feat = np.asarray(audiofeat_batch)
                logger.info(
                    "[wav2lip_384] frame=%d feat_std=%.4f pred_delta=%.2f",
                    self._dbg384,
                    float(feat.std()),
                    delta,
                )
        except Exception:
            pass
        return pred

