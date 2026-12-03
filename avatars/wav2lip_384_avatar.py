# -*- coding: utf-8 -*-
"""Wav2Lip 384（实验）独立推理。

与现有 256 自定义 Wav2Lip 完全隔离：
- 权重：models/wav2lip/wav2lip384.pth（qiaoan/Wav2Lip384，SAM + conv_384 架构，507 key）
- 人脸裁剪：384x384
- 运行时：本模块注册为 avatar/wav2lip_384，不影响 avatar/wav2lip

当前走 PyTorch/MACA 推理；需要 ONNX 时再单独导出 wav2lip384.onnx。
"""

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

    MACAExecutionProvider 的 SAM ReduceMax 在 batch>=2 会触发 xnack/ATU fault；
    384 固定 batch_size=1（实测 384 ONNX/MRT 单帧约 0.01s），ASR 特征批次同步为 1。
    """

    def __init__(self, opt, model, avatar):
        super().__init__(opt, model, avatar)
        self.batch_size = 1
        if getattr(self, "asr", None) is not None:
            self.asr.batch_size = 1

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

