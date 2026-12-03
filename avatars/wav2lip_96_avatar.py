# -*- coding: utf-8 -*-
"""Wav2Lip 96（标准 GAN，720p/远景）独立推理。

与 256/384 完全隔离：
- 权重：models/wav2lip/wav2lip96.pth（官方 352-key 架构，GAN）
- 人脸裁剪：96x96，适合 720p/远景（源人脸只有一两百像素时不需要放大到 256）
- 运行时：本模块注册为 avatar/wav2lip_96；优先 ONNX + MACA/MRT，失败回退 PyTorch。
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
from avatars.wav2lip.models.wav2lip_std import Wav2Lip as _Wav2Lip96


def load_model(path):
    """加载标准 96 Wav2Lip 权重（去掉 optimizer / module. 前缀，严格校验）。"""
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model = _Wav2Lip96()
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    logger.info("[wav2lip_96] loaded %s (%d keys)", path, len(state_dict))
    return model


@register("avatar", "wav2lip_96")
class LipReal96(_LipReal):
    """复用现有 Wav2Lip 的 Mel 特征、paste-back 和讲解片段逻辑，只换 96 模型。"""

    pass
