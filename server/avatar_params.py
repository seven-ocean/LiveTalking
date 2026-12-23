# -*- coding: utf-8 -*-
"""形象创建参数：按模型约束和源视频实际参数生成有效参数。"""

import os

from server.video_preprocess import (
    DEFAULT_MAX_LONG_SIDE,
    FACE_IMG_SIDE,
    TARGET_FPS,
    VideoInfo,
)

RESOLUTION_PRESETS = {
    "720p": 1280,
    "1080p": 1920,
    "source": 0,
}


def _to_int(value, default):
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _to_float(value, default):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _is_auto(value) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in ("", "auto", "none", "default")


def resolve_work_resolution(value):
    """返回 (名称, 长边上限, 是否保留原分辨率)。默认 1080p。"""
    key = str(value or "1080p").strip().lower()
    if key in ("source", "original", "4k", "keep", "keep_original"):
        return "source", 0, True
    if key in ("720p", "720"):
        return "720p", RESOLUTION_PRESETS["720p"], False
    if key in ("1080p", "1080"):
        return "1080p", RESOLUTION_PRESETS["1080p"], False
    return "1080p", RESOLUTION_PRESETS["1080p"], False


def _target_size(info: VideoInfo, max_long_side: int, keep_original: bool):
    width, height = info.display_width, info.display_height
    if keep_original or max_long_side <= 0 or max(width, height) <= max_long_side:
        return max(2, width // 2 * 2), max(2, height // 2 * 2)
    scale = max_long_side / float(max(width, height))
    return max(2, int(round(width * scale)) // 2 * 2), max(2, int(round(height * scale)) // 2 * 2)


def _auto_face_det_batch_size(height: int) -> int:
    if height <= 720:
        return 8
    if height <= 1080:
        return 4
    if height <= 1440:
        return 2
    return 1


def _auto_pads(width: int, height: int):
    # 按短边计算：1080p 约 10px，4K 约 20px；只扩下边，保持原有 [上, 下, 左, 右] 语义
    short = min(int(width or 0), int(height or 0)) or int(height or 0) or int(width or 0)
    return [0, max(10, int(round(short / 108.0))), 0, 0]


def _auto_extra_margin(height: int) -> int:
    return max(10, int(round(height / 108.0)))


def _parse_pads(value, default):
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return [int(v) for v in value]
    try:
        parts = [int(x) for x in str(value).replace(",", " ").split()]
        if len(parts) == 4:
            return parts
    except (TypeError, ValueError):
        pass
    return list(default)


def _form_provided(form, key) -> bool:
    """请求里是否显式给了该字段（空串/None 视为没给）。"""
    if key not in form:
        return False
    value = form.get(key)
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def _existing_effective(existing) -> dict:
    if not isinstance(existing, dict):
        return {}
    ep = existing.get("effective_params")
    return ep if isinstance(ep, dict) else {}


def _existing_tuned(existing_ep: dict) -> set:
    tuned = existing_ep.get("tuned")
    if isinstance(tuned, (list, tuple, set)):
        return {str(k) for k in tuned}
    return set()


def resolve_avatar_params(model: str, info: VideoInfo, form, auto_params=True, existing=None):
    """计算实际用于生成的形象参数。

    form 为请求里的原始字段（multipart 字符串或 JSON 值）。auto_params=True 时
    自动字段优先用自动值；但形象级 ``effective_params.tuned`` 标记过的键
    （pads/extra_margin/wav2lip384_mel_scale）会保留现场调好的值，除非本次请求显式覆盖。
    img_size 无论何时都按模型固定值纠正。
    """
    name, max_long_side, keep_original = resolve_work_resolution(
        form.get("work_resolution") or form.get("resolution")
    )
    work_width, work_height = _target_size(info, max_long_side, keep_original)

    default_pads = _auto_pads(work_width, work_height)
    default_margin = _auto_extra_margin(work_height)
    default_batch = _auto_face_det_batch_size(work_height)

    existing_ep = _existing_effective(existing)
    tuned = _existing_tuned(existing_ep)

    if "pads" in tuned:
        pads = _parse_pads(
            form.get("pads") if _form_provided(form, "pads") else existing_ep.get("pads"),
            default_pads,
        )
    elif auto_params:
        pads = default_pads
    else:
        pads = _parse_pads(
            form.get("pads") if _form_provided(form, "pads") else existing_ep.get("pads"),
            default_pads,
        )

    if "extra_margin" in tuned:
        extra_margin = _to_int(
            form.get("extra_margin") if _form_provided(form, "extra_margin")
            else existing_ep.get("extra_margin"),
            default_margin,
        )
    elif auto_params:
        extra_margin = default_margin
    else:
        extra_margin = _to_int(
            form.get("extra_margin") if _form_provided(form, "extra_margin")
            else existing_ep.get("extra_margin"),
            default_margin,
        )

    if auto_params and "face_det_batch_size" not in tuned:
        face_det_batch_size = default_batch
    else:
        face_det_batch_size = _to_int(
            form.get("face_det_batch_size") if _form_provided(form, "face_det_batch_size")
            else existing_ep.get("face_det_batch_size"),
            default_batch,
        )

    if auto_params and "bbox_shift" not in tuned:
        bbox_shift = 0
    else:
        bbox_shift = _to_int(
            form.get("bbox_shift") if _form_provided(form, "bbox_shift")
            else existing_ep.get("bbox_shift"),
            0,
        )

    mel_scale = None
    if _form_provided(form, "wav2lip384_mel_scale"):
        mel_scale = _to_float(form.get("wav2lip384_mel_scale"), None)
    elif existing_ep.get("wav2lip384_mel_scale") is not None:
        mel_scale = _to_float(existing_ep.get("wav2lip384_mel_scale"), None)

    # Wav2Lip 标准模型输入固定 256；wav2lip_96 用 96 标准 GAN（720p/远景），
    # wav2lip_384 为独立的 384 实验模型；MuseTalk 内部固定 resize 256。
    if model == "wav2lip_384":
        img_size = 384
    elif model == "wav2lip_96":
        img_size = 96
    else:
        img_size = FACE_IMG_SIDE

    nosmooth = form.get("nosmooth", False)
    if isinstance(nosmooth, str):
        nosmooth = nosmooth.strip().lower() in ("1", "true", "yes", "on")

    tuned_out = set(tuned)
    for key in ("pads", "extra_margin", "face_det_batch_size", "bbox_shift"):
        if _form_provided(form, key) and (not auto_params or key in tuned):
            tuned_out.add(key)
    if mel_scale is not None:
        tuned_out.add("wav2lip384_mel_scale")

    result = {
        "model": model,
        "auto_params": bool(auto_params),
        "work_resolution": name,
        "keep_original": bool(keep_original),
        "max_long_side": max_long_side,
        "work_width": work_width,
        "work_height": work_height,
        "work_fps": TARGET_FPS,
        "img_size": img_size,
        "face_det_batch_size": max(1, min(64, face_det_batch_size)),
        "pads": pads,
        "extra_margin": max(0, extra_margin),
        "bbox_shift": bbox_shift,
        "parsing_mode": str(form.get("parsing_mode") or "jaw"),
        "version": str(form.get("version") or "v15"),
        "nosmooth": bool(nosmooth),
        "source": info.to_dict(),
    }
    if mel_scale is not None and mel_scale > 0:
        result["wav2lip384_mel_scale"] = mel_scale
    if tuned_out:
        result["tuned"] = sorted(tuned_out)
    # 形象级附加字段由 avatar.json 维护，编辑/重建时原样带回，避免被整体替换丢掉。
    for key in ("coords_pad", "wav2lip_mask", "webrtc_scale"):
        if key in existing_ep:
            result[key] = existing_ep[key]
    return result


def base_frames_from_actions(info: VideoInfo, actions, fps: int = TARGET_FPS) -> int:
    """估算需要常驻内存的基座/动作帧数。

    有讲解片段时基座只取讲解片段（单目录方案），否则基座取整段视频；
    动作片段（idle/reply/think）另外各自读入内存，这里一并计入。
    """
    def _sec(seg):
        try:
            return max(0.0, float(seg["end"]) - float(seg["start"]))
        except (KeyError, TypeError, ValueError):
            return 0.0

    actions = actions or {}
    reply = actions.get("reply")
    base_seconds = _sec(reply) if reply else max(0.0, info.duration)
    action_seconds = sum(_sec(seg) for seg in actions.values())
    return int(round((base_seconds + action_seconds) * fps))
