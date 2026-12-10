# -*- coding: utf-8 -*-
###############################################################################
#  动作片段处理核心（动作编排 · 形象创建操作台）
#  ---------------------------------------------------------------------------
#  职责：
#   - 从主视频按 [start, end] 时间戳用 ffmpeg 提取动作帧序列（%08d.png）
#   - 讲解/思考动作额外提取 16k mono wav 音频（与 base_asr 音频管线一致）
#   - 生成 per-avatar 动作配置 data/avatars/{avatar_id}/actions.json
#   - 生成形象元信息 data/avatars/{avatar_id}/avatar.json
###############################################################################

import json
import os
import shutil
import subprocess
import time

from utils.logger import logger

# 动作名 -> audiotype（与现状 data/custom_config.json 语义保持一致）
AUDIOTYPE_MAP = {"idle": 1, "reply": 2, "think": 3}
# 动作名 -> actions/ 下的子目录名
ACTION_DIRS = {"idle": "idle", "reply": "reply", "think": "think"}
FPS = 25  # 动作帧序列帧率

# 需要提取音频的动作（待机 idle 无音频，静默自动循环；讲解 reply 由 TTS 推理驱动，不抽固定音频）
AUDIO_ACTIONS = {"think"}


def _run_ffmpeg(cmd, purpose):
    """执行 ffmpeg/ffprobe 命令，失败抛出带 stderr 信息的异常。"""
    from server.video_preprocess import ffmpeg_bin

    if cmd and cmd[0] == "ffmpeg":
        cmd = [ffmpeg_bin()] + cmd[1:]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        raise RuntimeError(
            f"[action] {purpose} 失败: 未检测到 ffmpeg，请先安装 ffmpeg 并加入 PATH"
        ) from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"[action] {purpose} 超时（600s）") from None
    if result.returncode != 0:
        raise RuntimeError(f"[action] {purpose} 失败: {(result.stderr or '').strip()[-500:]}")
    return result


def get_video_duration(video_path):
    """用 ffprobe/PyAV 读取视频时长（秒）。都不可用时返回 None（跳过时长校验）。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception as e:
        logger.warning(f"[action] ffprobe 读取时长失败，尝试 PyAV: {e}")
    try:
        from server.video_preprocess import probe_video
        duration = probe_video(video_path).duration
        return duration if duration > 0 else None
    except Exception as e:
        logger.warning(f"[action] 读取视频时长失败，跳过时长校验: {e}")
        return None


def extract_frames(video_path, start, end, out_dir, target_width=0, target_height=0):
    """从视频 [start, end] 秒提取帧序列到 out_dir（%08d.png，25fps）。

    target_width/target_height 非 0 时按目标尺寸等比缩放，保证动作帧与基座同分辨率。
    """
    os.makedirs(out_dir, exist_ok=True)
    # 重新生成前清空旧帧，避免编辑场景残留
    for name in os.listdir(out_dir):
        if name.lower().endswith((".png", ".jpg", ".jpeg")):
            os.remove(os.path.join(out_dir, name))
    duration = max(end - start, 0.1)
    filters = [f"fps={FPS}"]
    if target_width and target_height:
        filters.append(
            f"scale={int(target_width)}:{int(target_height)}:"
            "force_original_aspect_ratio=decrease"
        )
        filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")
    cmd = ["ffmpeg", "-y",
           "-ss", str(start), "-i", video_path,
           "-t", str(duration),
           "-vf", ",".join(filters),
           os.path.join(out_dir, "%08d.png")]
    _run_ffmpeg(cmd, f"提取动作帧 [{start}s~{end}s]")
    frame_count = len([n for n in os.listdir(out_dir) if n.lower().endswith(".png")])
    if frame_count == 0:
        raise RuntimeError(f"[action] 提取动作帧失败: 片段 [{start}s~{end}s] 未提取到任何帧")
    return frame_count


def extract_audio(video_path, start, end, out_wav):
    """从视频 [start, end] 秒提取 16k mono wav（与 base_asr 音频管线一致）。"""
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    duration = max(end - start, 0.1)
    cmd = ["ffmpeg", "-y",
           "-ss", str(start), "-i", video_path,
           "-t", str(duration),
           "-ac", "1", "-ar", "16000",
           out_wav]
    _run_ffmpeg(cmd, f"提取动作音频 [{start}s~{end}s]")


def extract_segment_video(video_path, start, end, out_mp4):
    """从视频 [start, end] 秒截取片段 mp4（重编码，保证关键帧准确）。

    供「讲解独立形象」生成：讲解片段抽子视频 → generate_avatar → 独立形象。
    """
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    duration = max(end - start, 0.1)
    cmd = ["ffmpeg", "-y",
           "-ss", str(start), "-i", video_path,
           "-t", str(duration),
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac",
           out_mp4]
    _run_ffmpeg(cmd, f"截取讲解片段 [{start}s~{end}s]")
    if not os.path.exists(out_mp4) or os.path.getsize(out_mp4) == 0:
        raise RuntimeError(f"[action] 截取讲解片段失败: {out_mp4}")
    return out_mp4


def _validate_actions(actions, duration):
    """校验动作片段参数，返回 {name: (start, end)}；非法项抛异常。"""
    result = {}
    for name, seg in (actions or {}).items():
        if name not in AUDIOTYPE_MAP:
            raise ValueError(f"[action] 未知动作: {name}（仅支持 idle/reply/think）")
        try:
            start = float(seg["start"])
            end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"[action] 动作 {name} 缺少有效的 start/end") from None
        if start < 0:
            raise ValueError(f"[action] 动作 {name} 起点不能为负: {start}")
        if end <= start:
            raise ValueError(f"[action] 动作 {name} 终点必须大于起点: {start} ~ {end}")
        if duration is not None and end > duration:
            raise ValueError(f"[action] 动作 {name} 终点 {end}s 超出视频时长 {duration:.2f}s")
        result[name] = (start, end)
    return result


def build_avatar_actions(avatar_id, video_path, actions, save_path="./data/avatars",
                         progress_callback=None, target_width=0, target_height=0):
    """按标记片段生成形象动作，并写入 actions.json。

    Args:
        avatar_id: 形象 ID
        video_path: 主视频路径
        actions: {"idle": {"start": s, "end": e}, "reply": {...}, "think": {...}}（秒，可部分缺失）
        save_path: 形象根目录（默认 ./data/avatars）
        progress_callback: 可选，接收 0-100 整数
        target_width/target_height: 与基座一致的动作帧尺寸；0 表示沿用源视频尺寸
    """
    if not os.path.exists(video_path):
        raise ValueError(f"[action] 视频文件不存在: {video_path}")

    duration = get_video_duration(video_path)
    validated = _validate_actions(actions, duration)

    avatar_dir = os.path.join(save_path, avatar_id)
    actions_dir = os.path.join(avatar_dir, "actions")
    os.makedirs(actions_dir, exist_ok=True)

    items = []
    total = len(validated)
    for i, (name, (start, end)) in enumerate(validated.items()):
        sub_dir = os.path.join(actions_dir, ACTION_DIRS[name])
        # 统一正斜杠相对路径（跨平台：Windows/Linux 均可被 glob 识别，避免 Linux 部署动作跳过）
        rel_path = f"data/avatars/{avatar_id}/actions/{ACTION_DIRS[name]}"

        logger.info(f"[action] 生成动作 {name}(audiotype={AUDIOTYPE_MAP[name]}): [{start}s~{end}s]")
        extract_frames(video_path, start, end, sub_dir,
                       target_width=target_width, target_height=target_height)

        item = {"audiotype": AUDIOTYPE_MAP[name], "imgpath": rel_path}
        if name in AUDIO_ACTIONS:
            wav_name = f"{ACTION_DIRS[name]}.wav"
            wav_path = os.path.join(sub_dir, wav_name)
            extract_audio(video_path, start, end, wav_path)
            item["audiopath"] = f"{rel_path}/{wav_name}"  # 与 imgpath 一致，统一正斜杠
        items.append(item)

        if progress_callback:
            progress_callback(int(85 + (i + 1) / total * 15))  # 85 -> 100

    actions_file = os.path.join(avatar_dir, "actions.json")
    with open(actions_file, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=4)
    logger.info(f"[action] 已写入动作配置: {actions_file} ({len(items)} 项)")
    return items


def build_avatar_meta(avatar_id, name, model, actions, save_path="./data/avatars",
                      base_source='full', reply_seg=None, work_width=0, work_height=0,
                      source_info=None, effective_params=None):
    """写入形象元信息 data/avatars/{avatar_id}/avatar.json。

    Args:
        base_source: 基座推理源来源：'reply'=由讲解片段生成（单目录方案，不再生成 _reply 子形象）/
                     'full'=由整套视频生成。
        reply_seg: 讲解片段 {"start": s, "end": e}（有讲解时记录，供编辑模式判断基座是否需要重建）。
        work_width/work_height: 实际生成的动作帧/基座分辨率（动作编辑时保持一致）。
        source_info/effective_params: 源视频探测结果与实际生效参数（留档/前端展示）。
    """
    avatar_dir = os.path.join(save_path, avatar_id)
    os.makedirs(avatar_dir, exist_ok=True)
    meta_file = os.path.join(avatar_dir, "avatar.json")
    existing = {}
    if os.path.exists(meta_file):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                existing = json.load(f) or {}
        except Exception:
            existing = {}

    meta = {
        "avatar_id": avatar_id,
        "name": name or avatar_id,
        "model": model or "",
        "created_at": existing.get("created_at") or time.time(),
        "actions": actions or {},
        "base_source": base_source,
    }
    if reply_seg:
        meta["reply_seg"] = reply_seg
    if work_width and work_height:
        meta["work_width"] = int(work_width)
        meta["work_height"] = int(work_height)
        meta["work_fps"] = FPS
    if source_info:
        meta["source_info"] = source_info
        for key in ("width", "height", "fps", "duration", "rotation"):
            if key in source_info:
                meta[f"source_{key}"] = source_info[key]

    # effective_params 采用合并而不是整体替换：pads/mel/mask/webrtc_scale 等
    # 形象级现场调参值不能在编辑动作/重建时被新计算的自动参数吃掉。
    merged_ep = dict(existing.get("effective_params") or {})
    if "wav2lip384_mel_scale" in existing and "wav2lip384_mel_scale" not in merged_ep:
        merged_ep["wav2lip384_mel_scale"] = existing["wav2lip384_mel_scale"]
    if effective_params:
        merged_ep.update(effective_params)
    if merged_ep:
        meta["effective_params"] = merged_ep
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4)
    logger.info(f"[action] 已写入形象元信息: {meta_file}")
    return meta
