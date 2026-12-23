# -*- coding: utf-8 -*-
"""源视频探测与归一化。

形象生成默认按 1080p / 25fps 归一化，避免 4K 源直接生成 4K 帧序列：
- 运行时按 25fps 播放形象帧，源视频帧率不一致会导致动作变快/变慢；
- full_imgs/face_imgs 会整体读入内存，分辨率越高越容易 OOM。

归一化只改视频轨分辨率/帧率/方向，不改变时长；音频原样转 AAC，供动作片段抽音频。
"""

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass

TARGET_FPS = 25
DEFAULT_MAX_LONG_SIDE = 1920
FACE_IMG_SIDE = 256


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    rotation: int = 0

    @property
    def display_width(self) -> int:
        return self.height if abs(self.rotation) % 180 == 90 else self.width

    @property
    def display_height(self) -> int:
        return self.width if abs(self.rotation) % 180 == 90 else self.height

    def to_dict(self) -> dict:
        data = asdict(self)
        data["display_width"] = self.display_width
        data["display_height"] = self.display_height
        return data


def ffmpeg_bin() -> str:
    """优先 FFMPEG_BIN，其次 zl-avatar-norm 别名，最后 PATH 里的 ffmpeg。"""
    configured = os.environ.get("FFMPEG_BIN", "").strip()
    if configured:
        return configured
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    alias = os.path.join(root, "runtime", "bin", "zl-avatar-norm")
    if os.path.isfile(alias):
        return alias
    return shutil.which("ffmpeg") or "ffmpeg"


def _rotation_from_metadata(metadata) -> int:
    for key in ("rotate", "ROTATE", "rotation"):
        value = (metadata or {}).get(key)
        if value is None:
            continue
        try:
            return int(float(str(value).strip()))
        except ValueError:
            continue
    return 0


def _rotation_from_ffmpeg(path: str) -> int:
    """PyAV 16 不直接暴露 Display Matrix，退回解析 ffmpeg -i 的 stderr。"""
    try:
        result = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-i", path],
            capture_output=True, text=True, timeout=30,
        )
    except Exception:
        return 0
    text = result.stderr or ""
    match = re.search(r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees", text)
    if not match:
        match = re.search(r"rotate\s*:\s*(-?\d+)", text)
    if not match:
        return 0
    try:
        return int(float(match.group(1)))
    except ValueError:
        return 0


def _fps_value(value) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: str) -> VideoInfo:
    """读取源视频元信息；优先 PyAV，失败时退回 OpenCV。"""
    try:
        import av

        with av.open(path) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is not None:
                width = int(stream.codec_context.width or 0)
                height = int(stream.codec_context.height or 0)
                if width > 0 and height > 0:
                    fps = _fps_value(stream.average_rate or stream.guessed_rate)
                    duration = 0.0
                    if stream.duration is not None and stream.time_base is not None:
                        duration = float(stream.duration * stream.time_base)
                    elif container.duration is not None:
                        duration = float(container.duration) / float(av.time_base)
                    rotation = _rotation_from_metadata(stream.metadata)
                    if rotation == 0:
                        rotation = _rotation_from_ffmpeg(path)
                    return VideoInfo(width, height, fps, max(duration, 0.0), rotation)
    except Exception:
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(path)
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = _fps_value(cap.get(cv2.CAP_PROP_FPS))
            frames = _fps_value(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if width > 0 and height > 0:
            duration = frames / fps if fps > 0 else 0.0
            return VideoInfo(width, height, fps, duration, _rotation_from_ffmpeg(path))
    except Exception:
        pass

    raise RuntimeError(f"无法读取视频信息: {path}")


def estimate_base_memory(frames: int, width: int, height: int, face_side: int = FACE_IMG_SIDE) -> int:
    """估算 load_avatar 常驻内存：按需解码缓存 + face_imgs + 运行队列余量。

    全帧序列不再常驻，只保留 ZL_AVATAR_FRAME_BUFFER 帧（默认 40）。
    """
    if frames <= 0 or width <= 0 or height <= 0:
        return 0
    try:
        buffer_frames = min(frames, int(os.environ.get("ZL_AVATAR_FRAME_BUFFER", "40")))
    except (TypeError, ValueError):
        buffer_frames = min(frames, 40)
    full_bytes = buffer_frames * width * height * 3
    face_side = int(face_side or FACE_IMG_SIDE)
    face_bytes = frames * face_side * face_side * 3
    return int((full_bytes + face_bytes) * 1.2 + 512 * 1024 * 1024)


def _can_skip_normalize(info: VideoInfo, max_long_side: int, keep_original: bool) -> bool:
    if info.rotation % 360 != 0:
        return False
    if abs(info.fps - TARGET_FPS) > 0.01:
        return False
    if keep_original:
        return True
    return max(info.width, info.height) <= max_long_side


def normalize_video(src: str, dst: str, max_long_side: int = DEFAULT_MAX_LONG_SIDE,
                    keep_original: bool = False, start: float = None,
                    duration: float = None) -> str:
    """把源视频归一化为 25fps、长边不超过 max_long_side 的 mp4。

    - 源已经是 25fps 且分辨率不超限时直接返回 src，避免无谓重编码；
    - start/duration 只处理指定片段（讲解片段建基座时避免转码整段 4K 长视频）。
    """
    info = probe_video(src)
    if start is None and duration is None and _can_skip_normalize(info, max_long_side, keep_original):
        return src

    out_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(out_dir, exist_ok=True)
    filters = []
    need_scale = (
        not keep_original
        and max_long_side > 0
        and max(info.display_width, info.display_height) > max_long_side
    )
    if need_scale:
        filters.append(
            "scale=w='min(%d,iw)':h='min(%d,ih)':"
            "force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
            % (max_long_side, max_long_side)
        )
    filters.append("fps=%d" % TARGET_FPS)
    # libx264 + yuv420p 要求偶数尺寸；保留原分辨率时源也可能出现奇数
    filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(max(0.0, float(start)))]
    cmd += ["-i", src]
    if duration is not None:
        cmd += ["-t", str(max(0.1, float(duration)))]
    cmd += [
        "-map", "0:v:0", "-map", "0:a?",
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-preset", "medium", "-crf", "14",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        dst,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
    except FileNotFoundError:
        raise RuntimeError("未检测到 ffmpeg，无法归一化源视频（请检查 runtime/bin 是否在 PATH）") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("源视频归一化超时（6 小时）") from None

    if result.returncode != 0:
        raise RuntimeError(f"源视频归一化失败: {(result.stderr or '').strip()[:500]}")
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        raise RuntimeError("源视频归一化失败，输出文件为空")
    return dst
