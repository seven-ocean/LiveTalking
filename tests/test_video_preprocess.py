# -*- coding: utf-8 -*-
"""源视频探测/归一化与自动参数测试。

Run from the zl-talking repo root:

    FFMPEG_BIN=/path/to/static/ffmpeg python3 tests/test_video_preprocess.py

没有可用 ffmpeg 时整组测试 skip。
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from server.avatar_params import resolve_avatar_params  # noqa: E402
from server.video_preprocess import (  # noqa: E402
    VideoInfo,
    estimate_base_memory,
    normalize_video,
    probe_video,
)


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "").strip() or shutil.which("ffmpeg") or ""


FFMPEG = _ffmpeg()


def _ffmpeg_available() -> bool:
    if not FFMPEG:
        return False
    try:
        result = subprocess.run(
            [FFMPEG, "-hide_banner", "-version"],
            capture_output=True, text=True, timeout=20,
        )
        return result.returncode == 0
    except Exception:
        return False


@unittest.skipUnless(_ffmpeg_available(), "没有可用的 ffmpeg（可用 FFMPEG_BIN 指定静态版）")
class VideoPreprocessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["FFMPEG_BIN"] = FFMPEG
        cls.tmp = tempfile.TemporaryDirectory(prefix="zl-avatar-test-")
        cls.src4k = os.path.join(cls.tmp.name, "src_4k_30fps.mp4")
        cmd = [
            FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            cls.src4k,
        ]
        subprocess.run(cmd, check=True, timeout=180)
        cls.norm1080 = os.path.join(cls.tmp.name, "norm_1080p.mp4")
        normalize_video(cls.src4k, cls.norm1080, max_long_side=1920)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probe_4k(self):
        info = probe_video(self.src4k)
        self.assertEqual((info.width, info.height), (3840, 2160))
        self.assertAlmostEqual(info.fps, 30.0, delta=0.5)
        self.assertGreater(info.duration, 1.0)

    def test_normalize_to_1080p_25fps(self):
        dst = os.path.join(self.tmp.name, "norm_check.mp4")
        out = normalize_video(self.src4k, dst, max_long_side=1920)
        self.assertEqual(out, dst)
        info = probe_video(out)
        self.assertEqual((info.width, info.height), (1920, 1080))
        self.assertAlmostEqual(info.fps, 25.0, delta=0.5)

    def test_skip_already_normalized(self):
        out = normalize_video(self.norm1080, os.path.join(self.tmp.name, "unused.mp4"), max_long_side=1920)
        self.assertEqual(out, self.norm1080)

    def test_extract_action_frames_scaled(self):
        from server.action_builder import extract_frames

        out_dir = os.path.join(self.tmp.name, "action_idle")
        count = extract_frames(
            self.norm1080, 0.0, 1.0, out_dir,
            target_width=640, target_height=360,
        )
        self.assertGreater(count, 15)
        first = sorted(os.listdir(out_dir))[0]
        image = cv2.imread(os.path.join(out_dir, first))
        self.assertIsNotNone(image)
        self.assertEqual(image.shape[:2], (360, 640))

    def test_auto_params(self):
        info = probe_video(self.src4k)
        params = resolve_avatar_params("wav2lip", info, {}, auto_params=True)
        self.assertEqual(params["work_resolution"], "1080p")
        self.assertEqual((params["work_width"], params["work_height"]), (1920, 1080))
        self.assertEqual(params["img_size"], 256)
        self.assertEqual(params["face_det_batch_size"], 4)
        self.assertEqual(params["pads"], [0, 10, 0, 0])

        keep = resolve_avatar_params(
            "musetalk", info, {"work_resolution": "source"}, auto_params=True
        )
        self.assertTrue(keep["keep_original"])
        self.assertEqual((keep["work_width"], keep["work_height"]), (3840, 2160))
        self.assertEqual(keep["face_det_batch_size"], 1)
        self.assertGreaterEqual(keep["pads"][1], 10)

        # 竖屏 1080p：默认 1080p + 短边 pads=10（对齐官方 [0,10,0,0]）
        vertical = VideoInfo(1080, 1920, 25.0, 10.0)
        vparams = resolve_avatar_params("wav2lip", vertical, {}, auto_params=True)
        self.assertEqual(vparams["work_resolution"], "1080p")
        self.assertEqual((vparams["work_width"], vparams["work_height"]), (1080, 1920))
        self.assertEqual(vparams["pads"], [0, 10, 0, 0])

        # 竖屏 4K source：短边 2160 → pads=20
        vertical4k = VideoInfo(2160, 3840, 25.0, 10.0)
        v4k = resolve_avatar_params(
            "wav2lip", vertical4k, {"work_resolution": "source"}, auto_params=True
        )
        self.assertEqual(v4k["pads"], [0, 20, 0, 0])

        self.assertGreater(estimate_base_memory(250, 1920, 1080), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
