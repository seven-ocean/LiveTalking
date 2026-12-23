# -*- coding: utf-8 -*-
"""avatar 创建接口的参数解析/自动参数集成测试（不加载模型）。

Run from the zl-talking repo root:

    FFMPEG_BIN=/path/to/ffmpeg python3 tests/test_avatar_routes_params.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from aiohttp import FormData, web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from server import avatar_routes  # noqa: E402
from server.task_manager import task_manager  # noqa: E402


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "").strip() or shutil.which("ffmpeg") or ""


def _ffmpeg_available(path: str) -> bool:
    if not path:
        return False
    try:
        return subprocess.run(
            [path, "-hide_banner", "-version"],
            capture_output=True, timeout=20,
        ).returncode == 0
    except Exception:
        return False


@unittest.skipUnless(_ffmpeg_available(_ffmpeg()), "没有可用的 ffmpeg（可用 FFMPEG_BIN 指定静态版）")
class AvatarRouteParamsTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["FFMPEG_BIN"] = _ffmpeg()
        cls.tmp = tempfile.TemporaryDirectory(prefix="zl-avatar-route-")
        cls.video = os.path.join(cls.tmp.name, "src_720p_30fps.mp4")
        subprocess.run(
            [
                os.environ["FFMPEG_BIN"], "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=1",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                cls.video,
            ],
            check=True, timeout=120,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    async def asyncSetUp(self):
        self.app = web.Application(client_max_size=16 * 1024 ** 3)
        avatar_routes.setup_avatar_routes(self.app)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.captured = {}
        self._orig_add = task_manager.add_task

        def fake_add(model_type, avatar_id, params, task_id=None, notify_url=None):
            self.captured = {
                "model_type": model_type,
                "avatar_id": avatar_id,
                "params": params,
            }
            return "fake-task-id"

        task_manager.add_task = fake_add

    async def asyncTearDown(self):
        task_manager.add_task = self._orig_add
        await self.client.close()
        video_path = (self.captured.get("params") or {}).get("video_path")
        avatar_routes._cleanup_temp_video(video_path)

    async def _post(self, fields):
        with open(self.video, "rb") as f:
            data = FormData()
            data.add_field("model", fields.pop("model", "wav2lip"))
            data.add_field("avatar_id", fields.pop("avatar_id", "route_test"))
            data.add_field(
                "video_file", f, filename="src.mp4", content_type="video/mp4"
            )
            for key, value in fields.items():
                data.add_field(key, str(value))
            resp = await self.client.post("/api/avatar/task", data=data)
            return resp.status, await resp.json()

    async def test_auto_params_from_multipart(self):
        status, result = await self._post({"name": "route test", "auto_params": "true"})
        self.assertEqual(status, 200)
        self.assertEqual(result["code"], 0, result)
        params = self.captured["params"]
        self.assertEqual(params["img_size"], 256)
        self.assertEqual(params["face_det_batch_size"], 8)  # 源 1280x720（默认 1080p 上限内不缩放）
        self.assertEqual(params["pads"], [0, 10, 0, 0])
        effective = params["effective_params"]
        self.assertEqual(effective["work_resolution"], "1080p")
        self.assertEqual((effective["work_width"], effective["work_height"]), (1280, 720))
        self.assertEqual(params["source_info"]["width"], 1280)

    async def test_custom_params_and_img_size_is_forced(self):
        status, result = await self._post({
            "auto_params": "false",
            "work_resolution": "720p",
            "img_size": "96",
            "pads": "0 20 0 0",
            "face_det_batch_size": "2",
        })
        self.assertEqual(status, 200)
        self.assertEqual(result["code"], 0, result)
        params = self.captured["params"]
        self.assertEqual(params["img_size"], 256)  # 模型固定
        self.assertEqual(params["pads"], [0, 20, 0, 0])
        self.assertEqual(params["face_det_batch_size"], 2)

    async def test_wav2lip_96_and_384_img_size_are_forced(self):
        for model, expected in (("wav2lip_96", 96), ("wav2lip_384", 384)):
            self.captured = {}
            status, result = await self._post({
                "model": model,
                "auto_params": "false",
                "work_resolution": "720p",
                "img_size": "256",
            })
            self.assertEqual(status, 200)
            self.assertEqual(result["code"], 0, result)
            self.assertEqual(self.captured["params"]["img_size"], expected)

    async def test_invalid_actions_rejected_and_temp_cleaned(self):
        status, result = await self._post({"actions": "{not-json"})
        self.assertEqual(status, 200)
        self.assertNotEqual(result["code"], 0)
        # _fail 已清理临时文件；_cleanup 再调用一次也应安全
        self.assertFalse(os.path.exists(
            (self.captured.get("params") or {}).get("video_path") or ""
        ))


if __name__ == "__main__":
    unittest.main(verbosity=2)
