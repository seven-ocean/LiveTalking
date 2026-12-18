# -*- coding: utf-8 -*-
"""预览/发布页会话释放测试。

Run from the zl-talking repo root:

    python3 tests/test_preview_release.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from avatars.base_avatar import BaseAvatar  # noqa: E402
from server.session_manager import SessionManager  # noqa: E402


class _FakeFrameStore:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class _FakePlayer:
    def __init__(self):
        self.force_stopped = 0

    def force_stop(self):
        self.force_stopped += 1


class _FakeOutput:
    def __init__(self, player):
        self._player = player


class _FakeOption:
    def __init__(self, avatar_id, preview):
        self.avatar_id = avatar_id
        self.preview = preview


class _FakeAvatar:
    def __init__(self, avatar_id, preview):
        self.opt = _FakeOption(avatar_id, preview)
        self.player = _FakePlayer()
        self.output = _FakeOutput(self.player)
        self.stopped = 0
        self.closed = 0

    def request_stop(self):
        self.stopped += 1

    def close(self):
        self.closed += 1


class PreviewReleaseTest(unittest.TestCase):
    def setUp(self):
        self.manager = SessionManager()
        self.manager.sessions.clear()
        self.manager.last_active.clear()
        self.manager.created_at.clear()
        self.manager.leases.clear()
        self.manager.lease_at.clear()
        self.manager.pending_destroy.clear()
        self.calls = []
        self.manager.set_release_resources_hook(
            lambda avatar_id: self.calls.append(avatar_id)
        )

    def tearDown(self):
        self.manager.sessions.clear()
        self.manager.set_release_resources_hook(None)

    def test_preview_session_releases_immediately(self):
        sess = _FakeAvatar("avatar_a", True)
        self.manager.sessions["sid1"] = sess
        self.manager.remove_session("sid1")
        self.assertEqual(sess.stopped, 1)
        self.assertEqual(sess.player.force_stopped, 1)
        self.assertEqual(sess.closed, 1)
        self.assertEqual(self.calls, ["avatar_a"])
        self.assertNotIn("sid1", self.manager.sessions)

    def test_normal_session_does_not_trigger_preview_release(self):
        sess = _FakeAvatar("avatar_b", False)
        self.manager.sessions["sid2"] = sess
        self.manager.remove_session("sid2")
        self.assertEqual(sess.closed, 1)
        self.assertEqual(self.calls, [])

    def test_base_avatar_close_closes_custom_frame_stores(self):
        avatar = BaseAvatar.__new__(BaseAvatar)
        store1 = _FakeFrameStore()
        store2 = _FakeFrameStore()
        avatar.custom_img_cycle = {"wake": store1, "stop": store2}
        avatar.custom_audio_cycle = {}
        avatar.output = _FakeOutput(_FakePlayer())
        avatar.close()
        self.assertEqual(store1.closed, 1)
        self.assertEqual(store2.closed, 1)
        self.assertEqual(avatar.custom_img_cycle, {})
        self.assertIsNone(avatar.output._player)


if __name__ == "__main__":
    unittest.main()
