# -*- coding: utf-8 -*-
"""Unit tests for the MetaX H.264 access-unit assembly.

Run from the zl-talking repo root (needs the talking venv, which has aiortc/PyAV):

    runtime/venv/talking/bin/python tests/test_mxenc_au.py
"""

import os
import queue
import subprocess
import sys
import threading
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.rtc_mxenc import (  # noqa: E402
    ZLMXEncH264Encoder,
    close_encoders_for_player,
)


def _sps():
    return bytes([0x67, 0x64, 0x00, 0x33])


def _pps():
    return bytes([0x68, 0xEE])


def _vcl(nal_type: int):
    # first_mb_in_slice: 首 bit 为 1 表示 ue(v)=0
    header = {1: 0x41, 5: 0x65}[nal_type]
    return bytes([header, 0x80])


class MXEncAuAssemblyTest(unittest.TestCase):
    def setUp(self):
        self.enc = ZLMXEncH264Encoder()
        self.enc._mx_state = {"buf": b"", "nals": [], "has_vcl": False, "key": False}
        self.enc._mx_queue = queue.Queue()

    def _drain(self):
        out = []
        while not self.enc._mx_queue.empty():
            out.append(self.enc._mx_queue.get_nowait())
        return out

    @staticmethod
    def _types(au):
        return [nal[0] & 0x1F for nal in au[0]]

    def test_sps_pps_stay_with_following_idr(self):
        for nal in (
            _sps(), _pps(), _vcl(5),
            _vcl(1), _vcl(1),
            _sps(), _pps(), _vcl(5),
            _vcl(1),
        ):
            self.enc._on_nal(nal)
        self.enc._flush_au()

        aus = self._drain()
        self.assertEqual(self._types(aus[0]), [7, 8, 5])
        self.assertTrue(aus[0][1])
        self.assertEqual(self._types(aus[3]), [7, 8, 5])
        self.assertTrue(aus[3][1])

    def test_idr_without_preceding_config_is_not_dropped(self):
        self.enc._mx_state["has_vcl"] = True
        self.enc._mx_state["nals"] = [_vcl(1)]
        self.enc._on_nal(_vcl(5))
        self.enc._flush_au()

        aus = self._drain()
        self.assertEqual(self._types(aus[0]), [1])
        self.assertFalse(aus[0][1])
        self.assertEqual(self._types(aus[1]), [5])
        self.assertTrue(aus[1][1])


class MXEncRegistryTest(unittest.TestCase):
    def test_close_encoders_for_player(self):
        enc = ZLMXEncH264Encoder()
        player = object()
        enc._zl_player = player
        proc = subprocess.Popen(
            ["sleep", "30"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
        enc._mx_proc = proc
        enc._mx_stop = threading.Event()
        enc._mx_reader = None

        close_encoders_for_player(player)

        self.assertTrue(enc._mx_closed)
        self.assertIsNotNone(proc.poll(), "encoder subprocess should be terminated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
