# -*- coding: utf-8 -*-
"""WebRTC H.264 的 MetaX VPU 硬件编码（aiortc 1.14.0）。

aiortc 进程内用的是 PyAV/FFmpeg 6，没有 `h264_mxenc`（厂商 ffmpeg 是 FFmpeg 4.x），
所以这里用独立 ffmpeg 子进程编码，再把 Annex-B NAL 交给 aiortc 的 RTP 打包逻辑。

- 全分辨率（720p/1080p/4K）走 VPU；厂商 ffmpeg 不可用时回退 libx264；
- 目标码率变化 >10% 或强制关键帧时重启编码器（VPU 无运行时改码率接口）；
- 编码器有约 2 帧硬件延迟：前几帧返回空包，时间戳按输入 FIFO 对齐。

`ZL_WEBRTC_ENCODER=libx264|auto|h264_mxenc` 控制；默认 auto。
"""

from __future__ import annotations

import collections
import os
import queue
import subprocess
import threading
import time
import weakref

import av
import cv2
from aiortc.codecs import h264 as _h264
from aiortc.mediastreams import VIDEO_TIME_BASE

from server.ws_h264 import _first_mb_in_slice, _mxenc_bin, _mxenc_env, h264_level
from utils.logger import logger

_MX_THRESHOLD_PIXELS = 5_000_000

_installed = False
# aiortc 的 RTCRtpSender 在 RTP 任务结束时把 __encoder 置空但不调用 close()，
# 之后 _close_pc_encoders 就找不到它了（reader 线程还持有 self，__del__ 也不会跑）。
# 用弱引用登记所有活动编码器，按 player 关闭，避免 zl-rtc-mxenc 残留。
_LIVE_ENCODERS = weakref.WeakSet()


def close_encoders_for_player(player) -> None:
    """关闭属于该 HumanPlayer 的全部 VPU 编码子进程（幂等）。"""
    if player is None:
        return
    for enc in list(_LIVE_ENCODERS):
        if getattr(enc, "_zl_player", None) is not player:
            continue
        try:
            enc.close()
        except Exception:
            logger.debug("[webrtc] close player encoder failed", exc_info=True)


def _rtc_mxenc_bin() -> str:
    """WebRTC 4K 的 VPU 编码进程名：zl-rtc-mxenc（便于现场一眼识别）。"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    alias = os.path.join(root, "runtime", "bin", "zl-rtc-mxenc")
    if os.path.isfile(alias):
        return alias
    return _mxenc_bin()


class ZLMXEncH264Encoder(_h264.H264Encoder):
    """所有分辨率走 VPU；厂商 ffmpeg 不可用时委托原 libx264。"""

    def __init__(self) -> None:
        super().__init__()
        _LIVE_ENCODERS.add(self)
        self.__target_bitrate = int(_h264.DEFAULT_BITRATE)
        self._mx_lock = threading.RLock()
        self._mx_proc = None
        self._mx_width = 0
        self._mx_height = 0
        self._mx_bps = 0
        self._mx_queue = None
        self._mx_pts = collections.deque()
        self._mx_stop = None
        self._mx_reader = None
        self._mx_last_restart = 0.0
        self._mx_closed = False

    @property
    def target_bitrate(self) -> int:
        return self.__target_bitrate

    @target_bitrate.setter
    def target_bitrate(self, bitrate: int) -> None:
        try:
            value = int(bitrate)
        except (TypeError, ValueError):
            value = int(_h264.DEFAULT_BITRATE)
        floor = int(getattr(self, "_zl_min_bps", 0) or _h264.MIN_BITRATE)
        ceiling = int(getattr(self, "_zl_cap_bps", 0) or _h264.MAX_BITRATE)
        floor = max(1, floor)
        ceiling = max(floor, ceiling)
        self.__target_bitrate = max(floor, min(value, ceiling))

    # ─── VPU 子进程 ───────────────────────────────────────────────────
    def _start_mx(self, width: int, height: int, bitrate: int) -> None:
        self._stop_mx()
        bitrate = max(500_000, min(int(bitrate), 40_000_000))
        level = h264_level(width, height, 25)
        args = [
            _rtc_mxenc_bin(), "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", "%dx%d" % (width, height), "-r", "25", "-i", "pipe:0",
            "-c:v", "h264_mxenc", "-preset", "veryfast",
            "-profile:v", "high", "-level", level, "-rc", "cbr",
            "-b:v", str(bitrate),
            "-maxrate", str(max(bitrate, int(bitrate * 1.1))),
            "-bufsize", str(max(bitrate // 2, 1_000_000)),
            "-g", "25", "-bf", "0", "-pix_fmt", "yuv420p",
            "-bsf:v", "dump_extra",
            "-f", "h264", "pipe:1",
        ]
        self._mx_proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, env=_mxenc_env(), start_new_session=True,
        )
        self._mx_err = threading.Thread(
            target=self._stderr_loop, name="webrtc-mxenc-log", daemon=True)
        self._mx_err.start()
        self._mx_width, self._mx_height, self._mx_bps = width, height, bitrate
        self._mx_queue = queue.Queue(maxsize=120)
        self._mx_stop = threading.Event()
        self._mx_pts.clear()
        self._mx_need_config = True
        self._mx_last_restart = time.monotonic()
        self._mx_state = {"buf": b"", "nals": [], "has_vcl": False, "key": False}
        self._mx_reader = threading.Thread(
            target=self._reader_loop, name="webrtc-mxenc-read", daemon=True)
        self._mx_reader.start()
        logger.info("[webrtc] h264_mxenc started %dx%d bitrate=%d level=%s",
                    width, height, bitrate, level)

    def _stop_mx(self) -> None:
        proc = self._mx_proc
        if proc is None:
            return
        try:
            if self._mx_stop is not None:
                self._mx_stop.set()
        except Exception:
            pass
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            if proc.stderr:
                proc.stderr.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            if self._mx_reader is not None:
                self._mx_reader.join(timeout=1)
        except Exception:
            pass
        self._mx_proc = None
        self._mx_reader = None
        self._mx_queue = None
        self._mx_pts.clear()

    def _flush_au(self) -> None:
        st = self._mx_state
        if st["has_vcl"] and st["nals"] and self._mx_queue is not None:
            try:
                self._mx_queue.put_nowait((st["nals"], st["key"]))
            except queue.Full:
                try:
                    self._mx_queue.get_nowait()
                    self._mx_queue.put_nowait((st["nals"], st["key"]))
                except Exception:
                    pass
        st["nals"] = []
        st["has_vcl"] = False
        st["key"] = False

    def _stderr_loop(self) -> None:
        proc = self._mx_proc
        if proc is None or proc.stderr is None:
            return
        while self._mx_stop is not None and not self._mx_stop.is_set():
            try:
                line = proc.stderr.readline()
            except Exception:
                break
            if not line:
                break
            msg = line.decode("utf-8", "ignore").strip()
            if msg:
                logger.warning("[webrtc][mxenc] %s", msg[:500])

    def _reader_loop(self) -> None:
        st = self._mx_state
        proc = self._mx_proc
        while self._mx_stop is not None and not self._mx_stop.is_set():
            try:
                chunk = proc.stdout.read(65536)
            except Exception:
                break
            if not chunk:
                break
            st["buf"] += chunk
            while True:
                i = st["buf"].find(b"\x00\x00\x01")
                if i < 0:
                    break
                j = st["buf"].find(b"\x00\x00\x01", i + 3)
                if j < 0:
                    break
                nal = st["buf"][i + 3:j]
                st["buf"] = st["buf"][j:]
                if not nal:
                    continue
                self._on_nal(nal)

    def _on_nal(self, nal: bytes) -> None:
        st = self._mx_state
        nal_type = nal[0] & 0x1F
        if nal_type in (7, 8):
            # SPS/PPS 属于紧随其后的 IDR/AU：先把上一帧收掉，不能挂到它的 P AU 上，
            # 否则首个 IDR 没有解码参数，旧版 Chromium（Electron 25）会一直等首帧。
            if st["has_vcl"]:
                self._flush_au()
            st["nals"].append(nal)
        elif nal_type in (1, 5):
            try:
                first = _first_mb_in_slice(nal)
            except Exception:
                first = 0
            if first == 0 and st["has_vcl"]:
                self._flush_au()
            st["nals"].append(nal)
            st["has_vcl"] = True
            if nal_type == 5:
                st["key"] = True
        else:
            st["nals"].append(nal)

    def _ensure_mx(self, width: int, height: int, bitrate: int) -> None:
        proc = self._mx_proc
        # 码率只在启动时使用：VPU 没有运行时改码率接口，REMB 每次微调都重启会
        # 反复清空编码管线（首帧 0 包）；只有分辨率变化/进程退出才重启。
        if proc is not None and proc.poll() is None and width == self._mx_width and height == self._mx_height:
            # 首帧之前 target 可能刚从默认 6M 被 _apply_video_bitrate 改成会话值；
            # 只在这个窗口允许一次升级，出过 AU 之后不再因 REMB 抖动重启。
            if (getattr(self, "_mx_dbg_ok", 0) == 0 and self._mx_bps
                    and bitrate > self._mx_bps * 1.5):
                logger.info("[webrtc] h264_mxenc target=%d（启动时 %d，尚未出 AU），重启到目标码率",
                            bitrate, self._mx_bps)
            else:
                return
        self._start_mx(width, height, bitrate)

    def _encode_mx(self, frame: av.VideoFrame, force_keyframe: bool) -> tuple[list[bytes], int]:
        timestamp = _h264.convert_timebase(frame.pts, frame.time_base, VIDEO_TIME_BASE)
        if self._mx_closed:
            return [], timestamp
        with self._mx_lock:
            # 不对 force_keyframe 重启：aiortc 在收不到帧时会持续 PLI，重启会反复
            # 清空编码管线，永远出不了第一帧。VPU 每 30 帧一个 IDR，恢复 ≤1.2s。
            try:
                self._ensure_mx(frame.width, frame.height, self.target_bitrate)
            except Exception:
                if self._mx_closed:
                    return [], timestamp
                logger.exception("[webrtc] h264_mxenc start failed, fallback to libx264")
                return super().encode(frame, force_keyframe)

            self._mx_pts.append((frame.pts, frame.time_base))
            try:
                bgr = frame.to_ndarray(format="bgr24")
                data = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
                self._mx_proc.stdin.write(data.tobytes())
                self._mx_proc.stdin.flush()
            except Exception:
                logger.exception("[webrtc] h264_mxenc write failed, restart")
                self._stop_mx()
                return [], timestamp

            try:
                nals, _key = self._mx_queue.get(timeout=0.5)
                if (frame.width == 2160 and frame.height == 3840
                        and (_key or self._mx_need_config)
                        and not any((n[0] & 0x1F) in (7, 8) for n in nals)):
                    # 4K 的 vpue 原始流不带 SPS/PPS；每个 IDR 都补一次（2160x3840 high 5.1）。
                    # 只在首帧补一次时，高码率首帧很大，客户端/中继错过就永远解不出；
                    # 每个关键帧补发参数集，晚加入或丢包的客户端也能在 1s 内恢复。
                    nals = [
                        bytes.fromhex("67640033ac131aa021c0786902000003000200000300641e2c4d40"),
                        bytes.fromhex("68ee05f2c0"),
                    ] + nals
                    self._mx_need_config = False
            except queue.Empty:
                self._mx_dbg = getattr(self, "_mx_dbg", 0) + 1
                if self._mx_dbg <= 10 or self._mx_dbg % 50 == 0:
                    logger.warning("[webrtc][mxenc] no AU call=%d %dx%d alive=%s",
                                   self._mx_dbg, frame.width, frame.height,
                                   self._mx_proc.poll() if self._mx_proc else None)
                return [], timestamp

            # 临时诊断：ZL_MXENC_DUMP=/tmp/x.h264 时把 mxenc 原始 NAL 落盘，
            # 用 ffmpeg 直接解，区分“编码器坏流”和“RTP/aiortc 组装坏”。
            _dump = os.environ.get("ZL_MXENC_DUMP")
            if _dump and getattr(self, "_mx_dump_n", 0) < 250:
                try:
                    with open(_dump, "ab") as _f:
                        for _n in nals:
                            _f.write(b"\x00\x00\x00\x01")
                            _f.write(_n)
                    self._mx_dump_n = getattr(self, "_mx_dump_n", 0) + 1
                except Exception:
                    pass

            if self._mx_pts:
                pts, time_base = self._mx_pts.popleft()
                timestamp = _h264.convert_timebase(pts, time_base, VIDEO_TIME_BASE)
            self._mx_dbg_ok = getattr(self, "_mx_dbg_ok", 0) + 1
            if self._mx_dbg_ok <= 5 or self._mx_dbg_ok % 100 == 0:
                logger.info("[webrtc][mxenc] AU call=%d nals=%d pts=%s",
                            self._mx_dbg_ok, len(nals), timestamp)
            return self._packetize(nals), timestamp

    def encode(self, frame, force_keyframe: bool = False) -> tuple[list[bytes], int]:
        assert isinstance(frame, av.VideoFrame)
        # 全分辨率走 VPU（720p/1080p/4K）；厂商 ffmpeg 不可用时回退 libx264
        if not _mxenc_bin() or self._mx_closed:
            return super().encode(frame, force_keyframe)
        return self._encode_mx(frame, force_keyframe)

    def close(self):
        """显式停止 VPU 子进程（PC/会话关闭时由 rtc_manager 调用，避免 ffmpeg 残留）。

        不能持有 _mx_lock：encode 线程可能正拿着锁阻塞等 AU，close 必须能直接
        关 stdin / terminate 把它打断。
        """
        self._mx_closed = True
        self._stop_mx()

    def __del__(self):
        try:
            self._stop_mx()
        except Exception:
            pass


def install_mxenc_encoder() -> None:
    global _installed
    if _installed:
        return
    mode = (os.environ.get("ZL_WEBRTC_ENCODER", "auto") or "auto").strip().lower()
    if mode in ("0", "off", "libx264", "false", "no"):
        logger.info("[webrtc] h264_mxenc disabled (ZL_WEBRTC_ENCODER=%s)", mode)
        return
    if not _mxenc_bin():
        logger.warning("[webrtc] h264_mxenc unavailable, keep libx264")
        return
    import aiortc.codecs as _codecs

    _codecs.H264Encoder = ZLMXEncH264Encoder
    _h264.H264Encoder = ZLMXEncH264Encoder
    _installed = True
    logger.info("[webrtc] h264_mxenc installed for all resolutions (mode=%s)", mode)
