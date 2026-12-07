###############################################################################
#  WS 降级通道的 H.264 编码（libx264 独立进程）
#
#  为什么不用服务进程内编码：talking 进程的 GIL 被推理线程占得很满，进程内 JPEG
#  实测只能稳定输出约 10fps；把编码放到独立 ffmpeg 进程后，WS 侧只做取帧/缩放/写管道，
#  事件循环不再被编码拖住。客户端用 WebCodecs 硬解，画质和 CPU 都优于逐帧 JPEG。
#
#  输出：Annex-B → AVCC（4 字节长度前缀），并从 SPS/PPS 生成 avcC，供 WebCodecs
#  VideoDecoder 的 description 使用。
###############################################################################

import asyncio
import base64
import collections
import os
import queue
import shutil
import signal
import subprocess
import threading
import time

import cv2

from utils.logger import logger

cv2.setNumThreads(1)

BIN_H264 = 0x03  # WS 二进制消息：0x03 + flags(1) + AVCC(4 字节长度前缀的 NAL)


def h264_level(width: int, height: int, fps: int = 25) -> str:
    """按宏块数选 H.264 level（不能只看像素数）。

    1446x2572 只有 3.7MP，但宏块 91x161=14651，超过 Level 4.2 的 MaxFS=8704；
    客户端硬解遇到超规格帧会停解，表现为 5s 没新帧后触发看门狗重连。
    Level 4.2: MaxFS 8704 / MaxMBPS 522240；5.0: 22080 / 589824；5.1: 36864 / 983040。
    """
    mb_w = (int(width) + 15) // 16
    mb_h = (int(height) + 15) // 16
    mb = mb_w * mb_h
    mbps = mb * max(1, int(fps))
    if mb <= 8704 and mbps <= 522240:
        return "4.2"
    if mb <= 22080 and mbps <= 589824:
        return "5.0"
    return "5.1"


def _ffmpeg_bin() -> str:
    explicit = os.environ.get("WS_FFMPEG_BIN", "")
    if explicit and os.path.isfile(explicit):
        return explicit
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    # 进程名可读：WS 1080p/720p 的 CPU x264
    alias = os.path.join(root, "runtime", "bin", "zl-ws-x264")
    if os.path.isfile(alias):
        return alias
    bundled = os.path.join(root, "runtime", "bin", "ffmpeg")
    if os.path.isfile(bundled):
        return bundled
    return shutil.which("ffmpeg") or "ffmpeg"


def _mxenc_bin() -> str:
    """带 MetaX VPU 编码器的厂商 ffmpeg（FFmpeg 4.x + h264_mxenc）。"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    alias = os.path.join(root, "runtime", "bin", "zl-ws-mxenc")
    if os.path.isfile(alias):
        return alias
    explicit = os.environ.get("ZL_FFMPEG_MXENC_BIN", "")
    if explicit and os.path.isfile(explicit):
        return explicit
    for path in ("/opt/maca/ffmpeg/bin/ffmpeg", "/opt/maca-3.5.3/ffmpeg/bin/ffmpeg"):
        if os.path.isfile(path):
            return path
    return ""


def _mxenc_env():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    paths = [
        os.environ.get("ZL_MXENC_LIB_PATH", ""),
        os.path.join(root, "runtime", "lib"),
        "/opt/maca/ffmpeg/thirdparty/lib",
        "/opt/maca/ffmpeg/lib",
        "/opt/maca/lib",
    ]
    old = os.environ.get("LD_LIBRARY_PATH", "")
    if old:
        paths.append(old)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(p for p in paths if p)
    env.setdefault("MXLOG_LEVEL", "1")
    return env


def _select_encoder(width: int, height: int) -> str:
    explicit = (os.environ.get("ZL_H264_ENCODER", "auto") or "auto").strip().lower()
    if explicit in ("libx264", "h264_mxenc"):
        return explicit if (explicit != "h264_mxenc" or _mxenc_bin()) else "libx264"
    # auto：有厂商 ffmpeg 就全分辨率走 VPU（720p/1080p/4K）；缺失/失败回退 libx264
    if _mxenc_bin():
        return "h264_mxenc"
    return "libx264"


def _first_mb_in_slice(nal: bytes) -> int:
    """读 slice header 的 first_mb_in_slice（ue(v)）。

    x264 的 ultrafast 预设默认开 sliced-threads，一帧会被拆成多个 slice NAL；
    只有 first_mb_in_slice==0 才是新帧的第一个 slice，用它来切 access unit。
    """
    data = nal[1:]
    if not data:
        return 0
    bitpos = 0
    total_bits = len(data) * 8

    def read_bit() -> int:
        nonlocal bitpos
        if bitpos >= total_bits or bitpos >= 64:
            return -1
        b = (data[bitpos >> 3] >> (7 - (bitpos & 7))) & 1
        bitpos += 1
        return b

    zeros = 0
    while True:
        bit = read_bit()
        if bit != 0:
            break
        zeros += 1
        if zeros > 32 or bit < 0:
            return 0
    if zeros == 0:
        return 0
    val = 1
    for _ in range(zeros):
        bit = read_bit()
        if bit < 0:
            return 0
        val = (val << 1) | bit
    return val - 1


class H264Encoder:
    """把 av.VideoFrame 匀速喂给 ffmpeg，输出按 access unit 切好的 AVCC。"""

    _PROFILES = ("baseline", "main", "high")
    _PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium")

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, default))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        try:
            return int(os.environ.get(name, default))
        except (TypeError, ValueError):
            return default

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 25,
        bitrate: int = 2_000_000,
        preset: str = "",
        profile: str = "",
        gop_seconds: float = 0.0,
        maxrate_factor: float = 0.0,
        bufsize_factor: float = 0.0,
        threads: int = 0,
    ):
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.bitrate = max(200_000, int(bitrate))
        self.preset = (preset or os.environ.get("WS_VIDEO_X264_PRESET", "superfast") or "superfast").strip().lower()
        if self.preset not in self._PRESETS:
            self.preset = "superfast"
        self.profile = (profile or os.environ.get("WS_VIDEO_PROFILE", "baseline") or "baseline").strip().lower()
        if self.profile not in self._PROFILES:
            self.profile = "baseline"
        self.gop_seconds = float(gop_seconds or self._env_float("WS_VIDEO_GOP_SECONDS", 0.8))
        self.gop_seconds = min(5.0, max(0.1, self.gop_seconds))
        self.maxrate_factor = float(maxrate_factor or self._env_float("WS_VIDEO_MAXRATE_FACTOR", 1.1))
        self.maxrate_factor = min(3.0, max(1.0, self.maxrate_factor))
        self.bufsize_factor = float(bufsize_factor or self._env_float("WS_VIDEO_BUFSIZE_FACTOR", 1.0))
        self.bufsize_factor = min(4.0, max(0.5, self.bufsize_factor))
        self.threads = int(threads or self._env_int("WS_VIDEO_X264_THREADS", 2))
        self.threads = min(16, max(1, self.threads))
        self.encoder = _select_encoder(width, height)
        self.input_yuv = self.encoder == "h264_mxenc"
        if self.encoder == "h264_mxenc":
            if self.preset not in ("veryfast", "faster", "fast", "medium", "slow", "slower"):
                self.preset = "veryfast"
            if self.profile == "baseline":
                self.profile = "high"
        # GOP 默认 0.8s：掉帧后最多 0.8s 靠关键帧恢复；比 0.4s 少一半 I 帧开销，
        # 同码率下 P 帧细节更多，画质更接近公开页 WebRTC。
        self._gop = max(1, int(round(self.fps * self.gop_seconds)))

        self.avcc = b""
        self.codec_string = ""

        self._loop = None
        self._async_q = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._feed_q = queue.Queue(maxsize=4)

        self._proc = None
        self._threads = []
        self.on_exit = None

        self._sps = None
        self._pps = None
        if self.encoder == "h264_mxenc":
            self.profile = "high"
            # 4K 的 vpue 原始流不带 SPS/PPS，用固定头兜底；
            # 720p/1080p 的流自带 SPS/PPS，必须用流里的（否则 avcC 写成 4K，浏览器黑屏）。
            if (self.width, self.height) == (2160, 3840):
                self._sps = bytes.fromhex(
                    "67640033ac131aa021c0786902000003000200000300641e2c4d40")
                self._pps = bytes.fromhex("68ee05f2c0")
                self._try_config()
        # 已写入 ffmpeg 的帧序号（FIFO），用于把输出的 AU 和输入帧对上，
        # 让音频门控以「这帧视频真的发出去了」为准。
        self._inflight = collections.deque()
        self._inflight_lock = threading.Lock()
        self._buf = bytearray()
        self._au_nals = []
        self._au_has_vcl = False
        self._au_key = False
        self.dropped = 0
        # 对账计数（只统计，不影响逻辑）
        self.feed_pushed = 0
        self.feed_dropped = 0
        self.feeder_writes = 0
        self.feeder_dups = 0
        self.feeder_starved = 0
        self.aus = 0
        self.async_dropped = 0

    # ─── 生命周期 ────────────────────────────────────────────────────
    def start(self, loop) -> None:
        self._loop = loop
        self._async_q = asyncio.Queue(maxsize=60)

        if self.encoder == "h264_mxenc":
            level = h264_level(self.width, self.height, self.fps)
            args = [
                _mxenc_bin(), "-hide_banner", "-loglevel", "warning",
                "-f", "rawvideo", "-pix_fmt", "yuv420p",
                "-s", "%dx%d" % (self.width, self.height),
                "-r", str(self.fps), "-i", "pipe:0",
                "-c:v", "h264_mxenc", "-preset", self.preset,
                "-profile:v", self.profile, "-level", level,
                "-rc", "cbr", "-b:v", str(self.bitrate),
                "-maxrate", str(max(self.bitrate, int(self.bitrate * self.maxrate_factor))),
                "-bufsize", str(max(self.bitrate // 2, int(self.bitrate * self.bufsize_factor))),
                "-g", "25", "-bf", "0", "-pix_fmt", "yuv420p",
                "-bsf:v", "dump_extra",
                "-f", "h264", "pipe:1",
            ]
            env = _mxenc_env()
        else:
            args = [
                _ffmpeg_bin(), "-hide_banner", "-loglevel", "warning",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", "%dx%d" % (self.width, self.height),
                "-r", str(self.fps), "-i", "pipe:0",
                "-c:v", "libx264", "-preset", self.preset, "-tune", "zerolatency",                "-threads", str(self.threads),
                "-profile:v", self.profile, "-pix_fmt", "yuv420p",
                "-g", str(self._gop), "-keyint_min", str(self._gop), "-sc_threshold", "0",
                "-b:v", str(self.bitrate),
                "-maxrate", str(max(self.bitrate, int(self.bitrate * self.maxrate_factor))),
                "-bufsize", str(max(self.bitrate // 2, int(self.bitrate * self.bufsize_factor))),
                "-f", "h264", "pipe:1",
            ]
            env = None
        logger.info("[ws-h264] encoder=%s %dx%d@%d bitrate=%d profile=%s preset=%s",
                    self.encoder, self.width, self.height, self.fps,
                    self.bitrate, self.profile, self.preset)
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
            # 独立进程组：ffmpeg 有时会派生子进程，按组回收才不会有残留进程继续吃 CPU
            start_new_session=True,
        )
        for target, name in (
            (self._feeder_loop, "ws-h264-feed"),
            (self._reader_loop, "ws-h264-read"),
            (self._stderr_loop, "ws-h264-log"),
        ):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        self._terminate_proc()
        for t in self._threads:
            # 不能 join 自己（_reader_loop 里发现 ffmpeg 退出时可能回调到 stop）
            if t is threading.current_thread():
                continue
            if t.name == "ws-h264-read" and t.is_alive():
                # reader 卡在阻塞 read 上时关掉 stdout 让它退出
                try:
                    if self._proc is not None and self._proc.stdout:
                        self._proc.stdout.close()
                except Exception:
                    pass
            t.join(timeout=2)

    def _terminate_proc(self) -> None:
        """无论如何都要收掉 ffmpeg 进程（含其进程组），防止断连后残留抢 CPU。"""
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is not None:
            return
        pid = proc.pid
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=3)
            return
        except Exception:
            pass
        logger.warning("[ws-h264] ffmpeg 未在 3s 内退出，强制 kill pgid=%s", pid)
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout)

    # ─── 喂帧 ────────────────────────────────────────────────────────
    def push_frame(self, frame, seq: int = -1) -> None:
        """由 WS 事件循环调用（只入队，不阻塞）。"""
        item = (frame, seq)
        self.feed_pushed += 1
        try:
            self._feed_q.put_nowait(item)
        except queue.Full:
            self.feed_dropped += 1
            try:
                self._feed_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._feed_q.put_nowait(item)
            except queue.Full:
                pass

    def _feeder_loop(self) -> None:
        ptime = 1.0 / self.fps
        start = time.monotonic()
        n = 0
        last = None
        last_seq = -1
        while not self._stop.is_set():
            target = start + n * ptime
            now = time.monotonic()
            if now < target:
                self._stop.wait(target - now)
                continue
            try:
                frame, seq = self._feed_q.get_nowait()
                last, last_seq = frame, seq
            except queue.Empty:
                frame, seq = last, last_seq
                if frame is not None:
                    self.feeder_dups += 1
                else:
                    self.feeder_starved += 1
            if frame is not None:
                try:
                    bgr = frame.to_ndarray(format="bgr24")
                    if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
                        bgr = cv2.resize(
                            bgr, (self.width, self.height), interpolation=cv2.INTER_AREA
                        )
                    if self.input_yuv:
                        # VPU 编码器直接吃 yuv420p：管道数据减半，4K 下从 ~18fps 提到 ~30fps
                        data = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
                    else:
                        data = bgr
                    self._proc.stdin.write(data.tobytes())
                    self.feeder_writes += 1
                    with self._inflight_lock:
                        self._inflight.append(seq)
                except (BrokenPipeError, ValueError, OSError):
                    break
            n += 1
            if now - target > 1.0:  # 被调度卡住超过 1s：重新对齐
                start = now
                n = 0

    # ─── Annex-B → AVCC ─────────────────────────────────────────────
    def _reader_loop(self) -> None:
        stream = self._proc.stdout
        while not self._stop.is_set():
            try:
                chunk = stream.read(8192)
            except Exception:
                break
            if not chunk:
                break
            self._buf.extend(chunk)
            self._parse()
        self._flush_au()
        if not self._stop.is_set():
            logger.warning("[ws-h264] ffmpeg 输出结束，通知 WS 重连")
            # 自己收掉 ffmpeg，避免 on_exit 里停不下来留下僵尸进程抢 CPU
            self._stop.set()
            self._terminate_proc()
            if self.on_exit:
                try:
                    self.on_exit()
                except Exception:
                    pass

    def _stderr_loop(self) -> None:
        try:
            for line in iter(self._proc.stderr.readline, b""):
                text = line.decode("utf-8", "replace").strip()
                if text:
                    logger.warning("[ws-h264][ffmpeg] %s", text)
        except Exception:
            pass

    def _parse(self) -> None:
        data = bytes(self._buf)
        parts = data.split(b"\x00\x00\x01")
        if len(parts) <= 1:
            return
        # 最后一段可能不完整：保留（补回起始码），等下次读取
        self._buf = bytearray(b"\x00\x00\x01" + parts[-1])
        for part in parts[1:-1]:
            nal = part.lstrip(b"\x00")
            if nal:
                self._on_nal(nal)

    def _on_nal(self, nal: bytes) -> None:
        nal_type = nal[0] & 0x1F
        if nal_type == 7:  # SPS
            self._sps = nal
            self._try_config()
            return
        if nal_type == 8:  # PPS
            self._pps = nal
            self._try_config()
            return
        if nal_type in (1, 5):  # VCL：切片
            first_mb = _first_mb_in_slice(nal)
            if self._au_has_vcl and first_mb == 0:
                self._flush_au()
            self._au_has_vcl = True
            if nal_type == 5:
                self._au_key = True
        self._au_nals.append(nal)

    def _try_config(self) -> None:
        if self.avcc or not (self._sps and self._pps):
            return
        sps, pps = self._sps, self._pps
        if len(sps) < 4 or len(pps) < 1:
            return
        self.avcc = (
            bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1])
            + len(sps).to_bytes(2, "big") + sps
            + b"\x01" + len(pps).to_bytes(2, "big") + pps
        )
        self.codec_string = "avc1." + bytes([sps[1], sps[2], sps[3]]).hex().upper()
        self._ready.set()

    def _flush_au(self) -> None:
        nals = self._au_nals
        self._au_nals = []
        self._au_has_vcl = False
        key = self._au_key
        self._au_key = False
        if not nals or not self.avcc:
            return
        # SPS/PPS 已在 avcC 里；AU 只保留 VCL/SEI/AUD 等
        kept = [n for n in nals if (n[0] & 0x1F) not in (7, 8)]
        if not kept:
            return
        # 只有真正要交付的 AU 才消费一个 inflight 序号
        with self._inflight_lock:
            seq = self._inflight.popleft() if self._inflight else -1
        avcc = b"".join(len(n).to_bytes(4, "big") + n for n in kept)
        self.aus += 1
        self._deliver(key, avcc, seq)

    def _deliver(self, key: bool, avcc: bytes, seq: int = -1) -> None:
        def _put():
            q = self._async_q
            if q is None:
                return
            if q.full():
                # 队列满说明 WS 发送侧被客户端 TCP 窗口卡住（主线程忙/网络抖动）。
                # 丢最旧的 AU 会让解码器失去参考帧，尽量给足缓冲（60 帧 ≈ 2.4s），
                # 真到这一步再丢，并计数用于排查。
                try:
                    q.get_nowait()
                except Exception:
                    pass
                self.dropped += 1
                self.async_dropped += 1
                if self.dropped % 25 == 0:
                    logger.warning("[ws-h264] 发送队列积压，已丢弃 %d 帧", self.dropped)
            q.put_nowait((key, avcc, seq))

        try:
            self._loop.call_soon_threadsafe(_put)
        except Exception:
            pass

    def stats(self) -> dict:
        return {
            'feed_pushed': self.feed_pushed,
            'feed_dropped': self.feed_dropped,
            'feeder_writes': self.feeder_writes,
            'feeder_dups': self.feeder_dups,
            'feeder_starved': self.feeder_starved,
            'aus': self.aus,
            'async_dropped': self.async_dropped,
            'width': self.width,
            'height': self.height,
            'fps': self.fps,
            'bitrate': self.bitrate,
            'profile': self.profile,
            'preset': self.preset,
            'gop': self._gop,
            'gop_seconds': self.gop_seconds,
            'threads': self.threads,
            'maxrate': max(self.bitrate, int(self.bitrate * self.maxrate_factor)),
            'bufsize': max(self.bitrate // 2, int(self.bitrate * self.bufsize_factor)),
        }

    # ─── 给 WS 协程使用 ─────────────────────────────────────────────
    async def next_au(self):
        return await self._async_q.get()

    def ready_payload(self) -> dict:
        return {
            "codec": "h264",
            "codecString": self.codec_string,
            "avcC": base64.b64encode(self.avcc).decode("ascii"),
        }
