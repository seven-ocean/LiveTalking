###############################################################################
#  Copyright (C) 2025 四川昱扬科技有限公司
#
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################
#
#  Avatar 基类 — 合并自 basereal.py，集成到 Async Pipeline
#

import math
from numpy.typing import NDArray
import torch
import numpy as np
import subprocess
import os
import time
import cv2
import glob
import soxr
import queue
from queue import Queue
from threading import Thread, Event, Lock
from io import BytesIO
import soundfile as sf
import asyncio
from enum import Enum
import json
import importlib
import registry

import torch.multiprocessing as mp
from dataclasses import dataclass, field

from av import AudioFrame, VideoFrame
from fractions import Fraction

from utils.logger import logger
from utils.image import read_imgs,mirror_index

# 每帧右下角/左上角水印：默认关闭，避免每帧多一次绘制与像素拷贝
_FRAME_WATERMARK = os.environ.get("ZL_FRAME_WATERMARK", "0").strip().lower() in (
    "1", "true", "yes", "on")

# class State(Enum):
#     INIT=0
#     WAIT=1
#     QUESTION=2
#     ANSWER=3

@dataclass
class AudioFrameData:
    data: NDArray[np.float32]
    type: int = 0  # 默认值
    userdata: dict = field(default_factory=dict)
    # 播放采样（TTS 原生/44.1k）；data 仍为 16k，用于口型/ASR
    data_play: NDArray[np.float32] = None
    # 整句（utterance）元数据：TTS 整段 wav 一次性入队时标记句号与块序号，
    # 供 MuseTalk 按整句 whisper 特征切口型条件（官方等价做法）。
    utt_id: str = ''
    chunk_index: int = -1



class BaseAvatar:
    # 同一会话只允许一条 render 循环：pc 重建/WS 降级通道并发时会各自拉起一条
    # worker，而 render() 里的 quit_event 是每次调用独立的，会被后者覆盖 ——
    # 旧循环永远等不到 stop，切得越多残留的推理/合成线程越多，表现为越来越卡。
    _render_guard = Lock()

    def begin_render(self) -> bool:
        with BaseAvatar._render_guard:
            if getattr(self, "_render_active", False):
                logger.warning(
                    "[%s] render 重复启动被拒绝（同一会话只允许一条渲染循环）",
                    getattr(self, "sessionid", "?"),
                )
                return False
            self._render_active = True
            return True

    def end_render(self) -> None:
        with BaseAvatar._render_guard:
            self._render_active = False

    def __init__(self, opt):
        self.opt = opt
        self.sample_rate = 16000
        self.chunk = self.sample_rate // (opt.fps*2) # 320 samples per chunk (20ms)
        # 产出节流模式：legacy=严格按 batch/fps 节拍；
        # official=官方 LiveTalking"跑在前面+队列背压"；bounded=双队列有界背压；
        # sync25=视频与推理同频 25fps、按音频水位背压。
        self.pacing_mode = str(getattr(opt, 'pacing', '') or 'legacy').strip().lower()
        if self.pacing_mode not in ('legacy', 'official', 'bounded', 'sync25', 'runway'):
            self.pacing_mode = 'legacy'
        # 播放采样率统一 48k：WebRTC/Opus 与多数声卡的原生时钟都是 48k，
        # 这样播放链路两端都不需要重采样；口型/ASR 仍是 16k（只转一次，不在播放路径）。
        # 口径优先级：本会话参数（能力中心「音频口径」）> 部署环境变量 > 48k
        try:
            self.playback_rate = int(
                getattr(opt, 'playback_rate', 0)
                or os.environ.get("TALK_PLAYBACK_SR", "48000")
                or 48000)
        except (TypeError, ValueError):
            self.playback_rate = 48000
        self.play_chunk = max(1, self.playback_rate // (opt.fps*2))
        # 播放侧有状态重采样器（只有帧没有 data_play 时才用，如待机静音/固定音频）
        self._play_rs = None
        self.sessionid = self.opt.sessionid

        self.speaking = False
        self.recording = False
        self.interrupted = False      # 打断标志，供 put_audio_file 循环检查
        self._record_video_pipe = None
        self._record_audio_pipe = None
        self.width = self.height = 0

        self.custom_audiotype = 0 # 0: normal, 1: sinlence, >1: custom audio
        self.custom_img_cycle = {}
        self.custom_audio_cycle = {}
        self.custom_audio_index = {}
        self.custom_index = {}
        # self.custom_opt = {}
        self.__loadcustom()

        self.batch_size = opt.batch_size
        self.res_frame_queue = Queue(self.batch_size*2)
        self.render_event = Event()

        _tts_modules = {
            'edgetts': 'tts.edge',
            'gpt-sovits': 'tts.sovits',
            'xtts': 'tts.xtts',
            'cosyvoice': 'tts.cosyvoice',
            'fishtts': 'tts.fish',
            'tencent': 'tts.tencent',
            'doubao': 'tts.doubao',
            'indextts2': 'tts.indextts2',
            'azuretts': 'tts.azure',
            'qwentts': 'tts.qwentts',
            'omnitts': 'tts.omnitts'
        }

        if opt.tts in _tts_modules:
            importlib.import_module(_tts_modules[opt.tts])
            self.tts = registry.create("tts", opt.tts, opt=opt, parent=self)
        else:
            logger.error(f"TTS module {opt.tts} not found.")

        _output_modules = {
            'webrtc': 'streamout.webrtc',
            'rtcpush': 'streamout.webrtc',
            # 客户端 WS 降级通道：帧由 player 的 ws 槽位提供，输出模块仍需存在，
            # 否则 process_frames 会因为没有 self.output 直接崩掉。
            'ws': 'streamout.webrtc',
            'websocket': 'streamout.webrtc',
            'rtmp': 'streamout.rtmp',
            'virtualcam': 'streamout.virtualcam'
        }

        # 初始化 Output 模块
        if opt.transport in _output_modules:
            try:
                importlib.import_module(_output_modules[opt.transport])
                self.output = registry.create("streamout", opt.transport, opt=opt, parent=self)
            except ModuleNotFoundError:
                logger.error(f"Output transport module {_output_modules[opt.transport]} not found.")
        else:
            logger.error(f"Output transport {opt.transport} not found in map.")

    # 如果系统没有使用 pipeline，或者为了向后兼容原来的 ttsreal.py
    def put_msg_txt(self, msg, datainfo:dict={}):
        if hasattr(self, 'tts'):
            self.tts.put_msg_txt(msg, datainfo)
    
    def put_audio_frame(self, audio_chunk:NDArray[np.float32], datainfo:dict={},
                        utt_id:str='', chunk_index:int=-1,
                        data_play:NDArray[np.float32]=None): # 16khz 20ms pcm
        if hasattr(self, 'asr'):
            self.asr.put_audio_frame(audio_chunk, datainfo,
                                     utt_id=utt_id, chunk_index=chunk_index,
                                     data_play=data_play)

    def _next_utt_id(self) -> str:
        self._utt_seq = getattr(self, '_utt_seq', 0) + 1
        sid = getattr(self, 'sessionid', '') or getattr(
            getattr(self, 'opt', None), 'sessionid', '') or 'utt'
        return f"{sid}-{self._utt_seq}"

    def put_audio_file(self, filebyte, datainfo:dict={}): 
        self.interrupted = False  # 每个新文件开始时重置
        # 口型/ASR 用 16k；播放用 TTS 原生/44.1k，避免 44.1→16 的带宽裁切
        stream = self.__create_bytes_stream(BytesIO(filebyte))
        stream_play = self.__create_bytes_stream_play(BytesIO(filebyte))
        # 整句登记：MuseTalk 需要按整句算一次 whisper 特征（官方等价做法）
        utt_id = self._next_utt_id()
        if hasattr(self.asr, 'set_utterance'):
            self.asr.set_utterance(utt_id, stream)
        streamlen = stream.shape[0]
        idx = 0
        idx_play = 0
        first = True
        while streamlen >= self.chunk:
            if self.interrupted:
                self.interrupted = False
                logger.info(f'[INFO] put_audio_file interrupted by flush_talk, remaining {streamlen} samples')
                break
            eventpoint = {}
            if first:
                eventpoint = {'status': 'start'}
                first = False
            if streamlen - self.chunk < self.chunk:
                eventpoint = {'status': 'end'}
            eventpoint.update(**datainfo)
            dplay = stream_play[idx_play:idx_play+self.play_chunk]
            if dplay.shape[0] < self.play_chunk:
                dplay = np.pad(dplay, (0, self.play_chunk - dplay.shape[0]))
            self.put_audio_frame(stream[idx:idx+self.chunk], eventpoint,
                                 utt_id=utt_id, chunk_index=idx // self.chunk,
                                 data_play=dplay)
            streamlen -= self.chunk
            idx += self.chunk
            idx_play += self.play_chunk

    def put_audio_filepath(self, filepath, datainfo:dict={}): 
        self.interrupted = False  # 每个新文件开始时重置
        stream = self.__create_bytes_stream(filepath)
        stream_play = self.__create_bytes_stream_play(filepath)
        utt_id = self._next_utt_id()
        if hasattr(self.asr, 'set_utterance'):
            self.asr.set_utterance(utt_id, stream)
        streamlen = stream.shape[0]
        idx = 0
        idx_play = 0
        first = True
        while streamlen >= self.chunk:
            if self.interrupted:
                self.interrupted = False
                logger.info(f'[INFO] put_audio_filepath interrupted by flush_talk, remaining {streamlen} samples')
                break
            eventpoint = {}
            if first:
                eventpoint = {'status': 'start'}
                first = False
            if streamlen - self.chunk < self.chunk:
                eventpoint = {'status': 'end'}
            eventpoint.update(**datainfo)
            dplay = stream_play[idx_play:idx_play+self.play_chunk]
            if dplay.shape[0] < self.play_chunk:
                dplay = np.pad(dplay, (0, self.play_chunk - dplay.shape[0]))
            self.put_audio_frame(stream[idx:idx+self.chunk], eventpoint,
                                 utt_id=utt_id, chunk_index=idx // self.chunk,
                                 data_play=dplay)
            streamlen -= self.chunk
            idx += self.chunk
            idx_play += self.play_chunk

    
    def __create_bytes_stream(self, byte_stream):
        stream, sample_rate = sf.read(byte_stream) # [T*sample_rate,] float64
        logger.info(f'[INFO]put audio stream {sample_rate}: {stream.shape}')
        stream = stream.astype(np.float32)

        if stream.ndim > 1:
            logger.info(f'[WARN] audio has {stream.shape[1]} channels, only use the first.')
            stream = stream[:, 0]
    
        if sample_rate != self.sample_rate and stream.shape[0] > 0:
            n_in = int(stream.shape[0])
            t0 = time.perf_counter()
            # 口型模型要求 16k：这里只做一次 48k/44.1k -> 16k。
            # 用 soxr 替代 resampy（实测 5s/48k：126ms -> 0.9ms）。
            stream = soxr.resample(stream, sample_rate, self.sample_rate)
            cost = (time.perf_counter() - t0) * 1000.0
            logger.info('[conv] audio %d->%d samples=%d cost=%.1fms',
                        sample_rate, self.sample_rate, n_in, cost)

        return stream

    def __create_bytes_stream_play(self, byte_stream):
        """播放采样：保留 TTS 原生；非 48k 时整句只重采样一次到 playback_rate。"""
        stream, sample_rate = sf.read(byte_stream)
        stream = stream.astype(np.float32)
        if stream.ndim > 1:
            stream = stream[:, 0]
        if sample_rate != self.playback_rate and stream.shape[0] > 0:
            logger.info('[INFO] playback resample %s -> %s (once per file)',
                        sample_rate, self.playback_rate)
            stream = soxr.resample(stream, sample_rate, self.playback_rate)
        return stream

    def flush_talk(self):
        if hasattr(self, 'tts') and hasattr(self.tts, 'flush_talk'):
            self.tts.flush_talk()
        if hasattr(self, 'asr') and hasattr(self.asr, 'flush_talk'):
            self.asr.flush_talk()
        self.custom_audiotype = 0
        self.interrupted = True                     # 设置打断标志
        # 清空 mel 特征队列，防止 inference 线程读到旧 mel chunks 导致 ONNX shape mismatch
        while not self.asr.feat_queue.empty():
            try:
                self.asr.feat_queue.get_nowait()
            except queue.Empty:
                break
        # 清空音频帧输出队列，防止 inference 线程读到旧 audio frames
        while not self.asr.output_queue.empty():
            try:
                self.asr.output_queue.get_nowait()
            except queue.Empty:
                break
        # 清空渲染帧队列中的残留帧（避免旧 TTS 帧继续渲染）
        while not self.res_frame_queue.empty():
            try:
                self.res_frame_queue.get_nowait()
            except queue.Empty:
                break
        # 清空 MelASR 音频帧滑动窗口，避免新旧音频混合导致口型异常
        if hasattr(self, 'asr') and hasattr(self.asr, 'frames'):
            self.asr.frames.clear()

    # def flush(self):
    #     self.flush_talk()

    def is_speaking(self) -> bool:
        return self.speaking
    
    def __loadcustom(self):
        """加载自定义动作配置（动作编排）。

        加载顺序（同一 audiotype，高优先级覆盖低优先级）：
          1) per-avatar 本地配置 data/avatars/{avatar_id}/actions.json —— 该形象自己的动作，最高优先；
          2) 显式配置（CLI --customvideo_config / offer custom_config）—— 按 avatar_id 过滤后兜底，
             仅补充 actions.json 未覆盖的 audiotype；配置项 avatar_id 字段为空或缺省视为全局动作。

        这样在 A 形象切换到 B 形象时，B 只加载 B 自己的动作（per-avatar 优先），
        全局/跨形象的动作项被过滤，避免自定义动作串用。
        """
        avatar_id = getattr(self.opt, 'avatar_id', '')
        merged = []
        seen_types = set()

        # 1) per-avatar 本地配置：data/avatars/{avatar_id}/actions.json（操作台生成）
        action_file = os.path.join('data', 'avatars', avatar_id, 'actions.json')
        if avatar_id and os.path.exists(action_file):
            try:
                with open(action_file, 'r', encoding='utf-8') as f:
                    local_items = json.load(f)
                merged.extend(local_items)
                seen_types = {item['audiotype'] for item in local_items}
                logger.info(f"[custom] 形象 {avatar_id} 加载 per-avatar 动作 {len(local_items)} 项: {action_file}")
            except Exception as e:
                logger.error(f"[custom] 加载 {action_file} 失败: {e}")

        # 2) 显式配置（CLI customvideo_config / offer custom_config）：按 avatar_id 过滤
        if hasattr(self.opt, 'customopt') and self.opt.customopt:
            for item in self.opt.customopt:
                item_avatar = item.get('avatar_id', '')
                if item_avatar and item_avatar != avatar_id:
                    logger.warning(f"[custom] 跳过 {item_avatar} 的动作项（当前形象 {avatar_id}）")
                    continue
                if item['audiotype'] in seen_types:
                    continue  # 形象自己的动作优先，全局项不覆盖
                merged.append(item)
                seen_types.add(item['audiotype'])

        # 3) 逐项加载；imgpath 无匹配图片时跳过并告警
        for item in merged:
            if item.get('audiotype') is None:
                logger.warning(f"[custom] 跳过无效动作项（缺少 audiotype）: {item}")
                continue
            logger.info(item)
            input_img_list = glob.glob(os.path.join(item['imgpath'], '*.[jpJP][pnPN]*[gG]'))
            if not input_img_list:
                logger.warning(f"[custom] 跳过动作 audiotype={item['audiotype']}: imgpath 无匹配图片: {item.get('imgpath')}")
                continue
            input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            try:
                from server.avatar_frames import open_dir_store
                self.custom_img_cycle[item['audiotype']] = open_dir_store(
                    item['imgpath'], name=f"action:{avatar_id}:{item['audiotype']}")
            except ImportError:
                self.custom_img_cycle[item['audiotype']] = read_imgs(input_img_list)
            if item.get('audiopath'):
                if os.path.exists(item['audiopath']):
                    self.custom_audio_cycle[item['audiotype']], sample_rate = sf.read(item['audiopath'], dtype='float32')
                    self.custom_audio_index[item['audiotype']] = 0
                else:
                    logger.warning(f"[custom] 动作 audiotype={item['audiotype']} audiopath 不存在: {item['audiopath']}")
            self.custom_index[item['audiotype']] = 0

    def init_customindex(self):
        self.custom_audiotype = 0
        for key in self.custom_audio_index:
            self.custom_audio_index[key] = 0
        for key in self.custom_index:
            self.custom_index[key] = 0

    def close(self):
        """释放会话自有资源：动作帧 FrameStore 的后台线程持有引用，必须显式 close。"""
        for store in list(getattr(self, "custom_img_cycle", {}).values()):
            close = getattr(store, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("关闭动作帧缓存失败", exc_info=True)
        try:
            self.custom_img_cycle.clear()
            self.custom_audio_cycle.clear()
        except Exception:
            pass
        output = getattr(self, "output", None)
        if output is not None:
            try:
                output._player = None
            except Exception:
                pass

    def notify(self, eventpoint:dict):
        if eventpoint and eventpoint.get('status'):
            logger.info("notify:%s", eventpoint)

    def start_recording(self):
        if self.recording:
            return
        mx_env = None
        try:
            from server.ws_h264 import _mxenc_bin, _mxenc_env
            mx_bin = _mxenc_bin()
            if mx_bin:
                mx_env = _mxenc_env()
        except Exception:
            mx_bin = None
        self._record_video_yuv = bool(mx_bin)
        if mx_bin:
            command = [
                mx_bin, '-hide_banner', '-loglevel', 'warning',
                '-y', '-an',
                '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
                '-s', "{}x{}".format(self.width, self.height),
                '-r', '25', '-i', '-',
                '-c:v', 'h264_mxenc', '-preset', '1', '-profile:v', 'high',
                '-pix_fmt', 'yuv420p', '-g', '25', '-bf', '0',
                '-rc', 'cbr', '-b:v', '20000000',
                '-maxrate', '20000000', '-bufsize', '10000000',
                '-f', 'mp4', f'temp{self.opt.sessionid}.mp4',
            ]
        else:
            command = ['ffmpeg',
                       '-y', '-an',
                       '-f', 'rawvideo',
                       '-vcodec', 'rawvideo',
                       '-pix_fmt', 'bgr24',
                       '-s', "{}x{}".format(self.width, self.height),
                       '-r', str(25),
                       '-i', '-',
                       '-pix_fmt', 'yuv420p',
                       '-vcodec', "h264",
                       f'temp{self.opt.sessionid}.mp4']
        self._record_video_pipe = subprocess.Popen(command, shell=False, stdin=subprocess.PIPE, env=mx_env)

        acommand = ['ffmpeg',
                    '-y', '-vn',
                    '-f', 's16le',
                    '-ac', '1',
                    '-ar', '48000',
                    '-i', '-',
                    '-acodec', 'aac',
                    f'temp{self.opt.sessionid}.aac']
        self._record_audio_pipe = subprocess.Popen(acommand, shell=False, stdin=subprocess.PIPE)

        self._record_start = time.time()
        self._record_audio_started = False
        # 录制写盘独立线程：4K 下转 I420 + 写 12MB 管道约 10ms，同步写在渲染线程里
        # 会把贴回循环拖慢。这里渲染线程只入队，写线程按帧序落盘。
        # 视频帧按 1/25s 递增，和音频内容帧一一对应（50 个 20ms 音频帧 = 25 视频帧）；
        # 4K 推理/贴回跟不上时帧会积压在流水线里，停止录制时要先排空再关管道，
        # 否则视频尾部会比音频短，表现为“越到后面嘴越对不上”。
        self._record_audio_samples = 0
        self._record_video_frames = 0
        self._record_draining = False
        self._record_writer_quit = Event()
        self._record_video_q = Queue(maxsize=4)
        self._record_writer = Thread(target=self._record_video_writer, daemon=True)
        self._record_writer.start()
        self.recording = True

    def _record_expected_frames(self):
        return int(getattr(self, '_record_audio_samples', 0) / 1920)

    def _record_video_writer(self):
        """按帧序写 25fps CFR 视频轨，每帧固定 1/25s。"""
        while True:
            try:
                frame = self._record_video_q.get(timeout=0.1)
            except queue.Empty:
                if self._record_writer_quit.is_set():
                    break
                continue
            try:
                if getattr(self, '_record_video_yuv', False):
                    data = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
                else:
                    data = frame.tobytes()
                self._record_video_pipe.stdin.write(data)
            except (BrokenPipeError, ValueError, OSError):
                break
            self._record_video_frames += 1

    def record_video_data(self, image):
        if self.width == 0:
            self.height, self.width, _ = image.shape
        if not (self.recording or getattr(self, '_record_draining', False)):
            return
        q = getattr(self, '_record_video_q', None)
        if q is None:
            return
        try:
            q.put_nowait(image.copy())
        except queue.Full:
            # 写线程短暂落后时不阻塞渲染/音频线程，最多丢这一帧
            pass

    def record_audio_data(self, frame):
        if not self.recording:
            return
        if not getattr(self, '_record_audio_started', False):
            self._record_audio_started = True
            lead = max(0.0, time.time() - getattr(self, '_record_start', time.time()))
            if lead > 0.001:
                self._record_audio_pipe.stdin.write(
                    np.zeros(int(48000 * lead), dtype=np.int16).tobytes())
                self._record_audio_samples += int(48000 * lead)
        self._record_audio_pipe.stdin.write(frame.tobytes())
        self._record_audio_samples += len(frame)

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        # 先排空流水线：贴回/推理还有积压口型帧时，继续录制直到视频帧数追上音频内容
        try:
            expected = self._record_expected_frames()
            self._record_draining = True
            deadline = time.time() + 30.0
            while self._record_video_frames < expected and time.time() < deadline:
                time.sleep(0.05)
            if self._record_video_frames < expected:
                logger.warning(
                    "[record] drain timeout: video=%d expected=%d (audio %.2fs)",
                    self._record_video_frames, expected, self._record_audio_samples / 48000.0)
        except Exception:
            logger.exception('record drain failed')
        finally:
            self._record_draining = False
        try:
            writer = getattr(self, '_record_writer', None)
            if writer is not None:
                self._record_writer_quit.set()
                writer.join(timeout=8)
        except Exception:
            logger.exception('record video writer join failed')
        try:
            self._record_video_pipe.stdin.close()
        except Exception:
            pass
        self._record_video_pipe.wait()
        self._record_audio_pipe.stdin.close()
        self._record_audio_pipe.wait()
        
        record_path = os.path.join('data', 'record')
        os.makedirs(record_path, exist_ok=True)
        output_file = os.path.join(record_path, f"{self.opt.sessionid}.mp4")
        
        temp_aac = f"temp{self.opt.sessionid}.aac"
        temp_mp4 = f"temp{self.opt.sessionid}.mp4"
        
        cmd_combine_audio = f"ffmpeg -y -i {temp_aac} -i {temp_mp4} -c:v copy -c:a copy {output_file}"
        os.system(cmd_combine_audio)
        
        # 删除临时文件
        try:
            os.remove(temp_aac)
            os.remove(temp_mp4)
        except Exception as e:
            logger.error(f"Error removing temp files: {e}")

    # def mirror_index(self, size, index):
    #     turn = index // size
    #     res = index % size
    #     if turn % 2 == 0:
    #         return res
    #     else:
    #         return size - res - 1 
    
    def get_custom_audio_stream(self, audiotype):
        if self.custom_audio_index.get(audiotype) is None:
            # 该动作未配置固定音频（如讲解 reply / 无音频的思考），返回静音帧避免 KeyError
            return np.zeros(self.chunk, dtype=np.float32)
        idx = self.custom_audio_index[audiotype]
        stream = self.custom_audio_cycle[audiotype][idx:idx+self.chunk]
        self.custom_audio_index[audiotype] += self.chunk
        if self.custom_audio_index[audiotype] >= self.custom_audio_cycle[audiotype].shape[0]:
            self.custom_audiotype = 1
        return stream
    
    def set_custom_state(self, audiotype, reinit=True):
        print('set_custom_state:', audiotype)
        # 以画面帧为门禁：无画面帧的动作无法显式切换；
        # 原实现以 custom_audio_index 为门禁，导致无固定音频的动作（idle=1 / think=3）无法切换
        if self.custom_img_cycle.get(audiotype) is None:
            return
        self.custom_audiotype = audiotype
        if reinit:
            if audiotype in self.custom_audio_index:
                self.custom_audio_index[audiotype] = 0
            if audiotype in self.custom_index:
                self.custom_index[audiotype] = 0

    # ========================== 核心渲染及 Pipeline 桥接 ==========================
    def get_avatar_length(self):
        if hasattr(self, 'frame_list_cycle'):
            return len(self.frame_list_cycle)
        return 1

    def _push_audio_frames(self, audio_frames):
        """把一批播放音频立即推给播放轨（音频主时钟，不等贴回）。"""
        for audio_frame in audio_frames:
            # 口型/ASR 用 16k 的 data；播放用 data_play（TTS 原生/44.1k）
            play = getattr(audio_frame, 'data_play', None)
            if play is None:
                play = audio_frame.data
                if self.playback_rate != self.sample_rate and play.shape[0] > 0:
                    # 逐帧做无状态重采样会在每个 20ms 边界留下一次瞬态（电流音）。
                    # 这里改成每个会话一个有状态重采样器，跨帧连续。
                    if self._play_rs is None:
                        self._play_rs = soxr.ResampleStream(
                            self.sample_rate, self.playback_rate, 1, dtype='float32')
                    play = self._play_rs.resample_chunk(
                        np.asarray(play, dtype='float32'), last=False)
                    if play.shape[0] != self.play_chunk:
                        if play.shape[0] < self.play_chunk:
                            play = np.pad(play, (0, self.play_chunk - play.shape[0]))
                        else:
                            play = play[:self.play_chunk]
            play = np.clip(play, -1.0, 1.0)
            frame = (play * 32767).astype(np.int16)
            self.output.push_audio_frame(frame, audio_frame.userdata,
                                         sample_rate=self.playback_rate)
            self.record_audio_data(frame)

    def _put_res_frame(self, item):
        """视频预测队列满时丢最旧帧，绝不反压音频生产。"""
        try:
            self.res_frame_queue.put_nowait(item)
        except queue.Full:
            try:
                self.res_frame_queue.get_nowait()
            except queue.Empty:
                pass
            self.video_drop_produced = getattr(self, 'video_drop_produced', 0) + 1
            try:
                self.output.note_video_dropped()
            except Exception:
                pass
            try:
                self.res_frame_queue.put_nowait(item)
            except queue.Full:
                self.video_drop_produced += 1
                try:
                    self.output.note_video_dropped()
                except Exception:
                    pass

    def audio_producer(self, quit_event):
        """独立音频生产：按 20ms/帧实时产出，不受贴回/推理速度影响。"""
        logger.info('[audio] producer start session=%s', getattr(self, 'sessionid', '?'))
        while not quit_event.is_set():
            try:
                self.asr.run_step()
            except Exception:
                logger.exception('[audio] asr.run_step failed')
                time.sleep(0.05)
        logger.info('[audio] producer stop session=%s', getattr(self, 'sessionid', '?'))

    def inference(self, quit_event):
        length = self.get_avatar_length()
        index = 0
        count = 0
        counttime = 0
        last_speaking = False

        # syncnet_T = 12  # 时间步
        # weight_dtype = torch.float16  # 数据类型
        # infernum = 0
        logger.info('start inference')
        while not quit_event.is_set():
            starttime = time.perf_counter()
            audiofeat_batch = []
            try:
                audiofeat_batch = self.asr.feat_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue
                
            is_all_silence = True
            audio_frames: list[AudioFrameData] = []
            _need = self.batch_size * 2
            # 阻塞取满一批：feat_queue 与 output_queue 必须按批对齐，半批会让后续口型错位。
            # 退出时先停 inference、后停音频生产，保证这里能拿到帧并走完循环检查 quit_event。
            for _ in range(_need):
                audioframe:AudioFrameData = self.asr.output_queue.get()
                if audioframe.type == 0:
                    is_all_silence = False               
                audio_frames.append(audioframe)

            # 只有「本轮确实在说话」才需要口型特征；静音轮次直接走静态帧分支。
            # MuseTalk 的 Whisper 前向正是在这一步（resolve_feat_batch）才真正执行，
            # 所以待机时一次前向都不会跑。
            if not is_all_silence:
                try:
                    audiofeat_batch = self.asr.resolve_feat_batch(audiofeat_batch)
                except Exception:
                    logger.exception('resolve feat batch failed, treating as silence')
                    audiofeat_batch = None
                # 防御：特征批次不完整（flush/reconnect 时常见）不要整轮当静音，
                # 否则说话首尾会掉口型。短则用最后一帧补齐，长则截断。
                if audiofeat_batch is not None:
                    if hasattr(audiofeat_batch, 'detach'):
                        audiofeat_batch = audiofeat_batch.detach().cpu().numpy()
                    try:
                        _got = len(audiofeat_batch)
                    except TypeError:
                        _got = None
                    if _got == 0:
                        audiofeat_batch = None
                    elif _got is not None and _got < self.batch_size:
                        _arr = np.asarray(audiofeat_batch)
                        _pad = self.batch_size - _got
                        _last = _arr[-1:]
                        audiofeat_batch = np.concatenate(
                            [_arr, np.repeat(_last, _pad, axis=0)], axis=0
                        )
                        logger.warning(
                            f'[WARN] audio feat short: got {_got}, padded to {self.batch_size}'
                        )
                    elif _got is not None and _got > self.batch_size:
                        audiofeat_batch = np.asarray(audiofeat_batch)[:self.batch_size]
                        logger.warning(
                            f'[WARN] audio feat long: got {_got}, truncated to {self.batch_size}'
                        )
                if audiofeat_batch is None or len(audiofeat_batch) != self.batch_size:
                    _got = None if audiofeat_batch is None else len(audiofeat_batch)
                    logger.warning(f'[WARN] audio feat batch size mismatch: got {_got}, expected {self.batch_size}. Treating as silence.')
                    for af in audio_frames:
                        af.type = 1
                    is_all_silence = True

             # 检测状态变化
            current_speaking = not is_all_silence
            if current_speaking and not last_speaking:
                # 新一句话/固定话术开始：先清门，等第一帧说话视频真的推到播放轨
                # 再由音频轨放行，避免 4K 首帧贴回慢时“话术播完嘴才动”。
                try:
                    self.output.clear_speech_video_ready()
                except Exception:
                    pass

            if is_all_silence: #全为静音数据，只需要取fullimg，不需要推理
                audiotype = audio_frames[0].type if audio_frames else 1
                for i in range(self.batch_size):
                    idx = mirror_index(length, index)
                    self._put_res_frame((None, False, idx, audiotype))
                    index = index + 1
                # 视频批次先入队，再释放这一批音频：避免音频先播、视频后到
                self._push_audio_frames(audio_frames)
            else:
                if current_speaking and not last_speaking and self.custom_index.get(1) is not None: #从静音到说话切换,并且有自定义静态视频
                    index = 0
                t = time.perf_counter()

                try:
                    pred = self.inference_batch(index, audiofeat_batch)
                except Exception:
                    # 单批推理失败（最常见是 CUDA OOM）不能让推理线程退出，
                    # 否则画面会永久停在最后一帧；这里释放缓存并退回静态帧继续播放。
                    logger.exception('inference_batch 失败，本批退回静态帧')
                    self.__dict__.pop('_prev_frame_latent', None)
                    try:
                        import torch as _torch
                        if _torch.cuda.is_available():
                            _torch.cuda.empty_cache()
                    except Exception:
                        pass
                    for i in range(self.batch_size):
                        sidx = mirror_index(length, index)
                        self._put_res_frame((None, False, sidx, 0))
                        index = index + 1
                    self._push_audio_frames(audio_frames)
                    continue

                counttime += (time.perf_counter() - t)
                count += self.batch_size
                if count >= 100:
                    logger.info(f"------actual avg infer fps:{count/counttime:.4f}")
                    count = 0
                    counttime = 0
                for i, res_frame in enumerate(pred):
                    self._put_res_frame((res_frame, True, mirror_index(length, index), 0))
                    index = index + 1
                # 视频批次先入队，再释放这一批音频：固定话术不会“话术播完嘴才动”
                self._push_audio_frames(audio_frames)
                    
            if current_speaking != last_speaking:
                logger.info(f"inference 状态切换：{'说话' if last_speaking else '静音'} → {'说话' if current_speaking else '静音'}")
                last_speaking = current_speaking         
        logger.info('[render] inference stop session=%s thread=%s', getattr(self,'sessionid','?'), __import__('threading').current_thread().ident)

    def process_frames(self,quit_event):
        enable_transition = False  # 设置为False禁用过渡效果，True启用
        
        _last_speaking = False
        _transition_start = time.time()
        if enable_transition:
            _transition_duration = 0.1  # 过渡时间
            _last_silent_frame = None  # 静音帧缓存
            _last_speaking_frame = None  # 说话帧缓存

        self.output.start()

        _vscale = float(getattr(getattr(self, 'opt', None), 'webrtc_scale', 1.0) or 1.0)
        _native_frame_w = 0
        if 0.2 <= _vscale < 0.999:
            try:
                _native_frame_w = int(self.frame_list_cycle[0].shape[1])
            except Exception:
                _native_frame_w = 0

        while not quit_event.is_set():
            _t_wait0 = time.perf_counter()
            try:
                res_frame, current_speaking, idx, audiotype = self.res_frame_queue.get(
                    block=True, timeout=1)
            except queue.Empty:
                continue
            _wait_ms = (time.perf_counter() - _t_wait0) * 1000.0
            self._frame_wait_ms = getattr(self, '_frame_wait_ms', 0.0) + _wait_ms
            self._frame_wait_n = getattr(self, '_frame_wait_n', 0) + 1
            if _wait_ms > getattr(self, '_frame_wait_max', 0.0):
                self._frame_wait_max = _wait_ms

            if current_speaking != _last_speaking:
                logger.info(f"[{self.sessionid}] 状态切换：{'说话' if _last_speaking else '静音'} → {'说话' if current_speaking else '静音'}")
                _transition_start = time.time()
            _last_speaking = current_speaking

            if current_speaking and res_frame is not None:
                self.speaking = True
                _t_paste0 = time.perf_counter()
                try:
                    current_frame = self.paste_back_frame(res_frame, idx)
                except Exception as e:
                    logger.warning(f"paste_back_frame error: {e}")
                    current_frame = None
                _paste_ms = (time.perf_counter() - _t_paste0) * 1000.0
                self._paste_ms = getattr(self, '_paste_ms', 0.0) + _paste_ms
                self._paste_n = getattr(self, '_paste_n', 0) + 1
                if _paste_ms > getattr(self, '_paste_max', 0.0):
                    self._paste_max = _paste_ms
                if current_frame is None:
                    # 贴回失败退回静态帧，音频继续走，不让画面永久停住
                    combine_frame = self.frame_list_cycle[idx]
                elif enable_transition:
                    if time.time() - _transition_start < _transition_duration and _last_silent_frame is not None:
                        alpha = min(1.0, (time.time() - _transition_start) / _transition_duration)
                        combine_frame = cv2.addWeighted(_last_silent_frame, 1-alpha, current_frame, alpha, 0)
                    else:
                        combine_frame = current_frame
                    _last_speaking_frame = combine_frame.copy()
                else:
                    combine_frame = current_frame
            else:
                self.speaking = False
                if self.custom_index.get(audiotype) is not None: #有自定义视频
                    mirindex = mirror_index(len(self.custom_img_cycle[audiotype]), self.custom_index[audiotype])
                    target_frame = self.custom_img_cycle[audiotype][mirindex]
                    self.custom_index[audiotype] += 1
                else:
                    target_frame = self.frame_list_cycle[idx]
                if enable_transition:
                    if time.time() - _transition_start < _transition_duration and _last_speaking_frame is not None:
                        alpha = min(1.0, (time.time() - _transition_start) / _transition_duration)
                        combine_frame = cv2.addWeighted(_last_speaking_frame, 1-alpha, target_frame, alpha, 0)
                    else:
                        combine_frame = target_frame
                    _last_silent_frame = combine_frame.copy()
                else:
                    combine_frame = target_frame

            if _FRAME_WATERMARK:
                cv2.putText(combine_frame, "zl-talking", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128,128,128), 1)
            
            # 音频已由音频生产线程逐帧直推；这里只负责视频贴回与发送
            # 按形象缩放输出（4K 客户端解码/带宽不够时 0.67→1440p）。
            # 必须在入队前做：若放到发送轨 recv 里，每帧 reformat 会把发送间隔拖到 ~60ms。
            if 0.2 <= _vscale < 0.999 and _native_frame_w > 0:
                # 说话帧已在 paste_back_frame 里按目标分辨率贴回；这里只缩静态/待机帧
                # 原始宽度必须在循环外取一次：FrameStore 是滑动解码缓存，每帧访问
                # index 0 会反复翻转预取方向、清空 pending，导致每帧都等 JPEG 解码。
                _target_w = int(_native_frame_w * _vscale)
                if combine_frame.shape[1] > _target_w + 2:
                    _h, _w = combine_frame.shape[:2]
                    combine_frame = cv2.resize(
                        combine_frame,
                        (max(2, int(_w * _vscale) // 2 * 2),
                         max(2, int(_h * _vscale) // 2 * 2)),
                        interpolation=cv2.INTER_LINEAR,
                    )
            self.output.push_video_frame(combine_frame)
            if current_speaking:
                # 第一帧说话视频已进播放轨：放行这句话的音频
                try:
                    self.output.mark_speech_video_ready()
                except Exception:
                    pass
            self.record_video_data(combine_frame)

        self.output.stop()
        logger.info('[render] process_frames stop session=%s thread=%s', getattr(self,'sessionid','?'), __import__('threading').current_thread().ident) 

    def render(self,quit_event):
        import threading as _th
        logger.info('[render] start session=%s thread=%s', getattr(self, 'sessionid', '?'), _th.current_thread().ident)
        self.quit_event = quit_event
        
        self.init_customindex()
        self.tts.render(quit_event)

        # 音频生产独立线程：按 20ms/帧实时产出，不受贴回/推理速度影响。
        # 这是“音频主时钟”的关键：贴回再慢，音频轨也不会断供。
        audio_quit_event = Event()
        audio_thread = Thread(target=self.audio_producer, args=(audio_quit_event,))
        audio_thread.start()

        # 注意：infer_thread 是普通 Thread，应使用 threading.Event，而非 mp.Event
        infer_quit_event = Event()
        infer_thread = Thread(target=self.inference, args=(infer_quit_event,))
        infer_thread.start()
        
        process_quit_event = Event()
        process_thread = Thread(target=self.process_frames, args=(process_quit_event,))
        process_thread.start()

        # 音频/推理/贴回各自独立线程；这里只维持会话生命周期。
        while not quit_event.is_set():
            time.sleep(0.1)
        logger.info('[render] stop session=%s thread=%s', getattr(self,'sessionid','?'), __import__('threading').current_thread().ident)

        # 先停推理：它可能阻塞在 output_queue.get()，此时音频线程还在产出，能立即放行。
        infer_quit_event.set()
        infer_thread.join(timeout=3.0)
        if infer_thread.is_alive():
            logger.warning("inference thread did not stop within 3s")

        audio_quit_event.set()
        audio_thread.join(timeout=3.0)
        if audio_thread.is_alive():
            logger.warning("audio producer thread did not stop within 3s")

        process_quit_event.set()
        process_thread.join(timeout=3.0)
        if process_thread.is_alive():
            logger.warning("process_frames thread did not stop within 3s")

