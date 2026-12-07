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
#  Mel 频谱音频特征提取 — 用于 Wav2Lip
#  迁移自 lipasr.py
#

import os
import time
import torch
import numpy as np

import queue
from queue import Queue

from avatars.audio_features.base_asr import BaseASR
from avatars.wav2lip import audio
from utils.logger import logger

class MelASR(BaseASR):

    def run_step(self):
        ############################################## extract audio feature ##############################################
        # get a frame of audio
        for _ in range(self.batch_size*2):
            audioframe = self.get_audio_frame()
            self.frames.append(audioframe.data)
            # put to output
            self.output_queue.put(audioframe)
        # context not enough, do not run network.
        if len(self.frames) <= self.stride_left_size + self.stride_right_size:
            return
        
        inputs = np.concatenate(self.frames) # [N * chunk]
        mel = audio.melspectrogram(inputs)
        #print(mel.shape[0],mel.shape,len(mel[0]),len(self.frames))
        # cut off stride
        left = max(0, self.stride_left_size*80/50)
        right = min(len(mel[0]), len(mel[0]) - self.stride_right_size*80/50)
        mel_idx_multiplier = 80./self.fps # 80 is the hop length of mel spectrogram, so that each 40ms corresponds to 3.2 mel frames. (80/25=3.2)
        mel_step_size = 16
        i = 0
        mel_chunks = []
        while i < (len(self.frames)-self.stride_left_size-self.stride_right_size)/2:
            start_idx = int(left + i * mel_idx_multiplier)
            #print(start_idx)
            if start_idx + mel_step_size > len(mel[0]):
                mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
            else:
                mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
            i += 1
        self.feat_queue.put(mel_chunks)
        
        # discard the old part to save memory
        self.frames = self.frames[-(self.stride_left_size + self.stride_right_size):]


class MelASR384(MelASR):
    """官方 `_wav2lip384/inference.py` 的 mel 预处理。

    与 256 版 `MelASR` 的差异（官方 384 权重按这个训练/推理）：
    - mel 乘 `mel_scaling_factor`（官方硬编码 1.25，增大张口幅度；现场默认 1.0，可按形象调）；
    - mel chunk 以当前帧为中心取 T=5 窗口（官方 `(i-(T-1)//2)*80/fps`），
      比 256 的 l/r 上下文窗口提前 2 帧，避免 384 口型整体慢半拍。
    """

    def __init__(self, opt, parent=None):
        super().__init__(opt, parent)
        # 优先级：能力中心 launch（app.py 挂到 opt）> env > 默认。
        # 官方 1.25 会明显放大张口幅度；现场 4K 形象反馈“张得过大”，默认降到 1.0。
        raw = getattr(opt, 'wav2lip384_mel_scale', None)
        if raw is None or (isinstance(raw, (int, float)) and float(raw) <= 0):
            raw = os.environ.get("ZL_WAV2LIP384_MEL_SCALE", "1.0")
        try:
            self.mel_scaling_factor = float(raw)
        except (TypeError, ValueError):
            self.mel_scaling_factor = 1.0
        if self.mel_scaling_factor <= 0:
            self.mel_scaling_factor = 1.0
        logger.info("[wav2lip_384] mel_scaling_factor=%.3f", self.mel_scaling_factor)

    def run_step(self):
        for _ in range(self.batch_size * 2):
            audioframe = self.get_audio_frame()
            self.frames.append(audioframe.data)
            self.output_queue.put(audioframe)

        if len(self.frames) <= self.stride_left_size + self.stride_right_size:
            return

        inputs = np.concatenate(self.frames)
        mel = audio.melspectrogram(inputs) * self.mel_scaling_factor
        # 官方 T=5 居中窗口：相对当前视频帧左移 2 帧。
        # buffer 里新批第一帧前面有 stride_left_size 个 20ms 音频帧
        # （= stride_left_size/2 个视频帧），所以 chunk 起点 = (l/2 - 2) 帧。
        left = max(0.0, (self.stride_left_size / 2.0 - 2.0) * 80.0 / self.fps)
        mel_idx_multiplier = 80.0 / self.fps
        mel_step_size = 16
        mel_chunks = []
        i = 0
        while i < (len(self.frames) - self.stride_left_size - self.stride_right_size) / 2:
            start_idx = int(left + i * mel_idx_multiplier)
            if start_idx + mel_step_size > len(mel[0]):
                mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
            else:
                mel_chunks.append(mel[:, start_idx:start_idx + mel_step_size])
            i += 1
        self.feat_queue.put(mel_chunks)
        self.frames = self.frames[-(self.stride_left_size + self.stride_right_size):]
