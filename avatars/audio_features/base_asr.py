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

import time
import numpy as np

import queue
from queue import Queue
from numpy.typing import NDArray
import torch.multiprocessing as mp

from avatars.base_avatar import BaseAvatar,AudioFrameData


class BaseASR:
    def __init__(self, opt, parent:BaseAvatar = None):
        self.opt = opt
        self.parent = parent

        self.fps = opt.fps # 20 ms per frame
        self.sample_rate = 16000
        self.chunk = self.sample_rate // (opt.fps*2) # 320 samples per chunk (20ms * 16000 / 1000)
        self.queue:Queue[AudioFrameData] = Queue()
        self.output_queue:Queue[AudioFrameData] = Queue()

        self.batch_size = opt.batch_size

        self.frames: list[NDArray[np.float32]] = []
        self.stride_left_size = opt.l
        self.stride_right_size = opt.r
        #self.context_size = 10
        # 注意：这里**不能**限制容量。原为 maxsize=2，当渲染线程（生产者）塞满时会在
        # put 上阻塞，而推理线程（消费者）此时正阻塞在 output_queue.get() 上等音频帧
        # → 双方互等、整条管线卡死（实测连接后约 2 秒就断流、黑屏）。
        # 生产侧本身已被静音时钟节流（每 chunk 一个 20ms 等待），无需再用队列做背压。
        self.feat_queue = Queue()

        #self.warm_up()

    def resolve_feat_batch(self, payload):
        """把 feat_queue 取出的负载解析成「本轮的口型特征批次」。

        默认（mel 路径）负载本身就是特征批次，原样返回；
        MuseTalk 的 Whisper 路径把前向计算推迟到这里（见 whisper.py），
        让消费端在确认「本轮确实在说话」之后才付出算力 —— 待机全静音时一次都不跑。
        """
        return payload

    def flush_talk(self):
        self.queue.queue.clear()

    def put_audio_frame(self,audio_chunk:NDArray[np.float32],datainfo:dict,
                        utt_id:str='',chunk_index:int=-1,
                        data_play:NDArray[np.float32]=None): #16khz 20ms pcm
        self.queue.put(AudioFrameData(data=audio_chunk,type=0,userdata=datainfo,
                                      data_play=data_play,
                                      utt_id=utt_id,chunk_index=chunk_index))

    def _pace_frame(self):
        """按 20ms/帧的实时节拍限速。

        TTS 音频、静音帧如果被瞬间消费完，整条管线会超前产出，下游播放队列只能丢帧，
        表现就是待机画面一顿一顿、说话时偶发吞字。这里把消费速度钉在实时。
        """
        now = time.monotonic()
        next_ts = getattr(self, '_next_frame_ts', None)
        if next_ts is None or next_ts < now - 0.5:
            next_ts = now
        wait = next_ts - now
        if wait > 0:
            time.sleep(wait)
            base = next_ts
        else:
            # 落后就重置基准，**不补帧**。
            # 补帧会让生产速度略高于 50 帧/秒，而 WebRTC 音频轨固定按 20ms 消费，
            # 队列就会持续积压（现场实测 aq 每秒 +2），声音越来越滞后、满了就吞字。
            base = now
        self._next_frame_ts = base + self.chunk / self.sample_rate

    #return frame:audio pcm; type: 0-normal speak, 1-silence; eventpoint:custom event sync with audio
    def get_audio_frame(self)->AudioFrameData:        
        # 音频生产现在跑在独立线程：所有 pacing 模式都按 20ms/帧实时限速，
        # 否则会瞬间灌满队列、播放端只能丢帧/吞字。
        self._pace_frame()
        audiotype = self.parent.custom_audiotype if self.parent else 0
        try:
            # 仅当当前动作「配有固定音频」（如思考 think）时优先播放固定音频；
            # 讲解 reply 不配固定音频（由 TTS 推理驱动对口型），直接走 TTS 队列，
            # 避免原实现 custom_audiotype>1 时固定 wav 阻塞 TTS 的问题（G1/G3）。
            if self.parent and audiotype in self.parent.custom_audio_cycle:
                frame = self.parent.get_custom_audio_stream(audiotype)
                return AudioFrameData(data=frame, type=audiotype, userdata={})
            else:
                frame = self.queue.get(block=True,timeout=0.01)
                return frame
            #print(f'[INFO] get frame {frame.shape}')
        except queue.Empty:
            # 显式动作态（custom_audiotype>0）下静音帧携带对应 type，
            # 使 process_frames 静音分支展示该动作固定帧；正常/idle 回落 type=1
            t = audiotype if audiotype > 0 else 1
            return AudioFrameData(data=np.zeros(self.chunk, dtype=np.float32), type=t, userdata={})


    #return frame:audio pcm; type: 0-normal speak, 1-silence; eventpoint:custom event sync with audio
    def get_audio_out(self)->AudioFrameData: 
        return self.output_queue.get()
    
    def warm_up(self):
        for _ in range(self.stride_left_size + self.stride_right_size):
            audio_frame=self.get_audio_frame()
            self.frames.append(audio_frame.data)
            self.output_queue.put(audio_frame)
        for _ in range(self.stride_left_size):
            self.output_queue.get()

    def _push_audio_play(self, audio_frame):
        """音频主时钟：音频线程每读出一帧就直接推播放轨，不等推理/贴回。"""
        parent = self.parent
        if parent is None:
            return
        try:
            parent._push_audio_frames((audio_frame,))
        except Exception:
            # 播放轨还没挂好/正在关闭：丢这一帧也不能影响音频线程继续生产
            pass

    def run_step(self):
        pass

    def get_next_feat(self,block,timeout):        
        return self.feat_queue.get(block,timeout)

    #分割音频特征，子类调用
    def _get_sliced_feature(self, feature_array, 
                        vid_idx,  
                        audio_feat_win,  
                        feature_idx_multiplier=1.0):
        """
        Get sliced features based on a given index
        :param feature_array: 
        :param vid_idx: 视频帧在一个batch内编号
        :param audio_feat_win: 音频特征窗口大小，通常为 [左侧窗口大小, 右侧窗口大小]，单位为视频帧数
        :param feature_idx_multiplier: 用于将视频帧索引转换为特征索引的乘数，通常为 (特征提取的宽度 / 视频帧率)
        :return: 
        """
        length = feature_array.shape[0] #len(feature_array)
        selected_feature = []
        selected_idx = []
        
        center_idx = int(vid_idx * feature_idx_multiplier) 
        left = int(center_idx - audio_feat_win[0]*feature_idx_multiplier)
        right = int(center_idx + audio_feat_win[1]*feature_idx_multiplier)
        # pad_left = 0
        # pad_right = 0
        # if left < 0:
        #     pad_left = -left
        #     left = 0
        # if right > feature_array.shape[0]:
        #     pad_right = right - feature_array.shape[0]
        #     right = feature_array.shape[0]
        # auds = feature_array[left:right]
        # if pad_left > 0:
        #     auds = np.concatenate([feature_array[left]*pad_left, auds], axis=0)
        # if pad_right > 0:
        #     auds = np.concatenate([auds, feature_array[right-1]*pad_right], axis=0) # [8, 16]
        
        for idx in range(left,right):
            idx = max(0, idx)
            idx = min(length-1, idx)
            x = feature_array[idx]
            selected_feature.append(x)
            selected_idx.append(idx)
        
        # selected_feature = np.concatenate(selected_feature, axis=0)
        # selected_feature = selected_feature.reshape(-1, 256)# 20*256
        return np.asarray(selected_feature),selected_idx

    #参数定义 
    def _feature2chunks(self,feature_array,batch_size,audio_feat_win=[8,8],start=0,feature_idx_multiplier=1.0):
        """
        :param feature_array: 
        :param batch_size: batch大小
        :param audio_feat_win: 音频特征窗口大小，通常为 [左侧窗口大小, 右侧窗口大小]，单位为视频帧数
        :param start: 起始帧索引，通常为 stride_left_size/2
        :param feature_idx_multiplier: 用于将视频帧索引转换为特征索引的乘数，通常为 (特征提取的宽度 / 视频帧率)
        :return: 
        """
        feature_chunks = []
        #start += 10
        #feature_idx_multiplier = 50./fps 
        for i in range(batch_size):
            # start_idx = int(i * whisper_idx_multiplier)
            # if start_idx>=len(feature_array):
            #     break
            selected_feature,selected_idx = self._get_sliced_feature(
                feature_array=feature_array, vid_idx=i+start,
                audio_feat_win=audio_feat_win, feature_idx_multiplier=feature_idx_multiplier)
            #print(f"i:{i},selected_idx {selected_idx},feature_idx_multiplier:{feature_idx_multiplier}")
            feature_chunks.append(selected_feature)
        return feature_chunks
