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
#  Wav2Lip 数字人 — 迁移自 lipreal.py + lipasr.py
#

import math
import torch
import numpy as np

import os
import time
import cv2
import glob
import pickle
import copy
import json

import queue
from queue import Queue
from threading import Thread, Event
import torch.multiprocessing as mp

from avatars.audio_features.mel import MelASR
import asyncio
from av import AudioFrame, VideoFrame
from avatars.wav2lip.models import Wav2Lip
from avatars.base_avatar import BaseAvatar

from tqdm import tqdm
from utils.logger import logger
from utils.image import read_imgs, mirror_index
from utils.device import initialize_device
from registry import register

device = initialize_device()
logger.info('Using {} for inference.'.format(device))

def _load(checkpoint_path):
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path,
                                map_location=lambda storage, loc: storage)
    return checkpoint

def load_model(path):
    model = Wav2Lip()
    logger.info("Load checkpoint from: {}".format(path))
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)

    model = model.to(device)
    return model.eval()


class ONNXWav2LipWrapper:
    """ONNX 模型包装器，提供与 PyTorch 模型相同的接口"""
    def __init__(self, onnx_path):
        import onnxruntime as ort
        self.onnx_path = onnx_path
        logger.info(f"Loading ONNX model from: {onnx_path}")
        
        # 配置 ONNX Runtime — 自动适配 NVIDIA CUDA / 沐曦 MACA / CPU
        from utils.device import get_onnx_providers
        providers = get_onnx_providers()
        logger.info(f"ONNX Runtime available providers: {ort.get_available_providers()}")
        logger.info(f"Trying to use providers: {providers}")
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        
        # 获取实际使用的 provider
        actual_providers = self.session.get_providers()
        logger.info(f"ONNX model actually using providers: {actual_providers}")
        
        # 获取输入输出信息
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        logger.info(f"ONNX model inputs: {self.input_names}")
        logger.info(f"ONNX model outputs: {self.output_names}")
    
    def __call__(self, audio_sequences, face_sequences):
        """推理接口，兼容 PyTorch 模型调用方式"""
        import numpy as np
        
        # 将 torch.Tensor 转换为 numpy
        if isinstance(audio_sequences, torch.Tensor):
            audio_np = audio_sequences.cpu().numpy()
        else:
            audio_np = audio_sequences
            
        if isinstance(face_sequences, torch.Tensor):
            face_np = face_sequences.cpu().numpy()
        else:
            face_np = face_sequences
        
        # 运行推理
        outputs = self.session.run(
            None,
            {
                self.input_names[0]: audio_np,
                self.input_names[1]: face_np
            }
        )
        
        # 将输出转换回 torch.Tensor
        # 输出保持 CPU：调用方马上会 pred.cpu().numpy()，再拷回 GPU 纯属浪费。
        return torch.from_numpy(outputs[0])

    def model_batch(self):
        """静态 batch ONNX 模型的固定 batch；dynamic/非静态返回 None。"""
        try:
            shape = self.session.get_inputs()[1].shape  # face: [B,6,384,384]
            return int(shape[0]) if isinstance(shape[0], int) else None
        except Exception:
            return None
    
    def eval(self):
        """兼容接口，ONNX 模型不需要 eval 模式"""
        return self
    
    def to(self, device):
        """兼容接口，ONNX 模型在 session 创建时已确定设备"""
        return self


def load_onnx_model(onnx_path):
    """加载 ONNX 格式的 Wav2Lip 模型"""
    return ONNXWav2LipWrapper(onnx_path)

def load_avatar(avatar_id):
    avatar_path = f"./data/avatars/{avatar_id}"
    full_imgs_path = f"{avatar_path}/full_imgs" 
    face_imgs_path = f"{avatar_path}/face_imgs" 

    # 4K 形象用 384 人脸：face_imgs_384 存在且 avatar.json 指定 wav2lip_384 时优先
    _using_384 = False
    try:
        with open(os.path.join(avatar_path, "avatar.json"), "r", encoding="utf-8") as f:
            _meta = json.load(f) or {}
        _face_384 = os.path.join(avatar_path, "face_imgs_384")
        if _meta.get("model") == "wav2lip_384" and os.path.isdir(_face_384):
            face_imgs_path = _face_384
            _using_384 = True
    except Exception:
        pass

    # 4K 全帧序列不能常驻内存：按需解码 + 小缓存（见 server/avatar_frames.py）
    from server.avatar_frames import coords_path_for, open_frame_store

    coords_path = coords_path_for(avatar_path)
    if _using_384:
        # 官方 384 的 face_imgs_384 是 pads=0 的 tight crop，贴回也必须用同一套
        # tight 坐标；否则模型输出会被拉伸/错位到旧的 256 padded 框里。
        coords_384 = os.path.join(avatar_path, "coords_384.pkl")
        if os.path.exists(coords_384):
            coords_path = coords_384
        else:
            logger.warning(
                "[wav2lip_384] 缺少 coords_384.pkl，回退 coords.pkl；"
                "tight face_imgs_384 会被拉伸到 padded 256 bbox，嘴型会变形"
            )
    with open(coords_path, 'rb') as f:
        coord_list_cycle = pickle.load(f)
    _meta = locals().get('_meta') or {}
    _ep = _meta.get('effective_params') or {}
    logger.info(
        "[avatar] %s model=%s pads=%s coords_pad=%s face_dir=%s coords0=%s",
        avatar_id, _meta.get('model'), _ep.get('pads'), _ep.get('coords_pad'),
        os.path.basename(face_imgs_path), coord_list_cycle[0] if coord_list_cycle else None,
    )
    input_img_list = glob.glob(os.path.join(full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
    input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    frame_list_cycle = open_frame_store(avatar_path, name=f"full:{avatar_id}")
    input_face_list = glob.glob(os.path.join(face_imgs_path, '*.[jpJP][pnPN]*[gG]'))
    input_face_list = sorted(input_face_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    face_list_cycle = read_imgs(input_face_list)

    return frame_list_cycle,face_list_cycle,coord_list_cycle

@torch.no_grad()
def warm_up(batch_size,model,modelres):
    # 预热函数
    logger.info('warmup model...')
    img_batch = torch.ones(batch_size, 6, modelres, modelres).to(device)
    mel_batch = torch.ones(batch_size, 1, 80, 16).to(device)
    model(mel_batch, img_batch)

@register("avatar", "wav2lip")
class LipReal(BaseAvatar):
    @torch.no_grad()
    def __init__(self, opt, model, avatar):
        super().__init__(opt)

        #self.fps = opt.fps # 20 ms per frame
        
        # self.batch_size = opt.batch_size
        # self.idx = 0
        # self.res_frame_queue = Queue(self.batch_size*2)
        self.model = model

        self.frame_list_cycle,self.face_list_cycle,self.coord_list_cycle = avatar

        # ── 讲解独立形象（旧版兼容，仅历史两目录形象触发）────────────
        # 历史版本（形象工作台早期）会把讲解片段单独生成一个形象（{avatar_id}_reply），
        # 并写入基座 avatar.json 的 reply_avatar_id 字段。若存在，则将推理数据源
        # 整体替换为讲解形象，使任何 TTS 说话都在「讲解片段」的姿态/背景上推理对口型。
        # 新版单目录方案创建的形象不再写入 reply_avatar_id（基座推理源已直接由讲解片段
        # 生成），因此不会触发本逻辑；此处仅保证旧形象（如 wav2lip256_avatar7_action）
        # 不回归「说话混用整套视频帧」的行为。
        self.reply_avatar = None
        reply_avatar_id = None
        meta_file = os.path.join('data', 'avatars', opt.avatar_id, 'avatar.json')
        try:
            if os.path.exists(meta_file):
                with open(meta_file, 'r', encoding='utf-8') as f:
                    reply_avatar_id = json.load(f).get('reply_avatar_id')
        except Exception as e:
            logger.warning(f"[wav2lip] 读取 {meta_file} 失败: {e}")
        if reply_avatar_id:
            if os.path.isdir(os.path.join('data', 'avatars', reply_avatar_id)):
                try:
                    self.reply_avatar = load_avatar(reply_avatar_id)
                    self.frame_list_cycle, self.face_list_cycle, self.coord_list_cycle = self.reply_avatar
                    logger.info(f"[wav2lip] 形象 {opt.avatar_id} 加载讲解形象 {reply_avatar_id}，说话自动进讲解")
                except Exception as e:
                    logger.error(f"[wav2lip] 加载讲解形象 {reply_avatar_id} 失败，回退基座推理: {e}")

        self.asr = MelASR(opt,self)
        self.asr.warm_up()
    
    @torch.no_grad()
    def inference_batch(self, index, audiofeat_batch):
        # 这里的 index 是针对当前 avatar 的索引
        # 返回一个 batch 的推理结果，batch 大小由 self.batch_size 决定
        length = len(self.face_list_cycle)
        img_batch = []
        for i in range(self.batch_size):
            idx = mirror_index(length, index + i)
            face = self.face_list_cycle[idx]
            img_batch.append(face)
        img_batch, audiofeat_batch = np.asarray(img_batch), np.asarray(audiofeat_batch)

        img_masked = img_batch.copy()
        img_masked[:, face.shape[0]//2:] = 0

        img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
        audiofeat_batch = np.reshape(audiofeat_batch, [len(audiofeat_batch), audiofeat_batch.shape[1], audiofeat_batch.shape[2], 1])
        
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2)))
        audiofeat_batch = torch.FloatTensor(np.transpose(audiofeat_batch, (0, 3, 1, 2)))
        # ONNX/MACA provider 需要 CPU numpy 输入；先 .to(device) 再在包装层拷回 CPU
        # 会多两次显存拷贝和同步，实测会把说话帧率从可用水平拖到 10fps 左右。
        if not isinstance(self.model, ONNXWav2LipWrapper):
            img_batch = img_batch.to(device)
            audiofeat_batch = audiofeat_batch.to(device)

        with torch.no_grad():
            pred = self.model(audiofeat_batch, img_batch)
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
        return pred

    def _avatar_mask_mode(self):
        """形象级 mask 模式：avatar.json effective_params.wav2lip_mask；缺省走全局。"""
        if hasattr(self, "_avatar_mask_mode_cached"):
            return self._avatar_mask_mode_cached
        mode = None
        try:
            avatar_id = getattr(getattr(self, "opt", None), "avatar_id", "")
            path = os.path.join("data", "avatars", avatar_id, "avatar.json")
            with open(path, "r", encoding="utf-8") as f:
                meta = json.load(f) or {}
            mode = (meta.get("effective_params") or {}).get("wav2lip_mask")
        except Exception:
            mode = None
        self._avatar_mask_mode_cached = mode
        return mode

    def _mask_blender_for(self, face_size):
        from avatars.face_mask import MaskBlender, enabled_for

        mode = self._avatar_mask_mode()
        if not enabled_for(face_size, mode=mode):
            return None
        if int(face_size or 0) <= 256:
            logger.warning(
                "[wav2lip] WARNING mask blender enabled for small face_size=%d mode=%s avatar=%s "
                "（官方 256 为硬贴回，如非刻意 A/B 请检查 ZL_WAV2LIP_MASK 与 avatar.json.wav2lip_mask）",
                face_size, mode or "auto", getattr(getattr(self, "opt", None), "avatar_id", "?"),
            )
        blender = getattr(self, "_mask_blender", None)
        if blender is None:
            blender = MaskBlender(mode=mode)
            self._mask_blender = blender
            logger.info(
                "[wav2lip] face mask blender mode=%s face_size=%d avatar=%s",
                mode or "auto", face_size, getattr(getattr(self, "opt", None), "avatar_id", "?"),
            )
        return blender

    def _dump_debug_frames(self, combine_frame, pred_frame, res_frame, idx):
        """临时调试：ZL_WAV2LIP_DUMP_DIR 存在时落盘前 N 帧，验证嘴型/唇线。"""
        dump_dir = os.environ.get("ZL_WAV2LIP_DUMP_DIR")
        if not dump_dir:
            return
        try:
            limit = int(os.environ.get("ZL_WAV2LIP_DUMP_N", "5") or 5)
        except (TypeError, ValueError):
            limit = 5
        done = getattr(self, "_debug_dump_count", 0)
        if done >= limit:
            return
        try:
            os.makedirs(dump_dir, exist_ok=True)
            cv2.imwrite(os.path.join(dump_dir, f"frame_{idx:06d}_combine.png"), combine_frame)
            cv2.imwrite(os.path.join(dump_dir, f"frame_{idx:06d}_pred.png"), pred_frame)
            cv2.imwrite(os.path.join(dump_dir, f"frame_{idx:06d}_res.png"), res_frame)
            if len(self.face_list_cycle) > idx:
                cv2.imwrite(os.path.join(dump_dir, f"frame_{idx:06d}_face.png"),
                            self.face_list_cycle[idx])
            self._debug_dump_count = done + 1
            logger.info("[wav2lip] debug dump frame=%d count=%d dir=%s",
                        idx, done + 1, dump_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[wav2lip] debug dump failed: %s", exc)

    def paste_back_frame(self,pred_frame,idx:int):
        _t0 = time.perf_counter()
        bbox = self.coord_list_cycle[idx]
        # 4K 降档输出：源帧和 bbox 先缩放到目标分辨率，贴回/混合也在目标分辨率做；
        # 不要贴完 4K 再整帧 resize（pblend 4K bbox 约 23ms，1440p 约 10ms）。
        _vscale = float(getattr(getattr(self, 'opt', None), 'webrtc_scale', 1.0) or 1.0)
        if 0.2 <= _vscale < 0.999:
            _src = self.frame_list_cycle[idx]
            _sh, _sw = _src.shape[:2]
            _tw = max(2, int(_sw * _vscale) // 2 * 2)
            _th = max(2, int(_sh * _vscale) // 2 * 2)
            combine_frame = cv2.resize(_src, (_tw, _th), interpolation=cv2.INTER_LINEAR)
            bbox = tuple(int(v * _vscale) for v in bbox)
        else:
            combine_frame = self.frame_list_cycle[idx].copy()
        _t1 = time.perf_counter()
        y1, y2, x1, x2 = bbox
        # 256/384 一律线性插值贴回，与官方 LiveTalking 的 cv2.resize 默认行为一致
        # （256 用 LANCZOS4 时各向异性缩放会产生振铃/过冲，嘴唇易发糊）
        face_size = self.face_list_cycle[0].shape[0] if len(self.face_list_cycle) else 0
        res_frame = cv2.resize(pred_frame.astype(np.uint8),(x2-x1,y2-y1),
                               interpolation=cv2.INTER_LINEAR)
        _t2 = time.perf_counter()

        # 384 人脸：官方 FaceStabilizer 的快速混合；掩码外保留 4K 原帧
        blender = self._mask_blender_for(face_size)
        if blender is not None:
            try:
                if face_size >= 384 and hasattr(blender, 'blend_384'):
                    comp = blender.blend_384(pred_frame, res_frame, combine_frame[y1:y2, x1:x2])
                else:
                    comp = blender.blend(res_frame, combine_frame[y1:y2, x1:x2])
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[wav2lip] mask blend fallback: {exc}")
                comp = None
            if comp is not None:
                combine_frame[y1:y2, x1:x2] = comp
                _t3 = time.perf_counter()
                self._paste_store_ms = getattr(self, '_paste_store_ms', 0.0) + (_t1 - _t0) * 1000.0
                self._paste_resize_ms = getattr(self, '_paste_resize_ms', 0.0) + (_t2 - _t1) * 1000.0
                self._paste_blend_ms = getattr(self, '_paste_blend_ms', 0.0) + (_t3 - _t2) * 1000.0
                self._paste_parts_n = getattr(self, '_paste_parts_n', 0) + 1
                self._dump_debug_frames(combine_frame, pred_frame, res_frame, idx)
                return combine_frame

        combine_frame[y1:y2, x1:x2] = res_frame
        _t3 = time.perf_counter()
        self._paste_store_ms = getattr(self, '_paste_store_ms', 0.0) + (_t1 - _t0) * 1000.0
        self._paste_resize_ms = getattr(self, '_paste_resize_ms', 0.0) + (_t2 - _t1) * 1000.0
        self._paste_blend_ms = getattr(self, '_paste_blend_ms', 0.0) + (_t3 - _t2) * 1000.0
        self._paste_parts_n = getattr(self, '_paste_parts_n', 0) + 1
        self._dump_debug_frames(combine_frame, pred_frame, res_frame, idx)
        return combine_frame