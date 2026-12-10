import uuid
import time
import threading
import json
import os
import shutil
import requests
import cv2
from concurrent.futures import ThreadPoolExecutor
from utils.logger import logger
from server.video_preprocess import (
    estimate_base_memory,
    normalize_video,
    probe_video,
)
from server.avatar_params import base_frames_from_actions, resolve_avatar_params


def cleanup_stale_tmp(max_age_seconds=24 * 3600):
    """清理 data/tmp 里超过 24h 的上传/归一化残留，避免 4K 源文件长期占盘。"""
    root = os.path.abspath('./data/tmp')
    if not os.path.isdir(root):
        return
    now = time.time()
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        try:
            if now - os.path.getmtime(path) > max_age_seconds:
                os.remove(path)
                logger.info(f"清理过期临时文件: {path}")
        except OSError:
            pass


def _cleanup_temp_file(path):
    """只删除 data/tmp 下的文件；外部路径/形象目录一律不动。"""
    if not path:
        return
    try:
        root = os.path.abspath('./data/tmp')
        target = os.path.abspath(path)
        if os.path.commonpath([root, target]) == root and os.path.isfile(target):
            os.remove(target)
    except (OSError, ValueError):
        pass

class AvatarTask:
    def __init__(self, task_id, model_type, avatar_id, params, notify_url=None):
        self.task_id = task_id
        self.model_type = model_type
        self.avatar_id = avatar_id
        self.params = params
        self.status = "pending"  # pending, running, completed, failed
        self.progress = 0
        self.error_msg = ""
        self.notify_url = notify_url
        self.start_time = time.time()
        self.end_time = None

    def to_dict(self):
        return {
            "task_id": self.task_id,
            "model_type": self.model_type,
            "avatar_id": self.avatar_id,
            "status": self.status,
            "progress": self.progress,
            "error_msg": self.error_msg,
            "notify_url": self.notify_url,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": (self.end_time or time.time()) - self.start_time,
            "effective_params": self.params.get('effective_params'),
            "source_info": self.params.get('source_info'),
        }

class TaskManager:
    def __init__(self, max_workers=1):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.tasks = {}
        self.lock = threading.Lock()

    def add_task(self, model_type, avatar_id, params, task_id=None, notify_url=None):
        if task_id is None:
            task_id = str(uuid.uuid4())

        cleanup_stale_tmp()
        task = AvatarTask(task_id, model_type, avatar_id, params, notify_url)
        with self.lock:
            self.tasks[task_id] = task

        self._notify(task)
        self.executor.submit(self._run_task, task_id)
        return task_id

    def get_task(self, task_id):
        with self.lock:
            return self.tasks.get(task_id)

    def delete_task(self, task_id):
        with self.lock:
            task = self.tasks.get(task_id)
            if not task:
                return False, "Task not found"

            if task.status != "pending":
                return False, f"Task is in {task.status} state, cannot delete"

            del self.tasks[task_id]
            return True, "Task deleted"

    def list_tasks(self):
        with self.lock:
            return sorted([task.to_dict() for task in self.tasks.values()], key=lambda x: x['start_time'], reverse=True)

    def _run_task(self, task_id):
        task = self.get_task(task_id)
        if not task:
            return

        task.status = "running"
        self._notify(task)
        logger.info(f"Starting task {task_id} for model {task.model_type}, avatar {task.avatar_id}")

        source_video = task.params.get('video_path')
        temp_paths = set()
        try:
            def progress_callback(p):
                task.progress = p

            save_path = task.params.get('save_path', './data/avatars')
            # 编辑模式：skip_base 且基座已存在时跳过基座重新生成，只重生成动作帧 + 讲解形象
            skip_base = bool(task.params.get('skip_base', False))
            base_exists = os.path.isdir(os.path.join(save_path, task.avatar_id, 'full_imgs'))

            # ── 单目录方案：基座推理源来源判定 ──
            # 讲解(reply)片段存在时，基座推理源（full_imgs/face_imgs/coords）直接由讲解片段生成，
            # 不再生成 {avatar_id}_reply 子形象，保证「一个形象 = 一个目录」；
            # 无讲解片段时基座推理源 = 整套视频（与原逻辑一致）。
            actions_param = task.params.get('actions')
            if isinstance(actions_param, str):
                actions_param = json.loads(actions_param)
            avatar_name = task.params.get('name')
            has_reply = task.model_type in ("wav2lip", "wav2lip_384", "wav2lip_96") and isinstance(actions_param, dict) and bool(actions_param.get('reply'))
            desired_base_source = 'reply' if has_reply else 'full'
            reply_seg = actions_param.get('reply') if has_reply else None

            # 编辑模式：读取历史 avatar.json 的 base_source/reply_seg + 工作分辨率
            stored_base_source = None
            stored_reply_seg = None
            stored_work_width = 0
            stored_work_height = 0
            _meta = None
            meta_file_base = os.path.join(save_path, task.avatar_id, 'avatar.json')
            if os.path.exists(meta_file_base):
                try:
                    with open(meta_file_base, 'r', encoding='utf-8') as f:
                        _meta = json.load(f)
                    stored_base_source = _meta.get('base_source')
                    stored_reply_seg = _meta.get('reply_seg')
                    stored_work_width = int(_meta.get('work_width') or 0)
                    stored_work_height = int(_meta.get('work_height') or 0)
                except Exception:
                    pass
            base_stale = (not skip_base) or (stored_base_source != desired_base_source) or (
                has_reply and (not stored_reply_seg or stored_reply_seg != reply_seg))

            # 源视频探测 + 有效参数（正常由路由层算好；任务被直接调用时兜底）
            info = probe_video(source_video)
            effective = task.params.get('effective_params')
            if not effective:
                effective = resolve_avatar_params(
                    task.model_type, info, task.params, auto_params=True, existing=_meta
                )
                task.params['effective_params'] = effective
                task.params['source_info'] = info.to_dict()
            target_width = int(effective.get('work_width') or 0)
            target_height = int(effective.get('work_height') or 0)

            if task.model_type == "musetalk":
                need_base = not (skip_base and base_exists)
            elif task.model_type in ("wav2lip", "wav2lip_384", "wav2lip_96"):
                need_base = base_stale
            else:
                raise ValueError(f"Unsupported model type: {task.model_type}")

            # 只跳过基座时才沿用旧分辨率；基座要重建时必须用本次 effective 的工作尺寸
            if (not need_base) and stored_work_width and stored_work_height:
                target_width, target_height = stored_work_width, stored_work_height

            if need_base:
                max_mem_gb = float(os.environ.get('AVATAR_MAX_BASE_MEMORY_GB', '3'))
                frames = base_frames_from_actions(info, actions_param)
                mem = estimate_base_memory(frames, target_width, target_height,
                                           face_side=effective.get('img_size'))
                if max_mem_gb > 0 and mem > max_mem_gb * 1024 ** 3:
                    raise ValueError(
                        f"预计基座/动作帧常驻内存约 {mem / 1024 ** 3:.1f}GB，超过限制 {max_mem_gb:.1f}GB；"
                        f"请缩短视频或讲解片段，或把工作分辨率改为 1080p（当前 {effective.get('work_resolution')}）"
                    )

            # 归一化：基座和动作使用同一分辨率/帧率；有讲解片段时只处理该片段
            base_input = source_video
            if need_base:
                temp_dir = os.path.abspath('./data/tmp')
                os.makedirs(temp_dir, exist_ok=True)
                normalized_path = os.path.join(temp_dir, f"{task.task_id}_norm.mp4")
                max_long_side = int(effective.get('max_long_side') or 0)
                keep_original = bool(effective.get('keep_original'))
                if has_reply:
                    start = float(reply_seg['start'])
                    end = float(reply_seg['end'])
                    base_input = normalize_video(
                        source_video, normalized_path,
                        max_long_side=max_long_side, keep_original=keep_original,
                        start=start, duration=max(end - start, 0.1),
                    )
                    logger.info(f"Task {task_id}: 讲解片段归一化 [{start:.2f}s~{end:.2f}s] → {base_input}")
                else:
                    base_input = normalize_video(
                        source_video, normalized_path,
                        max_long_side=max_long_side, keep_original=keep_original,
                    )
                    logger.info(f"Task {task_id}: 源视频归一化 → {base_input}")
                if base_input != source_video:
                    temp_paths.add(base_input)
                task.progress = 10

            if task.model_type == "musetalk":
                from avatars.musetalk.genavatar import generate_avatar
                if not need_base:
                    logger.info(f"Task {task_id}: skip_base 且基座已存在，跳过基座生成（编辑模式）")
                    task.progress = 20
                else:
                    def base_progress(p):
                        task.progress = int(p * 0.7)

                    generate_avatar(
                        video_path=base_input,
                        avatar_id=task.avatar_id,
                        save_path=save_path,
                        bbox_shift=task.params.get('bbox_shift', 0),
                        extra_margin=task.params.get('extra_margin', 10),
                        parsing_mode=task.params.get('parsing_mode', 'jaw'),
                        version=task.params.get('version', 'v15'),
                        progress_callback=base_progress
                    )
            elif task.model_type in ("wav2lip", "wav2lip_384", "wav2lip_96"):
                from avatars.wav2lip.genavatar import generate_avatar
                if not need_base:
                    logger.info(f"Task {task_id}: skip_base 且基座推理源未变化，跳过基座生成（编辑模式）")
                    task.progress = 20
                else:
                    def base_progress(p):
                        task.progress = int(p * 0.7)  # 0 -> 70，动作帧阶段(85~100)留出空间

                    generate_avatar(
                        video_path=base_input,
                        avatar_id=task.avatar_id,
                        save_path=save_path,
                        img_size=task.params.get('img_size', 256),
                        pads=task.params.get('pads', [0, 10, 0, 0]),
                        nosmooth=task.params.get('nosmooth', False),
                        face_det_batch_size=task.params.get('face_det_batch_size', 4),
                        progress_callback=base_progress
                    )
                    logger.info(f"Task {task_id}: 基座推理源={'讲解片段' if has_reply else '整套视频'}")
            else:
                raise ValueError(f"Unsupported model type: {task.model_type}")

            # ── 清理遗留讲解子形象（单目录方案下不再生成，删除旧版本残留目录）──
            legacy_reply_dir = os.path.join(save_path, f"{task.avatar_id}_reply")
            if os.path.isdir(legacy_reply_dir):
                shutil.rmtree(legacy_reply_dir, ignore_errors=True)
                logger.info(f"Task {task_id}: 清理遗留讲解子形象 {task.avatar_id}_reply")

            # ── 动作编排：基座生成完成后，按标记片段生成形象动作 + 元信息 ──
            if actions_param:
                from server.action_builder import build_avatar_actions

                def actions_progress(p):
                    task.progress = p
                build_avatar_actions(
                    avatar_id=task.avatar_id,
                    video_path=source_video,
                    actions=actions_param,
                    save_path=save_path,
                    progress_callback=actions_progress,
                    target_width=target_width,
                    target_height=target_height,
                )

            if avatar_name is not None:
                from server.action_builder import build_avatar_meta
                build_avatar_meta(
                    avatar_id=task.avatar_id,
                    name=avatar_name,
                    model=task.model_type,
                    actions=actions_param or {},
                    save_path=save_path,
                    base_source=desired_base_source,
                    reply_seg=reply_seg,
                    work_width=target_width,
                    work_height=target_height,
                    source_info=task.params.get('source_info') or info.to_dict(),
                    effective_params=effective,
                )

            task.status = "completed"
            task.progress = 100
            self._notify(task)
            logger.info(f"Task {task_id} completed successfully")
        except Exception as e:
            task.status = "failed"
            task.error_msg = str(e)
            self._notify(task)
            logger.error(f"Task {task_id} failed: {e}")
        finally:
            task.end_time = time.time()
            for path in temp_paths:
                _cleanup_temp_file(path)
            # 上传临时源视频在任务结束后清理；data/avatars 下的本地路径不动
            _cleanup_temp_file(source_video)

    def _notify(self, task):
        if not task.notify_url:
            return

        try:
            payload = task.to_dict()
            logger.info(f"Sending notification for task {task.task_id} to {task.notify_url}")
            requests.post(task.notify_url, json=payload, timeout=5)
        except Exception as e:
            logger.error(f"Failed to send notification for task {task.task_id}: {e}")

task_manager = TaskManager()
