# -*- coding: utf-8 -*-
"""形象帧按需解码存储。

4K 形象的全帧序列常驻内存约 21GB，48GB 机器上会直接 OOM。这里把运行时帧
落盘成 JPEG 序列，再用一个小容量 LRU + 预取线程按需解码：

- 内存与视频时长无关（只保留 ZL_AVATAR_FRAME_BUFFER 帧）；
- 解码在后台线程完成，渲染线程只取缓存；
- 缓存未命中时短暂等待，超时重复上一帧，不阻塞编码/发送。
"""

import atexit
import glob
import json
import os
import shutil
import threading
import time
import weakref
from collections import OrderedDict, deque

import cv2
import numpy as np

from utils.logger import logger

FRAME_STORE_ENABLED = os.environ.get("ZL_AVATAR_FRAME_STORE", "1").strip().lower() not in (
    "0", "false", "off", "no",
)
FRAME_CACHE_DEFAULT = int(os.environ.get("ZL_AVATAR_FRAME_BUFFER", "60"))
FRAME_WORKERS_DEFAULT = int(os.environ.get("ZL_AVATAR_FRAME_WORKERS", "4"))
FRAME_WAIT_SECONDS = float(os.environ.get("ZL_AVATAR_FRAME_WAIT", "0.1"))
JPEG_QUALITY = int(os.environ.get("ZL_AVATAR_JPEG_QUALITY", "96"))
RT_DIR_NAME = "full_imgs_rt"

_STORES = weakref.WeakSet()


def _close_all_stores():
    for store in list(_STORES):
        try:
            store.close()
        except Exception:
            pass


atexit.register(_close_all_stores)


def _frame_paths(directory):
    paths = glob.glob(os.path.join(directory, "*.[jpJP][pnPN]*[gG]"))
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def _source_stamp(paths):
    if not paths:
        return {"count": 0, "last_mtime": 0.0, "last_size": 0}
    last = paths[-1]
    try:
        st = os.stat(last)
    except OSError:
        return {"count": len(paths), "last_mtime": 0.0, "last_size": 0}
    return {"count": len(paths), "last_mtime": round(st.st_mtime, 3), "last_size": st.st_size}


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _target_size(width, height, long_side):
    if not long_side or max(width, height) <= long_side:
        return width, height
    scale = long_side / float(max(width, height))
    return max(2, int(round(width * scale)) // 2 * 2), max(2, int(round(height * scale)) // 2 * 2)


def ensure_jpeg_sequence(src_dir, dst_dir, meta_path, long_side=0,
                         quality=JPEG_QUALITY, progress=None):
    """把图片序列转成 JPEG 运行时序列；幂等，已是最新则直接返回。

    转换写临时目录再整体替换，进程中途被杀不会留下半套帧。
    """
    src = _frame_paths(src_dir)
    if not src:
        raise FileNotFoundError(f"帧目录为空: {src_dir}")

    stamp = _source_stamp(src)
    meta = _read_json(meta_path) or {}
    first = cv2.imread(src[0], cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"无法读取首帧: {src[0]}")
    height, width = first.shape[:2]
    out_w, out_h = _target_size(width, height, long_side)
    del first

    if (meta.get("source_count") == stamp["count"]
            and meta.get("source_last_mtime") == stamp["last_mtime"]
            and meta.get("source_last_size") == stamp["last_size"]
            and int(meta.get("quality") or 0) == int(quality)
            and (meta.get("width"), meta.get("height")) == (out_w, out_h)
            and os.path.isdir(dst_dir)
            and len(_frame_paths(dst_dir)) == stamp["count"]):
        return dst_dir

    tmp_dir = f"{dst_dir}.tmp-{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    quality_params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    started = time.time()
    try:
        for i, path in enumerate(src):
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"无法读取帧: {path}")
            if (out_w, out_h) != (width, height):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            out_path = os.path.join(tmp_dir, f"{i:08d}.jpg")
            if not cv2.imwrite(out_path, frame, quality_params):
                raise RuntimeError(f"写入失败: {out_path}")
            if progress and (i + 1) % 100 == 0:
                progress(i + 1, len(src))
            if (i + 1) % 200 == 0:
                logger.info("形象帧转换 %s: %d/%d（%.0fs）",
                            os.path.basename(dst_dir), i + 1, len(src), time.time() - started)
        shutil.rmtree(dst_dir, ignore_errors=True)
        os.replace(tmp_dir, dst_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    meta = {
        "source_count": stamp["count"],
        "source_last_mtime": stamp["last_mtime"],
        "source_last_size": stamp["last_size"],
        "width": out_w,
        "height": out_h,
        "source_width": width,
        "source_height": height,
        "quality": int(quality),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info("形象帧转换完成 %s: %dx%d, %d 帧, %.0fs",
                os.path.basename(dst_dir), out_w, out_h, len(src), time.time() - started)
    return dst_dir


def ensure_runtime_frames(avatar_path, long_side=0, progress=None):
    """形象基座的运行时 JPEG 序列（full_imgs -> full_imgs_rt）。

    long_side=0 保留原生分辨率；非 0 时同步生成缩放后的 coords_rt.pkl。
    """
    src_dir = os.path.join(avatar_path, "full_imgs")
    dst_dir = os.path.join(avatar_path, RT_DIR_NAME)
    meta_path = os.path.join(dst_dir, "store.json")
    dst_dir = ensure_jpeg_sequence(src_dir, dst_dir, meta_path,
                                   long_side=long_side, progress=progress)

    meta = _read_json(meta_path) or {}
    coords_path = os.path.join(avatar_path, "coords.pkl")
    coords_rt = os.path.join(avatar_path, "coords_rt.pkl")
    if (meta.get("width") and meta.get("height")
            and (meta["width"], meta["height"]) != (meta.get("source_width"), meta.get("source_height"))):
        import pickle

        with open(coords_path, "rb") as f:
            coords = pickle.load(f)
        sx = meta["width"] / float(meta["source_width"])
        sy = meta["height"] / float(meta["source_height"])
        scaled = [
            (int(round(y1 * sy)), int(round(y2 * sy)), int(round(x1 * sx)), int(round(x2 * sx)))
            for (y1, y2, x1, x2) in coords
        ]
        with open(coords_rt, "wb") as f:
            pickle.dump(scaled, f)
    elif os.path.exists(coords_rt):
        os.remove(coords_rt)
    return dst_dir


def coords_path_for(avatar_path):
    """优先用缩放后的 coords；没有则用原始 coords。"""
    rt = os.path.join(avatar_path, "coords_rt.pkl")
    return rt if os.path.exists(rt) else os.path.join(avatar_path, "coords.pkl")


class FrameStore:
    """只保留一个小缓存的帧序列，接口与 list 的 len()/[] 兼容。"""

    def __init__(self, directory, cache_size=None, workers=None, name=""):
        self.paths = _frame_paths(directory)
        if not self.paths:
            raise FileNotFoundError(f"帧目录为空: {directory}")
        self.directory = directory
        self.name = name or os.path.basename(directory)
        self.cache_size = max(2, int(cache_size or FRAME_CACHE_DEFAULT))
        self._cache = OrderedDict()
        self._cond = threading.Condition(threading.RLock())
        self._pending = deque()
        self._pending_set = set()
        self._stop = threading.Event()
        self._last_idx = -1
        self._last_frame = None
        self._direction = 1
        self._workers = max(1, int(workers or FRAME_WORKERS_DEFAULT))
        self._threads = [
            threading.Thread(target=self._worker, name=f"frame-decode-{self.name}-{i}", daemon=True)
            for i in range(self._workers)
        ]
        for t in self._threads:
            t.start()
        _STORES.add(self)

    def __len__(self):
        return len(self.paths)

    def _decode(self, idx):
        path = self.paths[idx]
        data = np.fromfile(path, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"解码失败: {path}")
        return frame

    def _request(self, idx, front=False):
        if idx in self._cache or idx in self._pending_set:
            return
        if front:
            self._pending.appendleft(idx)
        else:
            self._pending.append(idx)
        self._pending_set.add(idx)

    def _schedule(self, idx):
        ahead = max(4, self.cache_size // 2)
        n = len(self.paths)
        for k in range(1, ahead + 1):
            self._request((idx + self._direction * k) % n)

    def _put(self, idx, frame):
        self._cache[idx] = frame
        self._cache.move_to_end(idx)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        self._pending_set.discard(idx)
        self._cond.notify_all()

    def __getitem__(self, index):
        n = len(self.paths)
        idx = int(index) % n
        with self._cond:
            if self._last_idx >= 0 and idx != self._last_idx:
                step = (idx - self._last_idx) % n
                if step == 1:
                    new_dir = 1
                elif step == n - 1:
                    new_dir = -1
                else:
                    new_dir = 1 if idx > self._last_idx else -1
                if new_dir != self._direction:
                    self._direction = new_dir
                    self._pending.clear()
                    self._pending_set.clear()

            frame = self._cache.get(idx)
            if frame is not None:
                self._cache.move_to_end(idx)
                self._last_idx = idx
                self._last_frame = frame
                self._schedule(idx)
                return frame

            self._last_idx = idx
            self._request(idx, front=True)
            self._schedule(idx)
            deadline = time.monotonic() + FRAME_WAIT_SECONDS
            while idx not in self._cache and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            frame = self._cache.get(idx)
            if frame is not None:
                self._cache.move_to_end(idx)
                self._last_frame = frame
                return frame
            if self._last_frame is not None:
                return self._last_frame

        # 首帧/极端情况下同步解码一次，避免返回空帧
        frame = self._decode(idx)
        with self._cond:
            self._put(idx, frame)
            self._last_frame = frame
        return frame

    def _worker(self):
        while not self._stop.is_set():
            with self._cond:
                while not self._pending and not self._stop.is_set():
                    self._cond.wait(0.2)
                if self._stop.is_set():
                    return
                idx = self._pending.popleft()
                self._pending_set.discard(idx)
                if idx in self._cache:
                    continue
            try:
                frame = self._decode(idx)
            except Exception:
                logger.exception("[frame-store] 解码失败 %s", self.paths[idx])
                continue
            with self._cond:
                self._put(idx, frame)

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=1.0)
        with self._cond:
            self._cache.clear()
        self._threads = []

    def __del__(self):
        try:
            _STORES.discard(self)
        except Exception:
            pass


def open_frame_store(avatar_path, long_side=0, name="", cache_size=None, workers=None):
    """返回形象基座的帧序列；FrameStore 关闭时回退旧的整段读入。"""
    from utils.image import read_imgs

    src_dir = os.path.join(avatar_path, "full_imgs")
    if not FRAME_STORE_ENABLED:
        paths = _frame_paths(src_dir)
        return read_imgs(paths)

    try:
        rt_dir = ensure_runtime_frames(avatar_path, long_side=long_side)
        return FrameStore(rt_dir, cache_size=cache_size, workers=workers, name=name or avatar_path)
    except Exception:
        logger.exception("[frame-store] 运行时帧准备失败，回退按需解码原图（会较慢）: %s", src_dir)
        return FrameStore(src_dir, cache_size=cache_size, workers=workers, name=name or avatar_path)


def open_dir_store(directory, name="", cache_size=None, workers=None):
    """动作片段等任意帧目录：先生成 JPEG 运行时序列，失败则直接按需解原图。"""
    from utils.image import read_imgs

    if not FRAME_STORE_ENABLED:
        return read_imgs(_frame_paths(directory))

    dst_dir = directory.rstrip("/") + "_rt"
    meta_path = os.path.join(dst_dir, "store.json")
    try:
        ensure_jpeg_sequence(directory, dst_dir, meta_path, long_side=0)
        return FrameStore(dst_dir, cache_size=cache_size, workers=workers, name=name or directory)
    except Exception:
        logger.exception("[frame-store] 动作帧准备失败，回退按需解码原图: %s", directory)
        return FrameStore(directory, cache_size=cache_size, workers=workers, name=name or directory)
