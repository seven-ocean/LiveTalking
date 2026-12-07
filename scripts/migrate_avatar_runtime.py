#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""形象运行时迁移：full_imgs -> full_imgs_rt（4K 原生 JPEG），4K 形象补 384 人脸。

幂等：full_imgs_rt 按源帧数/mtime 判断；face_imgs_384 按帧数/尺寸判断。
不修改 full_imgs / face_imgs 原目录，迁移失败可直接重跑。

默认：4K 形象生成并切到 384（wav2lip_384，贴回走脸轮廓+脖子掩码）；
需要回退 256 时显式加 --faces-256。

用法（在 zl-talking 根目录）：
  python3 scripts/migrate_avatar_runtime.py --root data/avatars
  python3 scripts/migrate_avatar_runtime.py --root data/avatars --only nv_zhongjing_4k_w
  python3 scripts/migrate_avatar_runtime.py --root data/avatars --faces-256
"""

import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server.avatar_frames import _frame_paths, ensure_runtime_frames  # noqa: E402

FACE_SIZE_4K = 384
FOUR_LEVEL = 3000


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_json(path, data):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _is_4k(avatar_dir, meta):
    w = int(meta.get("work_width") or 0)
    h = int(meta.get("work_height") or 0)
    if not w or not h:
        info = meta.get("source_info") or {}
        w = int(info.get("width") or info.get("display_width") or 0)
        h = int(info.get("height") or info.get("display_height") or 0)
    return max(w, h) >= FOUR_LEVEL


def _face_size(face_dir):
    paths = _frame_paths(face_dir)
    if not paths:
        return 0
    im = cv2.imread(paths[0], cv2.IMREAD_COLOR)
    return int(im.shape[0]) if im is not None else 0


def _crop_faces_384(avatar_dir, size=FACE_SIZE_4K):
    """从 full_imgs_rt 按 coords.pkl 重新裁 384 人脸到 face_imgs_384。"""
    rt_dir = os.path.join(avatar_dir, "full_imgs_rt")
    coords_path = os.path.join(avatar_dir, "coords.pkl")
    out_dir = os.path.join(avatar_dir, "face_imgs_384")
    marker_path = os.path.join(out_dir, "face_meta.json")

    frames = _frame_paths(rt_dir)
    if not frames:
        raise RuntimeError(f"缺少运行时帧: {rt_dir}")
    with open(coords_path, "rb") as f:
        coords = pickle.load(f)
    if len(frames) != len(coords):
        raise RuntimeError(f"帧数不一致: {len(frames)} 帧 vs {len(coords)} 坐标")

    marker = _read_json(marker_path) or {}
    if (os.path.isdir(out_dir) and _face_size(out_dir) == size
            and marker.get("source_count") == len(frames)):
        print(f"[skip] {os.path.basename(avatar_dir)} face_imgs_384 已是最新")
        return False

    tmp_dir = f"{out_dir}.tmp-{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    started = time.time()
    try:
        for i, (path, (y1, y2, x1, x2)) in enumerate(zip(frames, coords)):
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"无法读取帧: {path}")
            h, w = frame.shape[:2]
            y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
            x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                raise RuntimeError(f"人脸框为空: frame={i} bbox={(x1, y1, x2, y2)}")
            face = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)
            if not cv2.imwrite(os.path.join(tmp_dir, f"{i:08d}.png"), face):
                raise RuntimeError(f"写入失败: frame={i}")
            if (i + 1) % 200 == 0:
                print(f"  人脸 {i + 1}/{len(frames)}（{time.time() - started:.0f}s）", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(tmp_dir, out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    _write_json(marker_path, {
        "size": size,
        "source_count": len(frames),
        "elapsed_seconds": round(time.time() - started, 1),
    })
    print(f"[ok] {os.path.basename(avatar_dir)} face_imgs_384 {size}x{size}，"
          f"{len(frames)} 帧，{time.time() - started:.0f}s")
    return True


def _switch_to_384(avatar_dir):
    meta_path = os.path.join(avatar_dir, "avatar.json")
    meta = _read_json(meta_path) or {}
    meta["model"] = "wav2lip_384"
    meta["face_size"] = FACE_SIZE_4K
    meta["runtime"] = {"frames_dir": "full_imgs_rt", "long_side": 0}
    ep = dict(meta.get("effective_params") or {})
    ep["model"] = "wav2lip_384"
    ep["img_size"] = FACE_SIZE_4K
    ep["face_det_batch_size"] = 1
    meta["effective_params"] = ep
    _write_json(meta_path, meta)


def _switch_to_256(avatar_dir):
    """4K 形象暂时切回 256 的 wav2lip（face_imgs 仍是 256，face_imgs_384 保留不引用）。"""
    meta_path = os.path.join(avatar_dir, "avatar.json")
    meta = _read_json(meta_path) or {}
    meta["model"] = "wav2lip"
    meta["face_size"] = 256
    meta["runtime"] = {"frames_dir": "full_imgs_rt", "long_side": 0}
    ep = dict(meta.get("effective_params") or {})
    ep["model"] = "wav2lip"
    ep["img_size"] = 256
    meta["effective_params"] = ep
    _write_json(meta_path, meta)


def migrate(root, only=None, long_side=0, faces_256=False, faces_384=True, dry_run=False):
    root = os.path.abspath(root)
    if only:
        names = [n.strip() for n in only.split(",") if n.strip()]
    else:
        names = sorted(
            n for n in os.listdir(root)
            if os.path.isdir(os.path.join(root, n, "full_imgs"))
        )
    print(f"迁移 {len(names)} 个形象，root={root} long_side={long_side} dry_run={dry_run}")
    for name in names:
        avatar_dir = os.path.join(root, name)
        if not os.path.isdir(os.path.join(avatar_dir, "full_imgs")):
            print(f"[skip] {name}: 没有 full_imgs")
            continue
        meta = _read_json(os.path.join(avatar_dir, "avatar.json")) or {}
        four_k = _is_4k(avatar_dir, meta)
        print(f"\n== {name} model={meta.get('model')} 4k={four_k}")
        if dry_run:
            continue
        t0 = time.time()
        ensure_runtime_frames(avatar_dir, long_side=long_side)
        print(f"  运行时帧完成 {time.time() - t0:.0f}s")
        if four_k and faces_384:
            if _crop_faces_384(avatar_dir):
                _switch_to_384(avatar_dir)
                print("  avatar.json -> wav2lip_384")
            elif meta.get("model") != "wav2lip_384":
                _switch_to_384(avatar_dir)
        elif four_k and faces_256:
            _switch_to_256(avatar_dir)
            print("  avatar.json -> wav2lip(256)")
    print("\n迁移完成")


def main():
    parser = argparse.ArgumentParser(description="形象运行时帧/4K 人脸迁移")
    parser.add_argument("--root", default="data/avatars", help="形象根目录")
    parser.add_argument("--only", default="", help="只处理指定 avatar_id，逗号分隔")
    parser.add_argument("--long-side", type=int, default=0,
                        help="运行时帧长边；0=原生（4K 形象保持 2160x3840）")
    parser.add_argument("--faces-256", dest="faces_256", action="store_true",
                        help="4K 形象切回 256 的 wav2lip（显式回退，默认不是）")
    parser.add_argument("--faces-384", dest="faces_384", action="store_true", default=True,
                        help="4K 形象生成并切到 384（默认；保留参数兼容旧脚本）")
    parser.add_argument("--no-faces", action="store_true", help="只生成运行时帧，不改模型/人脸")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    faces_256 = bool(args.faces_256) and not args.no_faces
    faces_384 = (not args.no_faces) and not faces_256
    migrate(args.root, only=args.only, long_side=args.long_side,
            faces_256=faces_256, faces_384=faces_384, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
