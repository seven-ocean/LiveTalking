#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按官方 `_wav2lip384/config/config.yaml` 的 pads=[0,0,0,0] 重裁 4K 384 人脸。

背景：当前 `face_imgs_384` 是拿 256 的 coords（底部 pad=36）直接 resize 到 384，
official 384 推理用的是 tight crop（pads=0）。crop 偏松会让 384 模型拿到的
人脸占比/位置与训练不一致，嘴型容易“像另一个人”。

同时生成 `coords_384.pkl`（tight 坐标），`load_avatar()` 在 384 形象上会优先
用它做贴回，保证 face crop 和 paste-back 是同一套坐标。

用法（在 zl-talking 根目录）：
  ../runtime/venv/talking/bin/python scripts/regenerate_384_faces_official.py
  ... --dry-run
  ... --avatars nv_zhongjing_4k_w nv_quanjing_4k_w
"""

import argparse
import glob
import json
import os
import pickle
import shutil
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

DEFAULT_AVATARS = [
    "nv_zhongjing_4k_w",
    "nv_quanjing_4k_w",
    "nan_quanjing_4k_w",
]
FACE_SIZE = 384


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _frame_paths(directory):
    paths = glob.glob(os.path.join(directory, "*.[jpJP][pnPN]*[gG]"))
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def _bottom_pad(meta):
    ep = (meta or {}).get("effective_params") or {}
    pads = ep.get("pads")
    if isinstance(pads, (list, tuple)) and len(pads) == 4:
        try:
            return max(0, int(pads[1]))
        except (TypeError, ValueError):
            pass
    # _auto_pads(4K 短边 2160) 的默认值
    return 20


def regenerate(avatar_id, dry_run=False):
    avatar_dir = os.path.join("data", "avatars", avatar_id)
    rt_dir = os.path.join(avatar_dir, "full_imgs_rt")
    coords_path = os.path.join(avatar_dir, "coords.pkl")
    face_dir = os.path.join(avatar_dir, "face_imgs_384")
    meta_path = os.path.join(avatar_dir, "avatar.json")

    frames = _frame_paths(rt_dir)
    if not frames:
        raise RuntimeError(f"缺少运行时帧: {rt_dir}")
    with open(coords_path, "rb") as f:
        coords = pickle.load(f)
    if len(frames) != len(coords):
        raise RuntimeError(f"{avatar_id}: 帧数不一致 {len(frames)} vs {len(coords)}")

    meta = _read_json(meta_path) or {}
    bottom = _bottom_pad(meta)
    print(f"[{avatar_id}] frames={len(frames)} bottom_pad={bottom} -> pads=[0,0,0,0]")
    if dry_run:
        print(f"  [dry-run] 将生成 {face_dir} + coords_384.pkl")
        return

    ts = time.strftime("%Y%m%d-%H%M%S")
    tmp_dir = f"{face_dir}.tmp-official-{os.getpid()}"
    backup_dir = f"{face_dir}.bak-official-{ts}"
    coords_384_path = os.path.join(avatar_dir, "coords_384.pkl")
    coords_bak = f"{coords_384_path}.bak-{ts}"

    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    new_coords = []
    started = time.time()
    try:
        for i, (path, (y1, y2, x1, x2)) in enumerate(zip(frames, coords)):
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"无法读取帧: {path}")
            h, w = frame.shape[:2]
            y1 = max(0, min(int(y1), h - 1))
            y2 = max(y1 + 1, min(int(y2) - bottom, h))
            x1 = max(0, min(int(x1), w - 1))
            x2 = max(x1 + 1, min(int(x2), w))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                raise RuntimeError(f"人脸框为空: frame={i} bbox={(x1, y1, x2, y2)}")
            face = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LANCZOS4)
            if not cv2.imwrite(os.path.join(tmp_dir, f"{i:08d}.png"), face):
                raise RuntimeError(f"写入失败: frame={i}")
            new_coords.append((y1, y2, x1, x2))
            if (i + 1) % 200 == 0:
                print(f"  人脸 {i + 1}/{len(frames)}（{time.time() - started:.0f}s）", flush=True)

        if os.path.isdir(face_dir):
            shutil.move(face_dir, backup_dir)
            print(f"  旧 face_imgs_384 -> {backup_dir}")
        os.replace(tmp_dir, face_dir)
        if os.path.exists(coords_384_path):
            shutil.move(coords_384_path, coords_bak)
        with open(coords_384_path, "wb") as f:
            pickle.dump(new_coords, f)
        _write_json(os.path.join(face_dir, "face_meta.json"), {
            "size": FACE_SIZE,
            "source_count": len(frames),
            "source": "official-pads0",
            "pads": [0, 0, 0, 0],
            "bottom_pad_removed": bottom,
            "coords": "coords_384.pkl",
            "elapsed_seconds": round(time.time() - started, 1),
        })
        print(f"  [ok] {avatar_id}: face_imgs_384 {FACE_SIZE}x{FACE_SIZE}, "
              f"coords_384.pkl, {time.time() - started:.0f}s")
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description="官方 pads=0 重裁 384 人脸")
    parser.add_argument("--avatars", nargs="*", default=DEFAULT_AVATARS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for avatar_id in args.avatars:
        regenerate(avatar_id, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
