#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从现有 full_imgs + coords.pkl 重建 face_imgs（可切 96 / 256，可方裁）。

用途：720p 全身形象人脸很小（约 95x135），256 模型会放大 2.7 倍导致嘴糊。
这里不重新做人脸检测，直接复用现有 coords，保证贴回坐标不漂移。

示例：
  python scripts/rebuild_avatar_face.py \
      --avatar nv_quanjing_720p_w --out nv_quanjing_720p_96test \
      --size 96 --model wav2lip_96

  python scripts/rebuild_avatar_face.py \
      --avatar nv_quanjing_720p_w --out nv_quanjing_720p_256sq_test \
      --size 256 --square
"""

import argparse
import glob
import json
import os
import pickle
import shutil
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def _frames(directory):
    paths = glob.glob(os.path.join(directory, "*.[jpJP][pnPN]*[gG]"))
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def _square_bbox(y1, y2, x1, x2, h, w):
    side = max(y2 - y1, x2 - x1, 1)
    cy = (y1 + y2) // 2
    cx = (x1 + x2) // 2
    sy1 = cy - side // 2
    sy2 = sy1 + side
    sx1 = cx - side // 2
    sx2 = sx1 + side
    if sy1 < 0:
        sy2 -= sy1
        sy1 = 0
    if sy2 > h:
        sy1 -= sy2 - h
        sy2 = h
    if sx1 < 0:
        sx2 -= sx1
        sx1 = 0
    if sx2 > w:
        sx1 -= sx2 - w
        sx2 = w
    return max(0, sy1), min(h, sy2), max(0, sx1), min(w, sx2)


def main():
    parser = argparse.ArgumentParser(description="从现有 coords 重建 face_imgs")
    parser.add_argument("--avatar", required=True, help="源 avatar_id")
    parser.add_argument("--out", required=True, help="输出 avatar_id（新目录）")
    parser.add_argument("--size", type=int, required=True, choices=[96, 256, 384])
    parser.add_argument("--square", action="store_true", help="bbox 以中心扩成正方形")
    parser.add_argument("--model", default="", help="覆盖 avatar.json.model，例如 wav2lip_96")
    parser.add_argument("--root", default="data/avatars")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    src = os.path.join(args.root, args.avatar)
    dst = os.path.join(args.root, args.out)
    if not os.path.isdir(src):
        raise SystemExit(f"源形象不存在: {src}")
    if os.path.exists(dst):
        raise SystemExit(f"输出目录已存在，先删除或换名: {dst}")

    meta_path = os.path.join(src, "avatar.json")
    coords_path = os.path.join(src, "coords.pkl")
    if not os.path.exists(meta_path) or not os.path.exists(coords_path):
        raise SystemExit("源形象缺少 avatar.json / coords.pkl")

    meta = _read_json(meta_path)
    with open(coords_path, "rb") as f:
        coords = pickle.load(f)

    src_frames_dir = os.path.join(src, "full_imgs")
    if not _frames(src_frames_dir):
        src_frames_dir = os.path.join(src, "full_imgs_rt")
    frames = _frames(src_frames_dir)
    if len(frames) != len(coords):
        raise SystemExit(f"帧数不一致: frames={len(frames)} coords={len(coords)}")

    first = coords[0]
    first_frame = cv2.imread(frames[0], cv2.IMREAD_COLOR) if frames else None
    if first_frame is None:
        raise SystemExit(f"无法读取首帧: {frames[0] if frames else '(none)'}")
    fh, fw = first_frame.shape[:2]
    first_preview = _square_bbox(*first, fh, fw) if args.square else tuple(first)
    print(f"src={args.avatar} frames={len(frames)} size={args.size} square={args.square}")
    print(f"  first bbox={tuple(first)} -> {first_preview}")
    if args.dry_run:
        return

    os.makedirs(dst, exist_ok=True)
    face_dir = os.path.join(dst, "face_imgs")
    os.makedirs(face_dir, exist_ok=True)
    # 全帧目录不复制，符号链接到源形象，避免 720p 再占一份
    for sub in ("full_imgs", "full_imgs_rt"):
        target = os.path.join(src, sub)
        if os.path.isdir(target):
            os.symlink(os.path.abspath(target), os.path.join(dst, sub))
    actions = os.path.join(src, "actions.json")
    if os.path.exists(actions):
        shutil.copy2(actions, os.path.join(dst, "actions.json"))

    new_coords = []
    for i, (path, rect) in enumerate(zip(frames, coords)):
        frame = cv2.imread(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"无法读取帧: {path}")
        h, w = frame.shape[:2]
        y1, y2, x1, x2 = (int(v) for v in rect)
        if args.square:
            y1, y2, x1, x2 = _square_bbox(y1, y2, x1, x2, h, w)
        y1 = max(0, min(y1, h - 1))
        y2 = max(y1 + 1, min(y2, h))
        x1 = max(0, min(x1, w - 1))
        x2 = max(x1 + 1, min(x2, w))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError(f"人脸框为空: frame={i}")
        face = cv2.resize(crop, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(os.path.join(face_dir, f"{i:08d}.png"), face):
            raise RuntimeError(f"写入失败: frame={i}")
        new_coords.append((y1, y2, x1, x2))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(frames)}", flush=True)

    with open(os.path.join(dst, "coords.pkl"), "wb") as f:
        pickle.dump(new_coords, f)

    out_meta = json.loads(json.dumps(meta))
    out_meta["avatar_id"] = args.out
    out_meta["name"] = f"{meta.get('name') or args.avatar}-{args.size}{'sq' if args.square else ''}test"
    if args.model:
        out_meta["model"] = args.model
    out_meta["face_size"] = args.size
    ep = dict(out_meta.get("effective_params") or {})
    ep["model"] = out_meta.get("model") or ep.get("model")
    ep["img_size"] = args.size
    if args.square:
        ep["face_crop"] = "square"
    out_meta["effective_params"] = ep
    _write_json(os.path.join(dst, "avatar.json"), out_meta)
    print(f"[ok] {dst}")


if __name__ == "__main__":
    main()
