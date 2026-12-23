#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按形象固定 pad / mel 参数，并在需要时重裁 384 人脸。

用法（在 zl-talking 根目录）：
  # 只把现场已调好的 pads/mel 标记为 tuned（不重裁）
  python scripts/set_avatar_params.py --avatar nv_zhongjing_4k_w --mark-tuned

  # 改 mel（下次建会话生效）
  python scripts/set_avatar_params.py --avatar nv_zhongjing_4k_w --mel-scale 1.0

  # 改 pad 并重裁 face_imgs_384 / coords_384.pkl（自动备份）
  python scripts/set_avatar_params.py --avatar nv_zhongjing_4k_w \
      --pads 0,8,0,0 --recrop-384

  # 只预览
  python scripts/set_avatar_params.py --avatar nv_zhongjing_4k_w --pads 0,8,0,0 --recrop-384 --dry-run
"""

import argparse
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from server.avatar_params import _auto_pads  # noqa: E402

FACE_SIZE = 384


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def _parse_pads(value):
    parts = [int(x) for x in str(value).replace(",", " ").split()]
    if len(parts) != 4:
        raise ValueError(f"pads 需要 4 个整数（上 下 左 右），收到: {value}")
    return parts


def _frame_paths(directory):
    if not os.path.isdir(directory):
        return []
    paths = glob.glob(os.path.join(directory, "*.[jpJP][pnPN]*[gG]"))
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def _infer_coords_pad(meta):
    """coords.pkl 烘焙时使用的底部 pad。"""
    ep = meta.get("effective_params") or {}
    if ep.get("coords_pad") is not None:
        return int(ep["coords_pad"])
    width = int(meta.get("work_width") or 0)
    height = int(meta.get("work_height") or 0)
    if ep.get("auto_params", True):
        return int(_auto_pads(width, height)[1])
    pads = ep.get("pads") or [0, 10, 0, 0]
    try:
        return int(pads[1])
    except (TypeError, ValueError, IndexError):
        return int(_auto_pads(width, height)[1])


def _pick_frames(avatar_dir, count):
    for sub in ("full_imgs", "full_imgs_rt"):
        paths = _frame_paths(os.path.join(avatar_dir, sub))
        if len(paths) == count:
            return sub, paths
        if paths:
            raise RuntimeError(
                f"{sub} 帧数不一致：{len(paths)} 帧，coords.pkl 有 {count} 帧"
            )
    raise RuntimeError("缺少 full_imgs/full_imgs_rt，无法重裁人脸")


def _recrop_384(avatar_dir, meta, pads, source_pad, dry_run=False):
    coords_path = os.path.join(avatar_dir, "coords.pkl")
    if not os.path.exists(coords_path):
        raise RuntimeError(f"缺少 {coords_path}")
    with open(coords_path, "rb") as f:
        coords = pickle.load(f)

    sub, frames = _pick_frames(avatar_dir, len(coords))
    desired_bottom = int(pads[1])
    first_old = coords[0]
    first_new_y2 = max(int(first_old[1]) - source_pad + desired_bottom, int(first_old[0]) + 1)
    print(
        f"[plan] source={sub} frames={len(frames)} coords_pad={source_pad} "
        f"-> bottom={desired_bottom}；首帧 y2 {first_old[1]} -> {first_new_y2}"
    )
    if dry_run:
        return

    face_dir = os.path.join(avatar_dir, "face_imgs_384")
    coords_384_path = os.path.join(avatar_dir, "coords_384.pkl")
    ts = time.strftime("%Y%m%d-%H%M%S")
    tmp_dir = os.path.join(avatar_dir, f"face_imgs_384.tmp-params-{os.getpid()}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    new_coords = []
    started = time.time()
    try:
        for i, (path, rect) in enumerate(zip(frames, coords)):
            y1, y2, x1, x2 = (int(v) for v in rect)
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"无法读取帧: {path}")
            h, w = frame.shape[:2]
            y1 = max(0, min(y1, h - 1))
            y2 = max(y1 + 1, min(y2 - source_pad + desired_bottom, h))
            x1 = max(0, min(x1, w - 1))
            x2 = max(x1 + 1, min(x2, w))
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
            backup_dir = f"{face_dir}.bak-params-{ts}"
            shutil.move(face_dir, backup_dir)
            print(f"  旧 face_imgs_384 -> {backup_dir}")
        os.replace(tmp_dir, face_dir)
        if os.path.exists(coords_384_path):
            shutil.move(coords_384_path, f"{coords_384_path}.bak-params-{ts}")
        with open(coords_384_path, "wb") as f:
            pickle.dump(new_coords, f)
        _write_json(os.path.join(face_dir, "face_meta.json"), {
            "size": FACE_SIZE,
            "source_count": len(frames),
            "source": sub,
            "pads": pads,
            "coords_pad": source_pad,
            "elapsed_seconds": round(time.time() - started, 1),
        })
        print(
            f"  [ok] face_imgs_384 {FACE_SIZE}x{FACE_SIZE} + coords_384.pkl，"
            f"{len(frames)} 帧，{time.time() - started:.0f}s"
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description="按形象固定 pad / mel 参数")
    parser.add_argument("--avatar", required=True, help="avatar_id（data/avatars 下的目录名）")
    parser.add_argument("--root", default="data/avatars", help="形象根目录")
    parser.add_argument("--pads", default="", help="4 个整数：上 下 左 右，例如 0,8,0,0")
    parser.add_argument("--extra-margin", type=int, default=None, help="默认跟随底部 pad")
    parser.add_argument("--mel-scale", type=float, default=None, help="384 张口幅度，例如 1.0")
    parser.add_argument("--recrop-384", action="store_true", help="按新 pad 重裁 face_imgs_384/coords_384")
    parser.add_argument("--mark-tuned", action="store_true", help="把当前 pads/extra/mel 标记为已调参，不重裁")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不写文件")
    parser.add_argument("--restart", action="store_true", help="写完后强制重启 zl-talking")
    parser.add_argument("--no-restart", action="store_true",
                        help="不自动重启（pads/recrop 默认会重启，mel 默认不重启）")
    args = parser.parse_args()

    avatar_dir = os.path.join(args.root, args.avatar)
    meta_path = os.path.join(avatar_dir, "avatar.json")
    if not os.path.exists(meta_path):
        raise SystemExit(f"找不到 avatar.json: {meta_path}")

    meta = _read_json(meta_path)
    ep = dict(meta.get("effective_params") or {})
    model = str(meta.get("model") or ep.get("model") or "")
    pads = _parse_pads(args.pads) if args.pads else list(ep.get("pads") or [0, 10, 0, 0])
    source_pad = _infer_coords_pad(meta)

    tuned = set(ep.get("tuned") or [])
    changed = []

    if args.pads:
        if model not in ("wav2lip_384",) and os.path.isdir(os.path.join(avatar_dir, "face_imgs_384")):
            raise SystemExit("只有 384 形象支持 --recrop-384")
        if not args.recrop_384 and model == "wav2lip_384":
            raise SystemExit("384 形象改 pads 必须同时加 --recrop-384，否则 JSON 与画面不一致")
        ep["pads"] = pads
        ep["extra_margin"] = args.extra_margin if args.extra_margin is not None else pads[1]
        tuned.update(("pads", "extra_margin"))
        changed.append("pads")

    if args.mel_scale is not None:
        if args.mel_scale <= 0:
            raise SystemExit("--mel-scale 必须大于 0")
        ep["wav2lip384_mel_scale"] = float(args.mel_scale)
        tuned.add("wav2lip384_mel_scale")
        changed.append("mel")

    if args.mark_tuned:
        if ep.get("pads"):
            tuned.add("pads")
        if ep.get("extra_margin") is not None:
            tuned.add("extra_margin")
        if ep.get("wav2lip384_mel_scale") is not None:
            tuned.add("wav2lip384_mel_scale")
        changed.append("mark-tuned")

    if not changed:
        raise SystemExit("没有要修改的参数；可加 --mark-tuned / --pads / --mel-scale")

    ep["tuned"] = sorted(tuned)
    ep.setdefault("coords_pad", source_pad)
    if args.recrop_384:
        ep["coords_pad"] = source_pad

    print(f"avatar={args.avatar} model={model}")
    print(f"  pads={ep.get('pads')} extra_margin={ep.get('extra_margin')} "
          f"mel={ep.get('wav2lip384_mel_scale')}")
    print(f"  tuned={ep['tuned']} coords_pad={ep.get('coords_pad')}")

    if args.recrop_384:
        _recrop_384(avatar_dir, meta, pads, source_pad, dry_run=args.dry_run)

    if args.dry_run:
        print("[dry-run] 不写 avatar.json")
        return

    ts = time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(meta_path, f"{meta_path}.bak-params-{ts}")
    meta["effective_params"] = ep
    _write_json(meta_path, meta)
    print(f"[ok] 已写入 {meta_path}（备份 .bak-params-{ts}）")
    if args.pads and not args.recrop_384:
        print("注意：pads 已记录但未重裁画面；384 形象请加 --recrop-384 才生效。")

    # 裁剪/坐标变了，运行中的进程仍会复用 global_avatars 里的旧帧；
    # mel 只改音频侧，新会话会重新读 avatar.json，不需要重启。
    need_restart = bool(args.pads or args.recrop_384) and not args.no_restart
    if args.restart:
        need_restart = True
    if need_restart:
        ops = os.path.abspath(os.path.join(ROOT, "..", "scripts", "ops.sh"))
        if os.path.exists(ops):
            print(f"[restart] 重启 zl-talking 使新裁剪生效（会中断当前会话）：{ops}")
            subprocess.run(["bash", ops, "restart", "zl-talking"], check=False)
        else:
            print("[restart] 未找到 ops.sh；请手动重启 zl-talking，否则新裁剪不会生效")


if __name__ == "__main__":
    main()
