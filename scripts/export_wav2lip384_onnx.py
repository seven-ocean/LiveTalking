#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 wav2lip_384 的静态 batch ONNX。

背景：384 的 SAM `SpatialAttention` 用 `torch.max(x, dim=1)` / `torch.mean(x, dim=1)`
做逐通道 reduce；MACAExecutionProvider 的 `ppl_reduce MaxOp` 在 batch>=2 会触发
xnack/ATU fault（进程 segfault）。这里在导出时把 SAM 的 reduce **按样本拆开**，
并导出静态 batch（例如 4），ONNX 图里每个 ReduceMax 的 batch 都是 1，绕开该 bug。

opset 固定 16：当前 onnxruntime 最高只保证 opset 16。

用法（在 zl-talking 根目录）：
  PYTHONPATH=../runtime/venv/optional/lib/python3.10/site-packages \
    python3 scripts/export_wav2lip384_onnx.py --batch 4
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# onnx 序列化依赖装在 runtime/venv/optional（生产 venv 里没有）
_OPTIONAL_SP = os.path.abspath(os.path.join(ROOT, "..", "runtime", "venv", "optional", "lib", "python3.10", "site-packages"))
if os.path.isdir(_OPTIONAL_SP) and _OPTIONAL_SP not in sys.path:
    sys.path.insert(0, _OPTIONAL_SP)

from avatars.wav2lip.models.wav2lip import SpatialAttention, Wav2Lip  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="导出 wav2lip_384 静态 batch ONNX")
    parser.add_argument("--batch", type=int, default=4, help="静态 batch（默认 4）")
    parser.add_argument("--weights", default="models/wav2lip/wav2lip384.pth")
    parser.add_argument("--output", default="")
    parser.add_argument("--opset", type=int, default=16)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    batch = int(args.batch)
    if batch < 1:
        raise SystemExit("batch 必须 >= 1")
    output = args.output or os.path.join(
        ROOT, "models", "onnx", "wav2lip", f"wav2lip384_bs{batch}.onnx"
    )

    def sa_split(self, x):
        outs = []
        for i in range(batch):
            xi = x[i : i + 1]
            mx = torch.max(xi, dim=1, keepdim=True)[0]
            av = torch.mean(xi, dim=1, keepdim=True)
            outs.append(torch.sigmoid(self.conv1(torch.cat([av, mx], dim=1))))
        return torch.cat(outs, dim=0)

    SpatialAttention.forward = sa_split

    checkpoint = torch.load(args.weights, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model = Wav2Lip()
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    os.makedirs(os.path.dirname(output), exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(batch, 1, 80, 16), torch.zeros(batch, 6, 384, 384)),
        output,
        input_names=["audio", "face"],
        output_names=["out"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"[ok] exported {output} (batch={batch}, opset={args.opset}, "
          f"{os.path.getsize(output) / 1e6:.0f}MB)")

    if args.skip_verify:
        return
    import onnxruntime as ort

    from utils.device import get_onnx_providers

    session = ort.InferenceSession(output, providers=get_onnx_providers())
    mel = torch.randn(batch, 1, 80, 16)
    face = torch.randn(batch, 6, 384, 384)
    with torch.no_grad():
        ref = model(mel, face).numpy()
    got = session.run(None, {"audio": mel.numpy(), "face": face.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"[verify] providers={session.get_providers()} max_diff={diff:.6f}")
    if diff > 1e-3:
        raise SystemExit(f"ONNX 与 PyTorch 输出差异过大: {diff}")


if __name__ == "__main__":
    main()
