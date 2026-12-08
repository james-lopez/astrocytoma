"""Quantize CellGemma to MLX without one giant Metal command buffer.

``mlx_lm.convert`` saves each weight shard as a single GPU command. On 16-24 GB
Apple Silicon Macs that command can time out (kIOGPUCommandBufferCallbackErrorTimeout)
after the weights have already been quantized. Realizing each tensor before the
save keeps every command buffer small.
"""

import argparse
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
_orig = mx.save_safetensors


def save_safetensors(file, arrays, metadata=None):
    items = list(arrays.items())
    print(f"[save] {Path(file).name} ({len(items)} tensors)", flush=True)
    realized = {}
    for i, (name, value) in enumerate(items):
        mx.eval(value)
        realized[name] = value
        if (i + 1) % 25 == 0 or i + 1 == len(items):
            print(f"  realized {i + 1}/{len(items)}  {name}", flush=True)
    return _orig(file, realized, metadata=metadata)


mx.save_safetensors = save_safetensors


def main() -> None:
    p = argparse.ArgumentParser(description="Safe MLX quantization for CellGemma on Apple Silicon.")
    p.add_argument("--hf-path", type=Path, default=ROOT / "models" / "cellgemma-e4b")
    p.add_argument("--mlx-path", type=Path, default=ROOT / "models" / "cellgemma-mlx-8bit")
    p.add_argument("--q-bits", type=int, default=8, choices=(4, 8))
    p.add_argument("--q-group-size", type=int, default=64)
    p.add_argument("--q-mode", default="affine")
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()

    if args.mlx_path.exists():
        raise SystemExit(f"{args.mlx_path} already exists. Remove it before converting again.")

    from mlx_lm.convert import convert

    convert(
        str(args.hf_path),
        mlx_path=str(args.mlx_path),
        quantize=True,
        q_group_size=args.q_group_size,
        q_bits=args.q_bits,
        q_mode=args.q_mode,
        dtype=args.dtype,
    )
    print(f"DONE {args.mlx_path}", flush=True)


if __name__ == "__main__":
    main()
