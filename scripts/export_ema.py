"""Export a clean EMA-only inference checkpoint from a full training checkpoint.

Strips optimizer states, raw online weights, RNG states, and private training configs,
retaining only the EMA weights, model architecture spec, observation layout, and
minimal environment flags required for deterministic evaluation and live gameplay.

Usage:
    python scripts/export_ema.py --in best.pt --out weights/scryzero_watcher_a20_ema.pt [--fp16]
"""
from __future__ import annotations

import argparse
import os
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="Input full training checkpoint (.pt)")
    ap.add_argument("--out", dest="dst", required=True, help="Output EMA-only inference checkpoint (.pt)")
    ap.add_argument("--fp16", action="store_true", help="Cast floating-point EMA tensors to float16 (~30 MB)")
    args = ap.parse_args()

    st = torch.load(args.src, map_location="cpu", weights_only=False)
    ema = st.get("ema")
    if ema is None:
        raise ValueError("Input checkpoint does not contain an 'ema' state_dict")

    clean_ema = {}
    for k, v in ema.items():
        if args.fp16 and torch.is_tensor(v) and v.is_floating_point():
            clean_ema[k] = v.half().contiguous()
        elif torch.is_tensor(v):
            clean_ema[k] = v.contiguous()
        else:
            clean_ema[k] = v

    cfg = st.get("config") or {}
    env_cfg = cfg.get("env") or {}
    minimal_env = {
        "character": st.get("character") or env_cfg.get("character", "watcher"),
        "multi_pick": bool(env_cfg.get("multi_pick", True)),
        "gold_first": bool(env_cfg.get("gold_first", True)),
        "lethal_hints": bool(env_cfg.get("lethal_hints", False)),
        "rest_block_frac": float(env_cfg.get("rest_block_frac", 0.95)),
        "potion_swap": bool(env_cfg.get("potion_swap", True)),
    }

    payload = {
        "format": "scryzero-ema-v1",
        "ema": clean_ema,
        "obs_layout": st.get("obs_layout"),
        "character": minimal_env["character"],
        "global_step": int(st.get("global_step", 0)),
        "update": int(st.get("update", 0)),
        # Minimal inference-only config (no PPO/training hyperparameters)
        "config": {
            "model": dict(cfg.get("model") or {}),
            "env": minimal_env,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(payload, args.dst)
    mb = os.path.getsize(args.dst) / (1024 * 1024)
    print(f"Exported EMA-only checkpoint -> {args.dst} ({mb:.1f} MB, step={payload['global_step']:,})")


if __name__ == "__main__":
    main()
