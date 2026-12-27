"""Shared settings between the in-game Mod (sts1ai_live) and the Python live player.

The Java mod and Python both read/write one small flat JSON file:

    %LOCALAPPDATA%/ModTheSpire/sts1ai_mod.json

Keys written by 1_一键配置Mod.bat / launcher.py (install info + last launch args):
    python, root, character, ckpt, asc, games, climb_to, seed, auto_resume,
    combat_delay, card_delay, relic_delay, state_file, library, pythonpath

Key edited from both sides (in-game Mod panel and the launcher menu):
    k_at   number of rollouts (1 = plain greedy; 8 = 1 greedy + 7 sampled)
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_K_AT = 8
K_MIN, K_MAX = 1, 32


def shared_settings_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "ModTheSpire", "sts1ai_mod.json")


def load_shared() -> dict[str, Any]:
    path = shared_settings_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_shared(updates: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    data = load_shared()
    for k, v in {**(updates or {}), **kwargs}.items():
        if v is not None:
            data[k] = v
    path = shared_settings_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception as e:  # never let a settings write break live play
        print(f"[warn] cannot write {path}: {e}", flush=True)
    return data


def clamp_k_at(v: Any, default: int = DEFAULT_K_AT) -> int:
    try:
        k = int(v)
    except (TypeError, ValueError):
        return default
    return max(K_MIN, min(K_MAX, k))


def get_k_at(default: int = DEFAULT_K_AT) -> int:
    return clamp_k_at(load_shared().get("k_at", default), default)


def set_k_at(k: Any) -> int:
    k = clamp_k_at(k)
    save_shared({"k_at": k})
    return k
