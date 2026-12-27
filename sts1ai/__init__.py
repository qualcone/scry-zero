"""sts1-ai: reinforcement learning for Slay the Spire 1 (Ironclad; Watcher on the sts1ai simulator build)."""
import os
import sys

# STS1AI_LIB overrides where sts_env.pyd is loaded from (e.g. build_sts1ai\ to test a new simulator build)
_LIB = os.environ.get("STS1AI_LIB") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib")
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

# Character of every Env the process creates. Chosen once per process: STS1AI_CHARACTER (inherited by the
# spawned worker processes) or set_character() before any model / env is built. Default: ironclad.
CHARACTER = "ironclad"


def set_character(name=None):
    """Select the character ('ironclad' / 'watcher') for this process and its future worker processes.
    Updates sts1ai.env.OBS_SIZE (observation length differs per character)."""
    global CHARACTER
    name = (name or os.environ.get("STS1AI_CHARACTER") or "ironclad").lower()
    import sts_env
    if hasattr(sts_env, "set_character"):
        sts_env.set_character(name)
    elif name != "ironclad":
        raise RuntimeError(f"this sts_env build has no character support (wanted {name})")
    CHARACTER = name
    os.environ["STS1AI_CHARACTER"] = name
    env_mod = sys.modules.get("sts1ai.env")
    if env_mod is not None:
        env_mod.OBS_SIZE = sts_env.obs_size()
    return name


if os.environ.get("STS1AI_CHARACTER", "ironclad").lower() != "ironclad":
    set_character()


def set_lethal_hints(on=False):
    """Opt in to single-action Watcher kill information, never policy overrides."""
    import sts_env
    if hasattr(sts_env, "set_lethal_hints"):
        sts_env.set_lethal_hints(bool(on))
    elif on:
        raise RuntimeError("lethal_hints requires a rebuilt sts_env")
    os.environ["STS1AI_LETHAL_HINTS"] = "1" if on else "0"


if os.environ.get("STS1AI_LETHAL_HINTS") == "1":
    set_lethal_hints(True)


def set_multi_pick(on=None):
    """Gambling Chip / Gambler's Brew / Purity: pick hand cards one at a time (True) or only "pick none" (False,
    the old behaviour). Applies to Envs created afterwards in this process and its future worker processes."""
    if on is None:
        on = os.environ.get("STS1AI_MULTI_PICK", "0") == "1"
    on = bool(on)
    import sts_env
    if hasattr(sts_env, "set_multi_pick"):
        sts_env.set_multi_pick(on)
    elif on:
        raise RuntimeError("this sts_env build has no multi-pick support")
    os.environ["STS1AI_MULTI_PICK"] = "1" if on else "0"
    return on


if os.environ.get("STS1AI_MULTI_PICK", "0") == "1":
    set_multi_pick(True)


def set_rest_block(frac=None):
    """Campfire: mask rest at hp >= frac * max hp unless the player has Dream Catcher (1.0 = the old rule,
    masked only at full hp). Applies to Envs created afterwards in this process and its future worker processes."""
    if frac is None:
        frac = float(os.environ.get("STS1AI_REST_BLOCK", "1.0"))
    frac = float(frac)
    import sts_env
    if hasattr(sts_env, "set_rest_block_frac"):
        sts_env.set_rest_block_frac(frac)
    elif frac < 1.0:
        raise RuntimeError("this sts_env build has no rest_block_frac support")
    os.environ["STS1AI_REST_BLOCK"] = repr(frac)
    return frac


if float(os.environ.get("STS1AI_REST_BLOCK", "1.0")) < 1.0:
    set_rest_block()


def set_potion_swap(on=None):
    """Out-of-combat rewards/shop: allow discarding a potion when the belt is full and a potion is offered/affordable."""
    if on is None:
        on = os.environ.get("STS1AI_POTION_SWAP", "0") == "1"
    on = bool(on)
    import sts_env
    if hasattr(sts_env, "set_potion_swap"):
        sts_env.set_potion_swap(on)
    elif on:
        raise RuntimeError("this sts_env build has no potion_swap support")
    os.environ["STS1AI_POTION_SWAP"] = "1" if on else "0"
    return on


if os.environ.get("STS1AI_POTION_SWAP", "0") == "1":
    set_potion_swap(True)
