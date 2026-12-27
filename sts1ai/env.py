"""Gymnasium-style wrapper around the C++ sts_env.Env (Ironclad, full run)."""
from __future__ import annotations

import numpy as np

import sts1ai  # noqa: F401  (adds lib/ to sys.path)
import sts_env

NUM_ACTIONS = sts_env.NUM_ACTIONS
OBS_SIZE = sts_env.obs_size()
MAX_TOKENS = sts_env.MAX_TOKENS
CARD_VOCAB = sts_env.CARD_VOCAB
N_GROUPS = sts_env.N_GROUPS
TOKEN_FLT = sts_env.TOKEN_FLT
LAYOUT = dict(sts_env.ACTION_LAYOUT)


class RewardConfig:
    """Win/loss dominates; small shaped progress terms (AlphaDefect appendix B style)."""

    def __init__(self, win=1.0, loss=-1.0, floor=0.01, battle=0.0, elite=0.02, boss=0.1, hp_loss=0.0):
        self.win, self.loss = win, loss
        self.floor, self.battle, self.elite, self.boss = floor, battle, elite, boss
        self.hp_loss = hp_loss


class StsEnv:
    """reset() -> (obs_dict, info); step(a) -> (obs_dict, reward, terminated, truncated, info).

    obs_dict = {"obs": float32[OBS_SIZE], "tok": int32[MAX_TOKENS,3], "tokf": float32[MAX_TOKENS,4], "mask": bool[NUM_ACTIONS]}
    """

    def __init__(self, ascension: int = 20, reward: RewardConfig | None = None, max_steps: int = 6000):
        self.env = sts_env.Env()
        self.ascension = ascension
        self.reward_cfg = reward or RewardConfig()
        self.max_steps = max_steps
        self._prev = None
        self.steps = 0

    def _observe(self):
        tok, tokf = self.env.cards()
        return {"obs": self.env.obs(), "tok": tok, "tokf": tokf, "mask": self.env.mask().astype(bool)}

    def reset(self, seed: int):
        self.env.reset(int(seed), self.ascension)
        self.steps = 0
        info = self.env.info()
        self._prev = info
        return self._observe(), info

    def _shaped(self, prev, cur):
        c = self.reward_cfg
        r = c.floor * (cur["floor"] - prev["floor"])
        r += c.battle * (cur["battles_won"] - prev["battles_won"])
        r += c.elite * (cur["elites_won"] - prev["elites_won"])
        r += c.boss * (cur["bosses_won"] - prev["bosses_won"])
        if c.hp_loss:
            r -= c.hp_loss * max(0, prev["battle_hp"] - cur["battle_hp"]) / max(1, cur["max_hp"])
        return r

    def step(self, action: int):
        ok = self.env.step(int(action))
        if not ok:
            raise ValueError(f"illegal action {action}: {self.env.describe()}")
        self.steps += 1
        info = self.env.info()
        reward = self._shaped(self._prev, info)
        self._prev = info
        terminated = bool(self.env.done())
        truncated = False
        if terminated:
            if info["error"]:
                # simulator could not continue: treat as truncation, no terminal reward
                terminated, truncated = False, True
            else:
                reward += self.reward_cfg.win if self.env.won() else self.reward_cfg.loss
        elif self.steps >= self.max_steps:
            truncated = True
        return self._observe(), reward, terminated, truncated, info
