"""Targeted exploration of rarely-picked out-of-combat options: one-sided balancing in the spirit of Kimi K3's
Quantile Balancing (closed-form per-option bias from the logged scores, no learning rate; one-sided = inequality
constraint -> max(0, .)), with amber_eye's choice types.

Uniform epsilon mixing barely tries the options the policy has given up on and costs play strength everywhere. Here,
for each offered option j at decision i we record, from the actor's unbiased logits (tempered by tau_macro),

    l_ij = logsumexp_{k != j, legal} (s_ik / tau) - s_ij / tau

and keep the last `buffer` values per option id. With a bias b added to j's raw logit, j is sampled at decision i
with probability exactly sigmoid(b / tau - l_ij). The bias is the smallest b >= 0 whose expected pick rate over the
logged offers reaches the target:

    b_j = 0                                           if mean_i sigmoid(-l_ij) >= p   (already picked often enough)
    b_j = root of  mean_i sigmoid(b / tau - l_ij) = p   otherwise                        (bisection, EMA across updates)

(QB's hard-routing form b = quantile_p(max-margin) is the argmax limit of this; under softmax sampling it overshoots
badly when the margins are tightly spread: smoke test 18% realised for a 2% target.) Because the sigmoid is steep near
the top and has a long tail, the extra picks mostly land in the option's best situations (small l), i.e. a fair test,
and only sometimes from far behind. Popular options get b = 0: never pushed down. Fewer than `min_offers` logged offers
-> no bias. b depends on the policy's unbiased logits only (no feedback loop); as the policy learns to pick an option
on its own, b fades out.

Sampling: mu = softmax((s + b) / tau) (+ explore_macro epsilon mixing as before), so the stored behaviour log-prob is
exact. Greedy evaluation envs never get a bias. TensorBoard explore/realised_* tracks the realised pick rates.

PPO side (decoupled PPO, train.py): the truncated weight pi_old/mu would be ~0.02 for a boosted pick of an option at
pi = 0.001, which gives back exactly the on-policy gradient in expectation (exploration only lowers variance) and so
never lifts a buried option. For samples whose action had b > 0 the weight is floored at `is_floor` (symmetric: the
same floor whatever the advantage's sign, so bad options keep a negative expected gradient). A deliberate bias on a
small fraction of out-of-combat samples; PPO's ratio clip still bounds each update.

Choice types (option ids are dense keys):
  card       card reward screen, key = card id (upgrade ignored)               actions rw_card + token slot
  boss_relic boss relic screen, key = relic id                                  actions choice + 0..2
  neow       Neow, key = bonus type (Neow::Bonus, 0..19)                        actions choice + 0..3
  event      other events, key = (event, phase 0..3, choice 0..9)              actions choice + i
Shops, map, campfire, card removal and combat are not touched (amber_eye excludes them too); explore_macro still
applies to everything out of combat and should be lowered when this is on.
"""
from __future__ import annotations

import os
import re

import numpy as np
import torch

import sts1ai.env as E
import sts_env

N_SCREEN_EVENT, N_SCREEN_REWARDS, N_SCREEN_BOSS = 1, 2, 3   # GameContext::ScreenState
N_RELICS, N_EVENTS, N_NEOW = 181, 57, 20
EVENT_NEOW = 5
N_PHASE, N_CHOICE = 4, 10


def _enum_names(header: str, enum: str) -> list[str]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("sts_lightspeed_sts1ai", "sts_lightspeed"):
        path = os.path.join(root, sub, "include", *header.split("/"))
        if os.path.exists(path):
            src = open(path, encoding="utf-8", errors="ignore").read()
            m = re.search(r"enum class " + enum + r"\b[^{]*\{(.*?)\};", src, re.S)
            if m:
                body = re.sub(r"//.*", "", m.group(1))
                return [x.split("=")[0].strip() for x in body.split(",") if x.strip()]
    return []


class RareExplorer:
    TYPES = ("card", "boss_relic", "neow", "event")

    def __init__(self, cfg: dict | None, obs_layout):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        tg = cfg.get("target", 0.02)   # a number, or {type: rate} (missing types use 0.02)
        self.target = float(tg.get("default", 0.02)) if isinstance(tg, dict) else float(tg)
        self._tg = tg if isinstance(tg, dict) else {}
        self.min_offers = int(cfg.get("min_offers", 50))
        self.L = int(cfg.get("buffer", 500))                   # margins kept per option
        self.ema = float(cfg.get("bias_ema", 0.2))             # b <- (1-ema) b + ema b_new, once per update
        self.tau = 1.0                                          # temp_macro (set by the trainer)
        self.max_bias = float(cfg.get("max_bias", 10.0))
        self.is_floor = float(cfg.get("is_floor", 0.2))
        self.rate_window = max(1.0, float(cfg.get("rate_window_updates", 300)))   # realised pick-rate EMA (logging)
        types = cfg.get("types", list(self.TYPES))
        self.types = set(types)
        bad = self.types - set(self.TYPES)
        if bad:
            raise ValueError(f"explore_rare.types: unknown {sorted(bad)}")
        self.base = {}
        k = 0
        for name, n in (("card", E.CARD_VOCAB // 2), ("boss_relic", N_RELICS), ("neow", N_NEOW),
                        ("event", N_EVENTS * N_PHASE * N_CHOICE)):
            self.base[name] = k
            k += n
        self.K = k
        self.tgt = np.full(self.K, self.target, np.float64)   # per-option target pick rate
        for name, n in (("card", E.CARD_VOCAB // 2), ("boss_relic", N_RELICS), ("neow", N_NEOW), ("event", N_EVENTS * N_PHASE * N_CHOICE)):
            if name in self._tg:
                self.tgt[self.base[name]:self.base[name] + n] = float(self._tg[name])
        self.buf = np.full((self.K, self.L), np.nan, np.float32)   # l_ij ring buffers
        self.ptr = np.zeros(self.K, np.int64)
        self.n = np.zeros(self.K, np.int64)                         # margins recorded (capped at L)
        self.bias = np.zeros(self.K, np.float32)
        self.offers = np.zeros(self.K, np.float64)                  # EMA counts (realised rate, logging only)
        self.picks = np.zeros(self.K, np.float64)
        self._b_dev = {}
        lay = {n: s for n, s, _ in obs_layout}
        self.col_screen = lay["screen"]
        self.col_event = lay["event"]
        self.col_phase = lay["event_numbers"] + 3          # phase / 3
        self.col_neow = lay["neow"]
        self.col_offer_rel = lay["offer_relics"]
        self.A_RW = E.LAYOUT["rw_card"]
        self.A_SKIP = E.LAYOUT["rw_skip"]
        self.A_CHOICE = E.LAYOUT["choice"]
        self.G_REWARD = dict(sts_env.CARD_GROUPS)["reward"]
        self._names = None

    # ---------------------------------------------------------------- candidates (collector thread)
    def candidates(self, obs: np.ndarray, tok: np.ndarray, tok_len: np.ndarray, mask: np.ndarray, skip: np.ndarray):
        """obs/tok/tok_len/mask: rows of one worker half (numpy). skip: rows never boosted nor counted (greedy eval
        envs). Returns int arrays (row, action, key) of every offered option of the enabled types on legal actions."""
        rows, acts, keys = [], [], []
        scr = obs[:, self.col_screen:self.col_screen + 4]
        cand = np.flatnonzero(((scr[:, N_SCREEN_EVENT] > 0.5) | (scr[:, N_SCREEN_REWARDS] > 0.5)
                               | (scr[:, N_SCREEN_BOSS] > 0.5)) & ~skip)
        for r in cand.tolist():
            if scr[r, N_SCREEN_REWARDS] > 0.5:
                if "card" not in self.types:
                    continue
                n = int(tok_len[r])
                if n <= 0:
                    continue
                t = tok[r, :n]
                for kk in np.flatnonzero(t[:, 1] == self.G_REWARD).tolist():
                    a = self.A_RW + int(t[kk, 2])
                    if a < self.A_RW + 20 and mask[r, a]:
                        rows.append(r); acts.append(a); keys.append(self.base["card"] + (int(t[kk, 0]) >> 1))
            elif scr[r, N_SCREEN_BOSS] > 0.5:
                if "boss_relic" not in self.types:
                    continue
                for i in range(3):
                    a = self.A_CHOICE + i
                    if not mask[r, a]:
                        continue
                    o = self.col_offer_rel + i * (N_RELICS + 1)
                    seg = obs[r, o:o + N_RELICS]
                    j = int(np.argmax(seg))
                    if seg[j] > 0.5:
                        rows.append(r); acts.append(a); keys.append(self.base["boss_relic"] + j)
            else:   # event screen
                ev = obs[r, self.col_event:self.col_event + N_EVENTS]
                e = int(np.argmax(ev))
                if ev[e] < 0.5:
                    continue
                if e == EVENT_NEOW:
                    if "neow" not in self.types:
                        continue
                    for i in range(4):
                        a = self.A_CHOICE + i
                        if not mask[r, a]:
                            continue
                        seg = obs[r, self.col_neow + i * 27: self.col_neow + i * 27 + N_NEOW]
                        j = int(np.argmax(seg))
                        if seg[j] > 0.5:
                            rows.append(r); acts.append(a); keys.append(self.base["neow"] + j)
                else:
                    if "event" not in self.types:
                        continue
                    legal = np.flatnonzero(mask[r, self.A_CHOICE:self.A_CHOICE + N_CHOICE]).tolist()
                    if len(legal) < 2 or int(mask[r].sum()) != len(legal):
                        continue    # a single option is not a choice; other legal actions = not a plain event menu
                    ph = min(N_PHASE - 1, max(0, int(round(float(obs[r, self.col_phase]) * 3))))
                    for i in legal:
                        rows.append(r); acts.append(self.A_CHOICE + i)
                        keys.append(self.base["event"] + (e * N_PHASE + ph) * N_CHOICE + i)
        return (np.asarray(rows, np.int64), np.asarray(acts, np.int64), np.asarray(keys, np.int64))

    # ---------------------------------------------------------------- behaviour bias (collector thread)
    def bias_tensor(self, dev):
        t = self._b_dev.get(dev)
        if t is None:
            t = torch.from_numpy(self.bias.copy()).to(dev)
            self._b_dev[dev] = t
        return t

    def apply(self, raw_logits: torch.Tensor, mask: torch.Tensor, rows, acts, keys):
        """Returns (bias [B, A] to add to the raw logits before tempering, l [n] of the candidates (GPU)).
        bias is all zeros when no candidate is boosted."""
        dev = raw_logits.device
        bmat = torch.zeros_like(raw_logits, dtype=torch.float32)
        if rows.size == 0:
            return bmat, None
        r = torch.from_numpy(rows).to(dev)
        a = torch.from_numpy(acts).to(dev)
        s = (raw_logits.float() / self.tau)[r].masked_fill(~mask[r], float("-inf"))
        sa = s.gather(1, a.unsqueeze(1)).squeeze(1)
        s = s.scatter(1, a.unsqueeze(1), float("-inf"))
        margin = torch.logsumexp(s, 1) - sa        # l = LSE(others) - s_j  (finite: candidates have >= 1 other)
        bmat[r, a] = self.bias_tensor(dev)[torch.from_numpy(keys).to(dev)]
        return bmat, margin

    # ---------------------------------------------------------------- statistics (collector thread -> rollout arrays)
    def decided(self, rows, acts, keys, taken: np.ndarray) -> np.ndarray:
        """A card reward screen stays open while gold / potions / relics are taken: its cards count as offered only on
        the step that decides them (a card of the same set, or Skip, is taken)."""
        decide = np.ones(rows.size, bool)
        if rows.size == 0:
            return decide
        tk = taken[rows]
        is_card = keys < self.base["boss_relic"]
        if is_card.any():
            in_rw = (tk >= self.A_RW) & (tk < self.A_RW + 20)
            same_set = in_rw & ((tk - self.A_RW) // 4 == (acts - self.A_RW) // 4)
            decide[is_card] = (same_set | (tk == self.A_SKIP))[is_card]
        return decide

    # ---------------------------------------------------------------- per-update fold (main thread)
    def fold(self, keys: np.ndarray, margins: np.ndarray, picked: np.ndarray):
        """keys/margins/picked: every decided offer of one rollout (any order)."""
        d = 1.0 - 1.0 / self.rate_window
        self.offers *= d
        self.picks *= d
        if keys.size:
            np.add.at(self.offers, keys, 1.0)
            np.add.at(self.picks, keys[picked], 1.0)
            for k, m in zip(keys.tolist(), margins.tolist()):
                p = self.ptr[k]
                self.buf[k, p] = m
                self.ptr[k] = (p + 1) % self.L
                if self.n[k] < self.L:
                    self.n[k] += 1
        ready = np.flatnonzero(self.n >= self.min_offers)
        if ready.size:
            b_new = self.solve(self.buf[ready], self.tgt[ready])
            self.bias[ready] = (1 - self.ema) * self.bias[ready] + self.ema * b_new
            self.bias[self.bias < 1e-3] = 0.0
        self._b_dev = {}

    def solve(self, X: np.ndarray, tgt=None) -> np.ndarray:
        """X [R, L] logged l values (nan = empty). Smallest b in [0, max_bias] with mean sigmoid(b/tau - l) >= target."""
        X = X.astype(np.float64)
        valid = ~np.isnan(X)
        cnt = np.maximum(valid.sum(1), 1)
        Xz = np.where(valid, X, 0.0)

        def rate(b):
            z = b[:, None] / self.tau - Xz
            return (np.where(valid, 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))), 0.0)).sum(1) / cnt

        T = np.full(X.shape[0], self.target) if tgt is None else np.asarray(tgt, np.float64)
        lo = np.zeros(X.shape[0]); hi = np.full(X.shape[0], self.max_bias)
        need = rate(lo) < T
        reach = rate(hi) >= T
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            up = rate(mid) < T
            lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        b = np.where(need, np.where(reach, hi, self.max_bias), 0.0)
        return b.astype(np.float32)

    def expected_rate(self, key: int, b: float | None = None) -> float:
        n = int(self.n[key])
        if n == 0:
            return float("nan")
        x = self.buf[key][~np.isnan(self.buf[key])].astype(np.float64)
        bb = float(self.bias[key]) if b is None else b
        return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(bb / self.tau - x, -60, 60)))))

    # ---------------------------------------------------------------- reporting / persistence
    def rate(self, key: int) -> float:
        return float(self.picks[key] / self.offers[key]) if self.offers[key] > 0 else float("nan")

    def key_name(self, key: int) -> str:
        if self._names is None:
            self._names = (_enum_names("constants/Cards.h", "CardId"), _enum_names("constants/Relics.h", "RelicId"),
                           _enum_names("constants/Events.h", "Event"), _enum_names("game/Neow.h", "Bonus"))
        cards, relics, events, neow = self._names
        for name in ("event", "neow", "boss_relic", "card"):
            b = self.base[name]
            if key >= b:
                i = key - b
                if name == "card":
                    return "card:" + (cards[i] if i < len(cards) else str(i))
                if name == "boss_relic":
                    return "relic:" + (relics[i] if i < len(relics) else str(i))
                if name == "neow":
                    return "neow:" + (neow[i] if i < len(neow) else str(i))
                e, rem = divmod(i, N_PHASE * N_CHOICE)
                ph, ch = divmod(rem, N_CHOICE)
                return f"event:{events[e] if e < len(events) else e}/p{ph}/c{ch}"
        return str(key)

    def key_of(self, kind: str, name: str):
        if self._names is None:
            self.key_name(0)
        cards, relics, _, neow = self._names
        tbl = {"card": cards, "boss_relic": relics, "neow": neow}[kind]
        return self.base[kind] + tbl.index(name) if name in tbl else None

    def summary(self) -> dict:
        ready = self.n >= self.min_offers
        return {"n_ready": int(ready.sum()), "n_boosted": int((self.bias > 0).sum()),
                "mean_bias": float(self.bias[self.bias > 0].mean()) if (self.bias > 0).any() else 0.0}

    def state_dict(self):
        # margin buffers are not saved (they refill within minutes); the bias, counts and rates are
        return {"bias": self.bias.copy(), "offers": self.offers.astype(np.float32),
                "picks": self.picks.astype(np.float32), "K": self.K}

    def load_state_dict(self, st) -> bool:
        if not st or int(st.get("K", -1)) != self.K:
            return False
        self.bias = np.asarray(st["bias"], np.float32).copy()
        self.offers = np.asarray(st["offers"], np.float64)
        self.picks = np.asarray(st["picks"], np.float64)
        self._b_dev = {}
        return True
