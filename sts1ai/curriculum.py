"""Ascension curriculum (spirenet solo_curriculum style).

a* = highest ascension with >= min_episodes recent full runs and a sampled win rate >= threshold
(monotone: never goes back down). New runs are dealt around it:
  a*+1: 30%, a*+2: 20%, a*: 20%, a*-1: 10%, target: 10%, uniform over 0..a*-2: 10%
(levels outside 0..target are dropped and the rest renormalised). Once a* reaches the target, every
run is at the target.

greedy_eval (v6): the gate uses greedy evaluation runs (dedicated envs that play argmax and are not trained
on) instead of the sampled training runs, whose sampling noise hid the real level (v5: A0 greedy 2.4% wins
vs 0.2-0.5% sampled). Eval runs play a*+1 (eval_next_share) and the target level (rest).

levels (v6): stepped ladder, e.g. [5, 10, 15, 17, 18, 19, 20] (where STS1 ascension really changes). Training
runs: next step 50%, the one after 20%, the mastered step 20%, lower steps 10% (+ target_weight at the target,
default 0 = no early A20 runs). Eval runs: next step (eval_next_share) + target. self.level stays the real
ascension number (-1 before the first step).
"""
from __future__ import annotations

import collections

import numpy as np


class Curriculum:
    def __init__(self, cfg: dict | None, target: int):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.target = int(target)
        self.threshold = float(cfg.get("threshold", 0.15))
        self.min_episodes = int(cfg.get("min_episodes", 200))
        self.window = int(cfg.get("window", 1000))
        self.level = int(cfg.get("start_level", -1))   # a*; -1 = nothing mastered yet
        self.greedy_eval = bool(cfg.get("greedy_eval", False))
        self.eval_next_share = float(cfg.get("eval_next_share", 0.75))
        self.hist = {a: collections.deque(maxlen=self.window) for a in range(self.target + 1)}
        raw = cfg.get("levels")
        self.stepped = bool(raw)
        if raw:
            self.levels = sorted({int(x) for x in raw if 0 <= int(x) <= self.target})
            if self.target not in self.levels:
                self.levels.append(self.target)
        else:
            self.levels = list(range(self.target + 1))
        self.target_weight = float(cfg.get("target_weight", 0.0 if raw else 0.10))

    def mastered_index(self) -> int:
        """Index in self.levels of the highest mastered step; -1 before the first one."""
        idx = -1
        for i, lvl in enumerate(self.levels):
            if self.level >= lvl:
                idx = i
        return idx

    def next_level(self) -> int:
        """Next step to unlock (the target once everything is mastered)."""
        if not self.enabled:
            return self.target
        idx = self.mastered_index()
        return self.levels[idx + 1] if idx + 1 < len(self.levels) else self.target

    def add(self, asc: int, won: bool):
        if 0 <= asc <= self.target:
            self.hist[asc].append(1.0 if won else 0.0)

    def win_rate(self, asc: int):
        h = self.hist.get(asc)
        return (float(np.mean(h)), len(h)) if h else (0.0, 0)

    def update(self) -> bool:
        """Recompute a*. Returns True when it went up."""
        if not self.enabled:
            return False
        best = self.level
        for a in self.levels:
            wr, n = self.win_rate(a)
            if n >= self.min_episodes and wr >= self.threshold:
                best = max(best, a)
        changed = best > self.level
        self.level = best
        return changed

    def probs(self):
        p = np.zeros(self.target + 1)
        if not self.enabled or self.level >= self.target:
            p[self.target] = 1.0
            return p.tolist()
        if self.stepped:
            i, L = self.mastered_index(), self.levels
            mix = [(i + 1, 0.50), (i + 2, 0.20), (i, 0.20)]
            for k, w in mix:
                if 0 <= k < len(L):
                    p[L[k]] += w
            lower = list(range(0, max(0, i)))
            for k in lower:
                p[L[k]] += 0.10 / len(lower)
            if self.target_weight > 0:
                p[self.target] += self.target_weight
            return (p / p.sum()).tolist()
        a = self.level
        mix = [(a + 1, 0.30), (a + 2, 0.20), (a, 0.20), (a - 1, 0.10), (self.target, 0.10)]
        for lvl, w in mix:
            if 0 <= lvl <= self.target:
                p[lvl] += w
        lower = list(range(0, max(0, a - 1)))
        for lvl in lower:
            p[lvl] += 0.10 / len(lower)
        return (p / p.sum()).tolist()

    def eval_probs(self):
        """Ascension mix for the greedy evaluation runs: the next level to unlock, plus the target."""
        p = np.zeros(self.target + 1)
        nxt = self.next_level()
        p[nxt] += self.eval_next_share
        p[self.target] += 1.0 - self.eval_next_share
        return (p / p.sum()).tolist()

    def score(self) -> float:
        """Progress measure for picking the best checkpoint: a* plus the win rate one level above it."""
        if not self.enabled:
            return self.win_rate(self.target)[0]
        nxt = self.next_level()
        return self.level + self.win_rate(nxt)[0]

    def state_dict(self):
        return {"level": self.level, "hist": {a: list(h) for a, h in self.hist.items()}}

    def load_state_dict(self, st):
        if not st:
            return
        self.level = int(st.get("level", self.level))
        for a, h in st.get("hist", {}).items():
            a = int(a)
            if a in self.hist:
                self.hist[a].extend(h)
