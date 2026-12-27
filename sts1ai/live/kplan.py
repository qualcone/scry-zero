"""k@N planner for live play: run N rollouts from the same run seed in the simulator, pick a winning
route, and feed that route's actions to the real game while its states match.

Semantics of k@N (same convention as the offline pass@k test):
  * path 0 is greedy (argmax), paths 1..N-1 sample from the policy's action distribution;
  * all N paths start from the same (seed, ascension, character) and use the live env's settings;
  * no branching, no reseeding: every path is an ordinary full run;
  * if any path wins, the first winning one (greedy first) becomes the plan;
  * during real play each decision looks up the current state in the plan by a state signature
    (scalars from info() + hand/select card tokens); an auto-resolved screen in the bridge is skipped
    because the lookup searches a small forward window.  Any mismatch aborts the plan and the live
    policy falls back to its normal online greedy/sampled action.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

# Order of the tuple returned by state_sig(); keep in sync with _sig_from_env / _sig_from_values.
# NOTE: only fields that the live bridge rebuilds faithfully are used: battles_won/bosses_won/
# encounter are not restored by StateConverter, and the live env's gc.screenState is INVALID during
# combat while the offline env keeps BATTLE there, so `screen` is only used outside battle.
_SIG_KEYS = ("act", "floor", "hp", "max_hp", "gold", "deck_size", "in_battle",
             "screen", "turn", "battle_hp", "monster_hp", "monster_max_hp", "outcome")
_SEARCH_WINDOW = 64


def _battle_screen_index():
    from sts1ai.workers import BATTLE_SCREEN
    return BATTLE_SCREEN


def state_sig(env) -> tuple:
    """Compact deterministic signature of an env state (works for offline and live-mirrored envs)."""
    import sts_env
    info = env.info()
    groups = sts_env.CARD_GROUPS
    hand_g = groups.get("hand", 2)
    sel_g = groups.get("select", 6)
    t, _ = env.cards()
    in_battle = bool(info.get("in_battle", False))
    parts = []
    for k in _SIG_KEYS:
        v = info.get(k, -1)
        try:
            parts.append(int(v))
        except (TypeError, ValueError):
            parts.append(-1)
    if in_battle:
        # screen: the live env is rebuilt as INVALID during combat while the offline env keeps BATTLE;
        # gc.curHp (hp) lags behind bc.player.curHp in the offline env until the fight ends, while the
        # live env rebuilds gc.curHp from the game JSON every decision -> use battle_hp for both.
        parts[_SIG_KEYS.index("screen")] = -1
        parts[_SIG_KEYS.index("hp")] = parts[_SIG_KEYS.index("battle_hp")]
    hand = tuple(sorted(int(x) for x in t[t[:, 1] == hand_g, 0] if int(x) > 0))
    sel = tuple(sorted(int(x) for x in t[t[:, 1] == sel_g, 0] if int(x) > 0))
    return tuple(parts) + (hand, sel)


@dataclass
class Plan:
    k: int
    seed: int
    asc: int
    chosen: int = -1                # index of the rollout whose route is used (-1 = no winning rollout)
    actions: list[int] = field(default_factory=list)
    sigs: list[tuple] = field(default_factory=list)
    outcomes: list[dict] = field(default_factory=list)   # per rollout: won, floor, steps
    elapsed: float = 0.0

    @property
    def has_route(self) -> bool:
        return self.chosen >= 0 and len(self.actions) > 0


@torch.no_grad()
def plan_run(net, dev, seed: int, asc: int, k: int = 8, multi_pick: bool = False,
             max_decisions: int = 40000, verbose: bool = False) -> Plan:
    """Run k rollouts from (seed, asc) and build the plan from the first winning one."""
    import sts_env
    from sts1ai.live.kplan import _battle_screen_index

    t0 = time.time()
    k = max(1, int(k))
    bs = _battle_screen_index()
    envs = []
    for _ in range(k):
        e = sts_env.Env()
        e.multi_pick = bool(multi_pick)
        e.reset(int(seed), int(asc))
        envs.append(e)
    traj: list[list[int]] = [[] for _ in range(k)]
    sigs: list[list[tuple]] = [[] for _ in range(k)]
    active = list(range(k))
    steps = 0
    while active and steps < max_decisions:
        obs = np.stack([envs[i].obs() for i in active])
        cs = [envs[i].cards() for i in active]
        tok = np.stack([c[0] for c in cs])
        tokf = np.stack([c[1] for c in cs])
        mask = np.stack([envs[i].mask() for i in active]).astype(bool)
        o = torch.from_numpy(obs).to(dev)
        lg, _ = net(o, torch.from_numpy(tok).to(dev), torch.from_numpy(tokf).to(dev),
                     torch.from_numpy(mask).to(dev), o[:, bs] > 0.5)
        lg = lg.float().masked_fill(~torch.from_numpy(mask).to(dev), -1e9)
        greedy = lg.argmax(-1)
        probs = torch.softmax(lg, -1)
        sampled = torch.distributions.Categorical(probs=probs).sample()
        acts = []
        for j, i in enumerate(active):
            sigs[i].append(state_sig(envs[i]))
            a = int(greedy[j]) if i == 0 else int(sampled[j])
            acts.append(a)
            traj[i].append(a)
        nxt = []
        for j, i in enumerate(active):
            envs[i].step(acts[j])
            if not envs[i].done():
                nxt.append(i)
        active = nxt
        steps += 1

    outcomes = []
    for i in range(k):
        done = bool(envs[i].done())
        info = envs[i].info()
        outcomes.append({
            "won": bool(envs[i].won()) if done else False,
            "floor": int(info.get("floor", 0)),
            "steps": len(traj[i]),
            "completed": done,
        })
    chosen = -1
    for i in range(k):
        if outcomes[i]["won"]:
            chosen = i
            break
    plan = Plan(k=k, seed=int(seed), asc=int(asc), chosen=chosen,
                actions=traj[chosen] if chosen >= 0 else [],
                sigs=sigs[chosen] if chosen >= 0 else [],
                outcomes=outcomes, elapsed=time.time() - t0)
    if verbose:
        wins = sum(1 for o in outcomes if o["won"])
        print(f"[k@{k}] planner {plan.elapsed:.1f}s seed={seed} A{asc}: {wins}/{k} won "
              f"(greedy {'win' if outcomes[0]['won'] else 'loss'}, floors {[o['floor'] for o in outcomes]}), "
              f"chosen route #{chosen} steps={len(plan.actions)}", flush=True)
    return plan


class PlanFollower:
    """Follow the chosen plan route; tolerate the live bridge's screen-flow differences.

    The real game (through CommunicationMod) sometimes splits / reorders screens compared with the plain
    simulator (notably COMBAT_REWARD: the bridge strips card rewards from the reward list and opens a
    separate CARD_REWARD screen, while the simulator picks the card on the REWARDS screen).  So:
      * look for a plan step whose state signature matches AND whose action is legal in the live env;
      * if a matching step's action is illegal (or nothing matches for a few decisions), let the online
        policy make that decision and keep searching for a later state where the plan re-synchronises;
      * give up only after max_misses consecutive live decisions without a planned action.
    """

    def __init__(self, plan: Optional[Plan] = None, on_event=None, max_misses: int = 24):
        self.plan = plan if (plan is not None and plan.has_route) else None
        self.pos = 0
        self.abort_reason: Optional[str] = None
        self.on_event = on_event
        self.matched = 0
        self.misses = 0
        self.resyncs = 0
        self.skips = 0
        self.max_misses = int(max_misses)
        self.detail = None

    @property
    def active(self) -> bool:
        return self.plan is not None and self.abort_reason is None

    def _emit(self, ev: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
            ev = {"t": "plan_abort", "reason": reason, "pos": self.pos,
                  "route": self.plan.chosen if self.plan else -1,
                  "matched": self.matched, "resyncs": self.resyncs, "skips": self.skips}
            if self.detail:
                ev["detail"] = self.detail
            self._emit(ev)

    def pick(self, env, mask: Optional[np.ndarray] = None) -> Optional[int]:
        if not self.active:
            return None
        plan = self.plan
        sig = state_sig(env)
        lo = self.pos
        hi = min(len(plan.sigs), lo + _SEARCH_WINDOW)
        illegal_j = None
        hit = None
        for j in range(lo, hi):
            if plan.sigs[j] == sig:
                a = int(plan.actions[j])
                if mask is not None and not bool(mask[a]):
                    if illegal_j is None:
                        illegal_j = (j, a)
                    continue
                hit = (j, a)
                break
        if hit is not None:
            j, a = hit
            if self.misses > 0 or j != lo:
                self.resyncs += 1
            self.pos = j + 1
            self.misses = 0
            self.matched += 1
            return a
        # No legal planned action for this live state: let the online policy act on it.
        if illegal_j is not None and illegal_j[0] >= self.pos:
            self.skips += 1
            self.pos = illegal_j[0] + 1
            self.detail = {"skipped_step": illegal_j[0], "planned_action": illegal_j[1],
                           "got": list(sig[:-2])}
        first_miss = self.misses == 0
        self.misses += 1
        if first_miss:
            self._emit({"t": "plan_skip", "pos": self.pos, "misses": self.misses,
                        "route": plan.chosen, "got": list(sig[:-2])})
        if self.misses > self.max_misses:
            wants = [list(plan.sigs[j][:-2]) for j in range(lo, min(lo + 3, len(plan.sigs)))]
            self.detail = {"got": list(sig[:-2]), "got_hand": list(sig[-2]), "want": wants,
                           "want_hand": [list(plan.sigs[j][-2]) for j in range(lo, min(lo + 3, len(plan.sigs)))]}
            self.abort(f"no matching planned state for {self.misses} live decisions")
        return None
