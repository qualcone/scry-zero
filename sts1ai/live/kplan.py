"""k@N planner for live play: run N rollouts from the same run seed in the simulator, pick a winning
route, and feed that route's actions to the real game while its states match.

Semantics of k@N (same convention as the offline pass@k test):
  * path 0 is greedy (argmax), paths 1..N-1 sample from the policy's action distribution;
  * all N paths start from the same (seed, ascension, character) and use the live env's settings;
  * no branching, no reseeding: every path is an ordinary full run;
  * as soon as any path wins, all remaining unfinished paths stop early and that winning
    route becomes the plan (no need to simulate the rest once a winner is found);
  * during real play each decision looks up the current state in the plan by a state signature
    (scalars from info() + hand/select card tokens); an auto-resolved screen in the bridge is skipped
    because the lookup searches a small forward window.  Any mismatch aborts the plan and the live
    policy falls back to its normal online greedy/sampled action.
"""
from __future__ import annotations

import secrets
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
    action_cards: list[int] = field(default_factory=list)  # target card_id for hand/select actions (0 otherwise)
    outcomes: list[dict] = field(default_factory=list)   # per rollout: won, floor, steps
    elapsed: float = 0.0

    @property
    def has_route(self) -> bool:
        return self.chosen >= 0 and len(self.actions) > 0


def _action_target_card(tok: np.ndarray, a: int) -> int:
    """Return the card_id targeted by a hand-play (0..49) or select-card (81..176) action."""
    if 0 <= a < 50:
        slot = a // 5
        cards = [int(x) for x in tok[tok[:, 1] == 2, 0] if int(x) > 0]
        return cards[slot] if slot < len(cards) else 0
    if 81 <= a < 177:
        slot = a - 81
        cards = [int(x) for x in tok[tok[:, 1] == 6, 0] if int(x) > 0]
        return cards[slot] if slot < len(cards) else 0
    return 0


def _remap_action_by_card(env, a: int, want_card: int, mask: Optional[np.ndarray]) -> int:
    """Remap hand-play or select-card slot when live card order differs from simulator order."""
    if want_card <= 0:
        return a
    t, _ = env.cards()
    if 0 <= a < 50:
        slot = a // 5
        tgt = a % 5
        cards = [int(x) for x in t[t[:, 1] == 2, 0] if int(x) > 0]
        if slot < len(cards) and cards[slot] == want_card and (mask is None or bool(mask[a])):
            return a
        for idx, cid in enumerate(cards):
            na = idx * 5 + tgt
            if cid == want_card and na < 50 and (mask is None or bool(mask[na])):
                return na
        return a
    if 81 <= a < 177:
        slot = a - 81
        cards = [int(x) for x in t[t[:, 1] == 6, 0] if int(x) > 0]
        if slot < len(cards) and cards[slot] == want_card and (mask is None or bool(mask[a])):
            return a
        for idx, cid in enumerate(cards):
            na = 81 + idx
            if cid == want_card and na < 177 and (mask is None or bool(mask[na])):
                return na
        return a
    return a


@torch.no_grad()
def plan_run(net, dev, seed: int, asc: int, k: int = 8, multi_pick: bool = False,
             max_decisions: int = 40000, verbose: bool = False, progress_cb=None,
             use_graph: bool = True) -> Plan:
    """Run k rollouts from (seed, asc) and build the plan from the first winning one."""
    import sts_env
    from sts1ai.live.kplan import _battle_screen_index
    from sts1ai.live.fastplan import get_plan_net

    t0 = time.time()
    k = max(1, int(k))
    net_run = get_plan_net(net, dev, k, use_graph=use_graph)
    bs = _battle_screen_index()
    envs = []
    for _ in range(k):
        e = sts_env.Env()
        e.multi_pick = bool(multi_pick)
        e.reset(int(seed), int(asc))
        envs.append(e)
    traj: list[list[int]] = [[] for _ in range(k)]
    sigs: list[list[tuple]] = [[] for _ in range(k)]
    acards: list[list[int]] = [[] for _ in range(k)]
    active = list(range(k))
    steps = 0
    while active and steps < max_decisions:
        obs = np.stack([envs[i].obs() for i in active])
        cs = [envs[i].cards() for i in active]
        tok = np.stack([c[0] for c in cs])
        tokf = np.stack([c[1] for c in cs])
        mask = np.stack([envs[i].mask() for i in active]).astype(bool)
        o = torch.from_numpy(obs).to(dev)
        lg, _ = net_run(o, torch.from_numpy(tok).to(dev), torch.from_numpy(tokf).to(dev),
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
            acards[i].append(_action_target_card(cs[j][0], a))
        nxt = []
        won_now = False
        for j, i in enumerate(active):
            if won_now:
                break
            envs[i].step(acts[j])
            if envs[i].done():
                if envs[i].won():
                    won_now = True
            else:
                nxt.append(i)
        # Early stop: one winning route is enough; cancel all remaining unfinished paths.
        active = nxt if not won_now else []
        steps += 1
        if progress_cb is not None and (steps % 20 == 0 or not active):
            try:
                progress_cb({"steps": steps, "k": k, "done_routes": k - len(active),
                             "active_routes": len(active), "elapsed": time.time() - t0,
                             "early_stop": won_now})
            except Exception:
                pass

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
                action_cards=acards[chosen] if chosen >= 0 else [],
                outcomes=outcomes, elapsed=time.time() - t0)
    if verbose:
        wins = sum(1 for o in outcomes if o["won"])
        early_tag = " [early-stop at first win]" if wins > 0 and any(not o["completed"] for o in outcomes) else ""
        print(f"[k@{k}] planner {plan.elapsed:.1f}s seed={seed} A{asc}: {wins}/{k} won{early_tag} "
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

    def __init__(self, plan: Optional[Plan] = None, on_event=None, max_misses: int = 24, trace=None):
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
        self.trace = trace
        self.last_matched = None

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

    def pick(self, env, mask: Optional[np.ndarray] = None, ctx: Optional[dict] = None) -> Optional[int]:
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
                want_card = int(plan.action_cards[j]) if j < len(plan.action_cards) else 0
                if want_card > 0:
                    a = _remap_action_by_card(env, a, want_card, mask)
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
            self.last_matched = {"pos": j, "action": a, "floor": int(env.info().get("floor", -1)),
                                 "in_battle": bool(env.info().get("in_battle", False))}
            return a
        # No legal planned action for this live state: let the online policy act on it.
        if illegal_j is not None and illegal_j[0] >= self.pos:
            self.skips += 1
            self.pos = illegal_j[0] + 1
            self.detail = {"skipped_step": illegal_j[0], "planned_action": illegal_j[1],
                           "got": list(sig[:-2])}
        first_miss = self.misses == 0
        self.misses += 1

        # Rich divergence record for simulator debugging (best-effort, never blocks policy).
        try:
            from sts1ai.live.divergence import snapshot_state, describe_action, diff_states, format_diffs
            live_st = snapshot_state(env, ctx)
            best = None
            for j in range(lo, hi):
                d = diff_states(live_st, plan.sigs[j])
                scalar_n = sum(1 for k in d if k != "hand")
                score = scalar_n * 10 + sum(len(v) for k, v in d.items() if k == "hand") + (len(d) - scalar_n)
                cand = (score, j, d)
                if best is None or cand[0] < best[0]:
                    best = cand
            nearest = None
            if best is not None:
                _, jb, dj = best
                nearest = {"pos": jb, "action": int(plan.actions[jb]),
                           "action_desc": describe_action(int(plan.actions[jb]), env),
                           "n_diff_fields": len(dj), "diffs": dj,
                           "diff_text": format_diffs(dj)}
            want0 = None
            if lo < len(plan.sigs):
                want0 = {"pos": lo, "action": int(plan.actions[lo]),
                         "action_desc": describe_action(int(plan.actions[lo]), env),
                         "sigs_fields": {k: plan.sigs[lo][i] for i, k in enumerate(
                             ("act", "floor", "hp", "max_hp", "gold", "deck_size", "in_battle",
                              "screen", "turn", "battle_hp", "monster_hp", "monster_max_hp", "outcome"))},
                         "hand": [int(x) for x in plan.sigs[lo][-2]]}
            plan_next = [{"pos": j, "action": int(plan.actions[j]),
                          "action_desc": describe_action(int(plan.actions[j]), env),
                          "floor": plan.sigs[j][1]}
                         for j in range(lo, min(lo + 3, len(plan.sigs)))]
            full_div = {
                "t": "plan_divergence_detail",
                "plan_pos": lo, "misses": self.misses, "max_misses": self.max_misses,
                "route": plan.chosen, "illegal_j": list(illegal_j) if illegal_j else None,
                "last_matched": self.last_matched, "live": live_st, "want": want0,
                "nearest": nearest, "plan_next": plan_next,
            }
            # Emit into policy-*.jsonl via _on_plan_event and write to divergence-<seed>.jsonl.
            self._emit({"t": "plan_div", "pos": lo, "misses": self.misses, "route": plan.chosen,
                        "live": live_st, "last_matched": self.last_matched,
                        "want_action": want0, "nearest": nearest})
            if self.trace is not None:
                self.trace.write_divergence(full_div)
            if first_miss:
                lm = self.last_matched or {}
                print(f"[计划断点记录] 首次失配：真机第 {live_st.get('floor')} 层 "
                      f"{live_st.get('ctx_screen') or live_st.get('screen_code')} "
                      f"(能量 {live_st.get('energy')}, HP {live_st.get('hp')}, 手牌 {live_st.get('hand')})；"
                      f"计划第 {lo} 步期望 {want0['action_desc'] if want0 else '无'}；"
                      f"最后命中计划步 #{lm.get('pos')} (a={lm.get('action')}, floor={lm.get('floor')})；"
                      f"最接近候选 #{nearest['pos'] if nearest else -1}: "
                      f"{nearest['diff_text'] if nearest else '无'}", flush=True)
        except Exception:
            pass

        if first_miss:
            self._emit({"t": "plan_skip", "pos": self.pos, "misses": self.misses,
                        "route": plan.chosen, "got": list(sig[:-2])})
        if self.misses > self.max_misses:
            wants = [list(plan.sigs[j][:-2]) for j in range(lo, min(lo + 3, len(plan.sigs)))]
            self.detail = {"got": list(sig[:-2]), "got_hand": list(sig[-2]), "want": wants,
                           "want_hand": [list(plan.sigs[j][-2]) for j in range(lo, min(lo + 3, len(plan.sigs)))]}
            self.abort(f"no matching planned state for {self.misses} live decisions")
        return None


@torch.no_grad()
def replan_from_snapshot(net, dev, snap, k: int = 8, multi_pick: bool = False,
                         seed: Optional[int] = None, max_decisions: int = 40000,
                         verbose: bool = False, progress_cb=None,
                         use_graph: bool = True) -> Plan:
    """Run k fresh rollouts (1 greedy + k-1 sampled) starting from a mid-run snapshot.

    Uses simulator practice kind 4 ("rest of the run"), which advances normally to run end
    and looks like an ordinary full run in observations. All k paths share the snapshot state
    and the same freshly seeded RNG stream (`seed`); no branching and no per-path reseeding.
    `snap` should be taken at a map decision (`env.snapshot()` on the MAP screen).
    """
    import sts_env
    from sts1ai.live.fastplan import get_plan_net
    t0 = time.time()
    k = max(1, int(k))
    net_run = get_plan_net(net, dev, k, use_graph=use_graph)
    if seed is None:
        seed = int(secrets.randbits(63))
    seed = int(seed) & 0x7FFFFFFFFFFFFFFF
    bs = _battle_screen_index()
    envs = []
    start_floor = -1
    start_asc = 0
    for _ in range(k):
        e = sts_env.Env()
        e.multi_pick = bool(multi_pick)
        if not e.reset_practice(snap, 4, seed, False, True):
            raise RuntimeError("reset_practice(kind=4) rejected live map snapshot")
        if start_floor < 0:
            info0 = e.info()
            start_floor = int(info0.get("floor", 0))
            start_asc = int(info0.get("ascension", 0))
        envs.append(e)

    traj: list[list[int]] = [[] for _ in range(k)]
    sigs: list[list[tuple]] = [[] for _ in range(k)]
    acards: list[list[int]] = [[] for _ in range(k)]
    active = list(range(k))
    steps = 0
    while active and steps < max_decisions:
        obs = np.stack([envs[i].obs() for i in active])
        cs = [envs[i].cards() for i in active]
        tok = np.stack([c[0] for c in cs])
        tokf = np.stack([c[1] for c in cs])
        mask = np.stack([envs[i].mask() for i in active]).astype(bool)
        o = torch.from_numpy(obs).to(dev)
        lg, _ = net_run(o, torch.from_numpy(tok).to(dev), torch.from_numpy(tokf).to(dev),
                         torch.from_numpy(mask).to(dev), o[:, bs] > 0.5)
        lg = lg.float().masked_fill(~torch.from_numpy(mask).to(dev), -1e9)
        greedy = lg.argmax(-1)
        probs = torch.softmax(lg, -1)
        sampled = torch.distributions.Categorical(probs=probs).sample()
        nxt = []
        won_now = False
        for j, i in enumerate(active):
            if won_now:
                break
            sigs[i].append(state_sig(envs[i]))
            a = int(greedy[j]) if i == 0 else int(sampled[j])
            traj[i].append(a)
            acards[i].append(_action_target_card(cs[j][0], a))
            envs[i].step(a)
            if envs[i].done():
                if envs[i].won():
                    won_now = True
            else:
                nxt.append(i)
        # Early stop: one winning route is enough; cancel all remaining unfinished paths.
        active = nxt if not won_now else []
        steps += 1
        if progress_cb is not None and (steps % 20 == 0 or not active):
            try:
                progress_cb({"steps": steps, "k": k, "done_routes": k - len(active),
                             "active_routes": len(active), "elapsed": time.time() - t0,
                             "early_stop": won_now})
            except Exception:
                pass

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
    plan = Plan(k=k, seed=seed, asc=start_asc, chosen=chosen,
                actions=traj[chosen] if chosen >= 0 else [],
                sigs=sigs[chosen] if chosen >= 0 else [],
                action_cards=acards[chosen] if chosen >= 0 else [],
                outcomes=outcomes, elapsed=time.time() - t0)
    if verbose:
        wins = sum(1 for o in outcomes if o["won"])
        early_tag = " [一通关即提前停止]" if wins > 0 and any(not o["completed"] for o in outcomes) else ""
        print(f"[k@{k}] 重推演(从第 {start_floor} 层起) {plan.elapsed:.1f}s: {wins}/{k} 路通关{early_tag} "
              f"(greedy {'win' if outcomes[0]['won'] else 'loss'}, floors {[o['floor'] for o in outcomes]}), "
              f"chosen route #{chosen} steps={len(plan.actions)}", flush=True)
    return plan
