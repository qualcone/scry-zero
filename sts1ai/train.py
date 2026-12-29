"""PPO trainer (synchronous rollouts, GPU batched inference, auto resume).

python -m sts1ai.train --config configs/a20.yaml [--workers 12] [--envs-per-worker 32] [--fresh]
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")  # Windows: OpenBLAS otherwise pre-commits ~600 MB per process

import argparse
import collections
import contextlib
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
_GN_DEBUG = float(os.environ.get("STS1AI_GN_DEBUG", "0") or 0)
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sts1ai.env as E
from sts1ai.curriculum import Curriculum
from sts1ai.explore import RareExplorer
from sts1ai.checkpoint import CheckpointManager, rng_state, set_rng_state
from sts1ai.model import build_model
from sts1ai.optim import Muon, build_optimizers, is_muon_param, muon_summary
from sts1ai.surgery import load_net, expand_candidate_moments
from sts1ai.workers import CUT_DAMAGE, NO_RUN_WIN, AUX_CUT, AUX_NAMES, BATTLE_SCREEN, N_AUX, WorkerPool, eval_slots, dead_seed_slots
from sts1ai.sil import SILBuffer, imitation_loss
from sts1ai.episode_groups import Groups, prepare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def host_conditions(actor, obs_np, mask_np, lay):
    dc = sc = ec = None
    if actor.draft_head:
        r0 = lay["rw_card"]
        m = mask_np != 0
        dc = ((obs_np[:, actor.rw_screen] > 0.5)
              & m[:, r0:r0 + 20].any(1)
              & (~m[:, lay["rw_gold"]])
              & (~m[:, lay["rw_relic"]:lay["rw_skip"]].any(1)))
    if actor.shop_head:
        sc = obs_np[:, actor.shop_screen] > 0.5
    if actor.event_head:
        ec = (obs_np[:, actor.event_screen] > 0.5) & (obs_np[:, actor.event_start + 5] < 0.5)
    return dc, sc, ec


import threading
_PRE_IDX_TLS = threading.local()

def make_pre_idx(conds, dev, rows=None):
    """(d_idx, s_idx, e_idx) long index tensors for the rows selected by `conds` (optionally restricted /
    reordered by `rows`, positions into the batch); None where a head has no rows. Reuses a per-thread
    pinned host staging buffer to avoid per-step cudaHostAlloc overhead."""
    use_pin = dev.type == "cuda"
    buf = getattr(_PRE_IDX_TLS, "buf", None) if use_pin else None
    out = []
    for i, c in enumerate(conds):
        if c is None:
            out.append(None)
            continue
        a = np.flatnonzero(c if rows is None else c[rows])
        n = a.size
        if n == 0:
            out.append(None)
            continue
        if use_pin:
            if buf is None or buf.shape[1] < n:
                buf = torch.empty((3, max(512, n)), dtype=torch.long, pin_memory=True)
                _PRE_IDX_TLS.buf = buf
            slot = buf[i, :n]
            slot.copy_(torch.from_numpy(a))
            out.append(slot.to(dev, non_blocking=True))
        else:
            out.append(torch.from_numpy(a).to(dev))
    return tuple(out)


def supports_pre_idx(net):
    from inspect import signature
    return "pre_idx" in signature(net.forward).parameters


def rollout_kwargs(conds, dev, rows=None):
    return {} if conds is None else {"pre_idx": make_pre_idx(conds, dev, rows)}


def foreground_compile(fn):
    # Keep Dynamo entirely off the prefetch thread, including unseen shapes.
    # Both callables read the same parameters after load_state_dict.
    import threading
    owner = threading.current_thread()
    compiled = torch.compile(fn, dynamic=True)

    def dispatch(*args, **kwargs):
        target = compiled if threading.current_thread() is owner else fn
        return target(*args, **kwargs)

    return dispatch


def compile_rollout_parts(net, role, compact_cfg):
    is_learner = role == "learner"
    compile_fn = (lambda fn: torch.compile(fn, dynamic=True)) if is_learner else foreground_compile

    def compile_module(module):
        if is_learner:
            module.compile(dynamic=True)
        else:
            module.forward = foreground_compile(module.forward)

    if compact_cfg and hasattr(net, "_blocks_core") and getattr(net, "loop_n", 0) == 0:
        if role == "learner":
            net._compact_blocks = True
        compile_module(net.obs_mlp)
        compile_module(net.trunk)
        if getattr(net, "last_block_modality_ffn", False):
            net._mod_split_compiled = True
            net._blocks_pre_mod_run = compile_fn(net._blocks_pre_mod_core)
            net._last_mod_ffn_run = compile_fn(net._last_mod_ffn_core)
        else:
            net._blocks_run = compile_fn(net._blocks_core)
        # Small mixed-version batches exhausted Dynamo guards for candidate_logits.
        if is_learner and hasattr(net, "candidate_logits"):
            net.candidate_logits = compile_fn(net.candidate_logits)
        tag = "compact+fused" if role == "learner" else "fused"
        candidate_mode = "compiled" if is_learner else "eager"
        print(f"[compile] {role}: Plan F ({tag} {len(net.blocks)} blocks, obs_mlp, trunk, candidate_logits={candidate_mode}, dynamic=True)", flush=True)
    else:
        for module in (net.obs_mlp, net.trunk, *net.blocks):
            compile_module(module)
        print(f"[compile] {role}: obs_mlp, trunk, {len(net.blocks)} blocks (dynamic=True)", flush=True)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bucket_chunks(lens_sorted, budget, max_chunks=3, overhead_tokens=180_000, extra_tokens=1):
    """Cut a length-sorted list into contiguous chunks, only when it pays off.

    Cost of a chunk ~ size * L * (1 + L/64) (attention grows faster than linearly with length L = its
    longest member + extra_tokens) plus a fixed per-chunk overhead. Cut points are tried at length
    quantiles (so a long tail gets its own chunk); the cheapest combination of up to max_chunks chunks
    wins. Any chunk still above the memory budget (size * L tokens) is then split evenly. Short,
    uniform lengths -> one chunk, i.e. no slowdown."""
    import itertools
    n = len(lens_sorted)
    if n == 0:
        return []

    def cost(chunks):
        c = 0.0
        for b, e in chunks:
            L = lens_sorted[e - 1] + extra_tokens
            c += (e - b) * L * (1 + L / 64)
        return c + len(chunks) * overhead_tokens

    qs = (0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995)
    cand = sorted({int(n * q) for q in qs if 16 <= int(n * q) <= n - 16})
    best = [(0, n)]
    best_cost = cost(best)
    for k in range(1, max_chunks):
        for cuts in itertools.combinations(cand, k):
            pts = [0, *cuts, n]
            chunks = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
            c = cost(chunks)
            if c < best_cost:
                best, best_cost = chunks, c
    out = []
    for b, e in best:
        per = max(1, budget // (lens_sorted[e - 1] + extra_tokens))
        if e - b <= per:
            out.append((b, e))
        else:
            parts = -(-(e - b) // per)
            step = -(-(e - b) // parts)
            out.extend((i, min(e, i + step)) for i in range(b, e, step))
    return out


def auxiliary_loss(pred, target, no_win):
    # Zero only the missing win residual. Keep other channels at their original scale.
    delta = pred - target
    win = delta[:, 0].masked_fill(no_win, 0.0)
    return 0.5 * (win.square().sum() + delta[:, 1:].square().sum()) / delta.numel()


def lambda_returns(rew, done, pred, last_pred, lam, cut=None, cut_ch=None):
    """TD(lambda) returns, gamma = 1, for [T, N, K] reward channels bootstrapped from the heads' own
    predictions (aux heads): target_t = r_t + (1-d_t) * ((1-lam) * pred_{t+1} + lam * target_{t+1}).
    lam: scalar or [K]; cut [T, N]: extra chain ends for channel cut_ch (fight ends for the damage head)."""
    T, N, K = rew.shape
    lam = np.broadcast_to(np.asarray(lam, np.float32), (K,))
    out = np.zeros_like(rew)
    nxt_t = last_pred.astype(np.float32).copy()
    nxt_p = last_pred.astype(np.float32).copy()
    for t in range(T - 1, -1, -1):
        nd = np.repeat((1.0 - done[t])[:, None], K, 1)
        if cut is not None:
            nd[:, cut_ch] *= 1.0 - cut[t]
        out[t] = rew[t] + nd * ((1 - lam) * nxt_p + lam * nxt_t)
        nxt_t, nxt_p = out[t], pred[t]
    return out


def compute_advantages(rew, done, val, ib, last_val, lam, lam_combat=None, lam_combat_cross=None):
    """Two advantage chains (AlphaDefect DR #65), gamma = 1.
    combat steps: per-step GAE; when lam_combat_cross is set, uses lam_combat inside a battle
    (ib[t] & ib[t+1]) and lam_combat_cross at battle exit (ib[t] & ~ib[t+1]) to bootstrap cleanly
    on post-battle V without leaking cross-battle run noise.
    out-of-combat steps: GAE along out-of-combat decisions only; rewards between two such
    decisions are folded into the earlier one."""
    T, N = rew.shape
    lc = lam if lam_combat is None else float(lam_combat)
    adv_c = np.zeros((T, N), np.float32)
    nextA = np.zeros(N, np.float32)
    nextV = last_val.astype(np.float32).copy()
    next_ib = np.ones(N, dtype=bool)
    for t in range(T - 1, -1, -1):
        nd = 1.0 - done[t]
        delta = rew[t] + nd * nextV - val[t]
        if lam_combat_cross is None:
            lam_t = lc
        else:
            lam_t = np.where(ib[t] & next_ib, lc, float(lam_combat_cross))
        nextA = delta + lam_t * nd * nextA
        adv_c[t] = nextA
        nextV = val[t]
        next_ib = ib[t]

    adv_m = np.zeros((T, N), np.float32)
    nextV = last_val.astype(np.float32).copy()
    nextA = np.zeros(N, np.float32)
    acc = np.zeros(N, np.float32)
    for t in range(T - 1, -1, -1):
        d = done[t].astype(bool)
        nextV[d] = 0.0
        nextA[d] = 0.0
        acc[d] = 0.0
        acc += rew[t]
        m = ~ib[t]
        A = acc + nextV - val[t] + lam * nextA
        adv_m[t, m] = A[m]
        nextV[m] = val[t, m]
        nextA[m] = A[m]
        acc[m] = 0.0
    return np.where(ib, adv_c, adv_m)


BOSS_FLOORS = {16: 1, 33: 2, 50: 3, 51: 3, 55: 4, 56: 4}   # act 3 at A20 has a second boss on floor 51 -> Heart on 56
BOSS_MIN_FLOOR = {1: 16, 2: 33, 3: 50, 4: 55}
ACT_FLOOR_RANGES = {1: (1, 16), 2: (17, 33), 3: (34, 51), 4: (52, 60)}


def practice_act_weights(runs, base_w: dict, ac: dict):
    """Gentle dynamic act_weights for general practice (elite / hallway / rest-of-act).
    Blends base_w with conditional per-act failure rate in recent full runs:
      raw[a] = (1 - strength) * base[a] + strength * fail_share[a]
    Unreached acts (< min_reach) keep base[a]; per-act bounds prevent starvation or domination."""
    lost = [fl for fl, won in runs if not won]
    if len(lost) < int(ac.get("min_deaths", 300)):
        return None
    min_reach = int(ac.get("min_reach", 30))
    strength = min(1.0, max(0.0, float(ac.get("strength", 0.6))))
    base = {a: float(base_w.get(a, base_w.get(str(a), 0.0))) for a in (1, 2, 3, 4)}
    bsum = sum(base.values())
    if bsum <= 0:
        return None
    base = {a: v / bsum for a, v in base.items()}
    fail = {}
    for a, (lo_fl, hi_fl) in ACT_FLOOR_RANGES.items():
        reached = sum(int(fl) >= lo_fl for fl, _ in runs)
        if reached >= max(1, min_reach):
            died = sum((not won) and lo_fl <= int(fl) <= hi_fl for fl, won in runs)
            fail[a] = (died + 1.0) / (reached + 2.0)
    if len(fail) < 2:
        return None
    ftot = sum(fail.values())
    avail_budget = sum(base[a] for a in fail)
    raw = {}
    for a in (1, 2, 3, 4):
        if a in fail:
            f_share = avail_budget * (fail[a] / ftot)
            raw[a] = (1.0 - strength) * base[a] + strength * f_share
        else:
            raw[a] = base[a]
    bounds = ac.get("bounds") or {}
    b_map = {}
    for a in (1, 2, 3, 4):
        b = bounds.get(a, bounds.get(str(a)))
        b_map[a] = (float(b[0]), float(b[1])) if (b is not None and len(b) == 2) else (0.0, 1.0)
    # exact bounded-simplex projection: clamp then redistribute residual among unclamped acts
    for _ in range(8):
        for a in (1, 2, 3, 4):
            lo, hi = b_map[a]
            raw[a] = min(hi, max(lo, raw[a]))
        diff = 1.0 - sum(raw.values())
        if abs(diff) < 1e-6:
            break
        free = [a for a in (1, 2, 3, 4) if (diff > 0 and raw[a] < b_map[a][1] - 1e-9)
                or (diff < 0 and raw[a] > b_map[a][0] + 1e-9)]
        if not free:
            break
        fsum = sum(raw[a] for a in free)
        for a in free:
            raw[a] += diff * (raw[a] / fsum if fsum > 0 else 1.0 / len(free))
    s = sum(raw.values())
    if s <= 0:
        return None
    return {a: round(raw[a] / s, 3) for a in (1, 2, 3, 4)}


def practice_boss_mix(runs, mc: dict, base_w: dict | None = None):
    """Boss share of practice and per-act boss weights from recent full runs.
    runs: list of (floor, won) tuples from completed (non-error, non-truncated) full training runs.
    - Total boss share follows boss deaths / all deaths (clipped to [frac_min, frac_max]).
    - Per-act boss weights follow CONDITIONAL failure rate (lost at act boss / reached act boss),
      NOT raw death counts — otherwise act 1 (reached far more often) starves act 2/3 bosses.
    - When base_w is given (synthetic_cold_start), unreached acts 1-3 keep base_w[a] instead of act_min
      so synthetic Act 2/3 boss practice is never starved during cold start."""
    lost_floors = [fl for fl, won in runs if not won]
    if len(lost_floors) < int(mc.get("min_deaths", 200)):
        return None
    lost_acts = [BOSS_FLOORS.get(int(fl)) for fl in lost_floors]
    n_boss = sum(a is not None for a in lost_acts)
    frac = min(float(mc.get("frac_max", 0.5)), max(float(mc.get("frac_min", 0.15)), n_boss / len(lost_floors)))
    act_w = None
    fail = {}
    # an act whose boss was reached by fewer than min_reach runs keeps only act_min (or base_w under synthetic cold start)
    min_reach = int(mc.get("min_reach", 20))
    for a, bfl in BOSS_MIN_FLOOR.items():
        reached = sum(int(fl) >= bfl for fl, _ in runs)
        if reached >= max(1, min_reach):
            died = sum(x == a for x in lost_acts)
            fail[a] = (died + 1.0) / (reached + 2.0)   # Laplace-smoothed conditional boss failure rate
    tot = sum(fail.values())
    if tot > 0:
        lo = float(mc.get("act_min", 0.05))
        if base_w:
            b = {a: float(base_w.get(a, base_w.get(str(a), 0.0))) for a in (1, 2, 3, 4)}
            bs = sum(b.values()) or 1.0
            b = {a: v / bs for a, v in b.items()}
            raw = {}
            reached_acts = [a for a in (1, 2, 3, 4) if a in fail]
            for a in (1, 2, 3, 4):
                if a not in fail:
                    raw[a] = max(lo, b[a]) if a <= 3 else lo
            rem = max(lo * len(reached_acts), 1.0 - sum(raw.values()))
            for a in reached_acts:
                raw[a] = max(lo, rem * (fail[a] / tot))
        else:
            raw = {a: max(lo, fail.get(a, 0.0) / tot) for a in (1, 2, 3, 4)}
        s = sum(raw.values())
        act_w = {a: round(v / s, 3) for a, v in raw.items()}
    return round(frac, 3), act_w


def macro_entropy_coef(pc, step, start):
    initial = float(pc["ent_macro"])
    schedule = pc.get("ent_macro_anneal")
    if not schedule:
        return initial
    t = min(1., max(0., (step - start) / int(schedule["steps"])))
    return initial + (float(schedule["to"]) - initial) * t


def sil_offsets(start, steps, mb, interval):
    # Global boundaries preserve fractional batches across checkpoints.
    if interval == 0:
        return {0}
    if interval < mb:
        raise ValueError("sil_interval_steps must be >= minibatch or zero")
    return {((end - start - 1) // mb) * mb
            for end in range((start // interval + 1) * interval, start + steps + 1, interval)}


def boss_anneal_reward(win_rate: float, ba: dict, high: float) -> float:
    """Boss reward from the boss win rate of full runs: high at <= win_lo, low at >= win_hi, linear in between."""
    lo_r = float(ba.get("low", ba.get("to", 0.15)))
    w_hi = float(ba.get("win_hi", ba.get("win_rate", 0.9)))
    w_lo = float(ba.get("win_lo", 0.8))
    t = min(1.0, max(0.0, (win_rate - w_lo) / max(1e-6, w_hi - w_lo)))
    return round(high + t * (lo_r - high), 2)


def temp_combat_step(reach_act3: float, cur_t: float, sc: dict) -> float:
    """Monotonic, rate-limited auto-schedule for ppo.temp_combat from greedy Act 3 reach rate.
    Holds `high` at <= reach_lo, glides linearly to `low` at >= reach_hi, never bounces back up."""
    hi = float(sc.get("high", 1.0))
    lo = float(sc.get("low", 0.75))
    r_lo = float(sc.get("reach_lo", 0.15))
    r_hi = float(sc.get("reach_hi", 0.40))
    t = min(1.0, max(0.0, (reach_act3 - r_lo) / max(1e-6, r_hi - r_lo)))
    target = hi + t * (lo - hi)
    if target >= cur_t:
        return round(cur_t, 3)
    max_step = float(sc.get("max_step", 0.02))
    new_t = max(target, cur_t - max_step) if max_step > 0 else target
    new_t = max(lo, round(new_t, 3))
    min_ch = float(sc.get("min_change", 0.01))
    if cur_t - new_t < min_ch - 1e-9 and new_t > lo + 1e-9:
        return round(cur_t, 3)
    return new_t


def practice_fraction_step(reach_act3: float, cur_f: float, sc: dict) -> float:
    """Monotonic, rate-limited auto-schedule for practice.fraction (e.g. cold-start 0.65 -> mid/late 0.35)."""
    hi = float(sc.get("high", 0.65))
    lo = float(sc.get("low", 0.35))
    r_lo = float(sc.get("reach_lo", 0.15))
    r_hi = float(sc.get("reach_hi", 0.40))
    t = min(1.0, max(0.0, (reach_act3 - r_lo) / max(1e-6, r_hi - r_lo)))
    target = hi + t * (lo - hi)
    if target >= cur_f:
        return round(cur_f, 3)
    max_step = float(sc.get("max_step", 0.03))
    new_f = max(target, cur_f - max_step) if max_step > 0 else target
    new_f = max(lo, round(new_f, 3))
    min_ch = float(sc.get("min_change", 0.02))
    if cur_f - new_f < min_ch - 1e-9 and new_f > lo + 1e-9:
        return round(cur_f, 3)
    return new_f

def boss_transfer_rates(boss, win, schedule, elapsed):
    """A20 clears pay Act 3 twice. Transfer only the four main-run kills."""
    steps = int(schedule["steps"])
    frac = float(schedule["fraction"])
    if steps <= 0 or not 0 <= frac <= 1:
        raise ValueError("invalid boss_transfer schedule")
    t = min(1., max(0., elapsed / steps))
    new = dict(boss)
    for act in (1, 2, 3):
        new[act] = boss[act] * (1. - frac * t)
    return new, win + sum(boss[a] - new[a] for a in (1, 2, 3, 3)), t



class ObsStager:
    """Bounded lookahead. The learner consumes rows in the original sorted order."""
    def __init__(self, capacity, width, dev):
        self.dev = dev
        self.copy = torch.cuda.Stream(device=dev)
        self.host = torch.empty((2, capacity, width), dtype=torch.float16, pin_memory=True)
        with torch.cuda.stream(self.copy):
            # Separate tensors prevent the next DMA from bumping the version
            # counter of an input saved for the current autograd graph.
            self.gpu = [torch.empty_like(h, device=dev) for h in self.host]
        self.free = [None, None]
        self.sent = [None, None]
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="obs-copy")

    def _stage(self, source, rows, slot):
        # DMA may still be reading this pinned slot. GPU reuse additionally
        # waits for the previous backward pass on the learner stream.
        if self.sent[slot] is not None:
            self.sent[slot].synchronize()
        host = self.host[slot, :len(rows)]
        torch.index_select(source, 0, rows, out=host)
        with torch.cuda.device(self.dev), torch.cuda.stream(self.copy):
            if self.free[slot] is not None:
                self.copy.wait_event(self.free[slot])
            self.gpu[slot][:len(rows)].copy_(host, non_blocking=True)
            self.sent[slot] = self.copy.record_event()

    def batches(self, source, rows, chunks):
        current = torch.cuda.current_stream(self.dev)
        def submit(i):
            lo, hi = chunks[i]
            return self.worker.submit(self._stage, source, rows[lo:hi], i % 2)
        job = submit(0)
        for i, (lo, hi) in enumerate(chunks):
            slot = i % 2
            job.result()
            current.wait_event(self.sent[slot])
            if i + 1 < len(chunks):
                job = submit(i + 1)
            yield lo, hi, self.gpu[slot][:hi-lo]
            self.free[slot] = current.record_event()

    def close(self):
        self.worker.shutdown(wait=True)
        self.copy.synchronize()
        for event in self.free:
            if event is not None:
                event.synchronize()


class Trainer:
    def __init__(self, cfg, fresh=False):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_num_threads(2)
        run = cfg["run_name"]
        if not run or os.path.basename(run) != run or run in (".",".."):
            raise ValueError("Use a single experiment name")
        self.ckpt = CheckpointManager(os.path.join(ROOT, "checkpoints", run), keep=cfg.get("keep_checkpoints", 5),
                                      keep_backups=cfg.get("keep_backups"))
        self.log_dir = os.path.join(ROOT, "runs", run)

        import sts1ai
        import sts_env
        self.character = sts1ai.set_character(cfg["env"].get("character", "ironclad"))
        sts1ai.set_multi_pick(bool(cfg["env"].get("multi_pick", False)))
        sts1ai.set_lethal_hints(bool(cfg["env"].get("lethal_hints", False)))
        sts1ai.set_rest_block(float(cfg["env"].get("rest_block_frac", 1.0)))
        sts1ai.set_potion_swap(bool(cfg["env"].get("potion_swap", False)))
        self.obs_layout = [tuple(x) for x in sts_env.obs_layout()]
        self.net = build_model(cfg.get("model")).to(self.dev)
        if self.character == "watcher":
            for feature in ("dmg_features", "stance_ext", "threat_head"):
                if cfg.get("model", {}).get(feature) and not getattr(self.net, feature + "_on", False):
                    raise RuntimeError(f"Missing Watcher observation for {feature}. Rebuild sts_env and check STS1AI_LIB.")
        self.ema = copy.deepcopy(self.net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        pc = cfg["ppo"]
        # fused Adam, or Muon (hidden matrices) + fused Adam (rest); LR = base * warm-up * KL-adaptive multiplier
        self.opts = build_optimizers(self.net, pc, self.dev)
        self._gn_params = list(self.net.parameters())
        self.warm_start = 0      # update at which the current LR warm-up began (reset after surgery)
        self.lr_mult = 1.0       # KL-adaptive multiplier (ppo.kl_lr_target)
        self.lr_stage = 0        # ppo.lr_stages reached so far (monotone, saved)
        self.update = 0
        self.global_step = 0
        self.ent_macro_start = 0
        self.transfer_start = None
        reward_cfg = cfg["env"].get("reward", {})
        self.transfer = reward_cfg.get("boss_transfer")
        if self.transfer and reward_cfg.get("boss_anneal"):
            raise ValueError("choose only one boss reward schedule")
        self.win_base = float(reward_cfg.get("win", 2.0))
        self.best_score = -1e9
        self.curr = Curriculum(cfg.get("curriculum"), int(cfg["env"].get("ascension", 20)))
        self.episodes_total = 0
        self.boss_annealed = set()   # acts whose boss reward was already lowered (reward.boss_anneal)
        # configured (high) boss rewards, captured before a checkpoint overwrites the table
        self.practice_mix = None     # (boss share, per-act boss weights) from practice.boss_dynamic
        self.act_weights_base = {int(k): float(v) for k, v in (cfg["env"].get("practice", {}).get("act_weights") or {1: 0.35, 2: 0.40, 3: 0.20, 4: 0.05}).items()}
        self.act_weights_live = None # gentle dynamic per-act weights for general practice (practice.act_dynamic)
        self.boss_high = {int(k): float(v) for k, v in (cfg["env"].get("reward", {}).get("boss") or {}).items()}
        self.elite_base = float((cfg["env"].get("reward") or {}).get("elite", 0.0))
        self.elite_anneal_start = None
        self.elite_coef_live = self.elite_base
        self.hp_base = float((cfg["env"].get("reward") or {}).get("hp_coef", 0.0))
        self.prac_hp_base = float((cfg["env"].get("practice") or {}).get("hp_coef", 0.0))
        self.hp_anneal_start = None
        self.hp_coef_live = self.hp_base
        self.prac_hp_coef_live = self.prac_hp_base
        self.prac_hp_boss12_live = self.prac_hp_base
        self.prac_hp_boss3_live = self.prac_hp_base
        self.floor_refund_base = float((cfg["env"].get("reward") or {}).get("floor_refund", 0.0))
        self.floor_refund_start = None
        self.floor_refund_live = self.floor_refund_base
        self.temp_combat_live = float(pc.get("temp_combat", 1.0))
        self.practice_frac_live = float((cfg["env"].get("practice") or {}).get("fraction", 0.0))
        self.kick_hold_end = None   # kickstart.hold_until_kl: update at which the KL-gated hold ended
        self.kick_kl_hist = collections.deque(maxlen=50)
        self.boost_start = None     # ppo.block_boost: update at which the grown-block LR boost began
        self.loop_start = None      # model.loop_n: update at which the loop block was added (ppo.loop_freeze_updates)
        self.grow_start = None      # model.depth_grow: update at which interleaved blocks were inserted
        self.eps_anchor = {}        # ppo.adam_eps / loop_adam_eps anneal: {"main"|"loop": (start update, start eps)}
        self.eps_now = {}
        # ppo.explore_rare: one-sided quantile-balancing bias for rarely picked cards / boss relics / Neow / events
        self.explorer = RareExplorer(pc.get("explore_rare"), self.obs_layout)

        latest = None if fresh else self.ckpt.latest()
        if latest:
            st = CheckpointManager.load(latest, "cpu")  # RNG states must stay on CPU
            ck_char = st.get("character", "ironclad")
            if ck_char != self.character:
                raise SystemExit(f"checkpoint {latest} is a {ck_char} run but the config says {self.character}")
            old_layout = st.get("obs_layout")
            # break_sym: Net2Net clone pairs still twin-locked get a zero-sum split of their outgoing columns
            # (same fixed-seed perturbation for model and EMA); a no-op once applied
            changed = load_net(self.net, st["model"], old_layout, self.obs_layout, break_sym=True)
            load_net(self.ema, st["ema"], old_layout, self.obs_layout, break_sym=True)
            # the symmetry break changes values, not shapes: it keeps the optimizer state (no rebuild / warm-up)
            struct = [c for c in changed if "symbreak" not in c]
            cand_grow = any(c.startswith("cand_width:") for c in struct)
            if cand_grow:
                if (not all(c.startswith("cand_width:") for c in struct)
                        or st["model"].keys() != self.net.state_dict().keys()):
                    raise RuntimeError("Resume Candidate widening separately from other model changes")
                struct = []  # same parameter order, resize moments after normal restore
            # loop block added to an otherwise unchanged net: keep the old params' optimizer state (their
            # optimizers come first, in the same order); only the new loop Adam starts fresh and warms up
            loop_new = getattr(self.net, "loop_n", 0) > 0 and not any(k.startswith("loop_blk.") for k in st["model"])
            loop_only = bool(struct) and loop_new and all(c.startswith("loop_") for c in struct)
            if loop_new:
                self.loop_start = st["update"]
            if changed:
                # network changed shape (new observation blocks etc.): output-preserving surgery,
                # fresh optimizer with LR warm-up
                print("[surgery] " + "; ".join(changed), flush=True)
            warp_only = bool(struct) and all(c.startswith("time_warp.") and c.endswith("(new)") for c in struct)
            # General check: if every structural change belongs only to known appended-optimizer groups
            # (loop, time_warp, dmg, stext, threat, te_haste, combat_ext, cand_potion, interleaved grown blocks),
            # preserve 100% of the existing optimizers' state and initialize only the newly appended ones fresh.
            kind = str(pc.get("optimizer", "adam")).lower()
            appended_specs = [
                (lambda c: c.startswith("loop_"), 1),
                (lambda c: c.startswith("time_warp.") and c.endswith("(new)"), 1),
                (lambda c: c.startswith(("next_dmg_head.", "cand_dmg_head.")) and c.endswith("(new)"), 1),
                (lambda c: c.startswith(("next_div_head.", "cand_stance_ext.")) and c.endswith("(new)"), 1),
                (lambda c: c.startswith(("next_threat_head.", "cand_threat_head.")) and c.endswith("(new)"), 1),
                (lambda c: c.startswith("te_haste_head.") and c.endswith("(new)"), 1),
                (lambda c: c.startswith("cand_combat_ext.") and c.endswith("(new)"), 1),
                (lambda c: c.startswith("cand_potion.") and c.endswith("(new)"), 1),
                (lambda c: "interleave" in c, 2 if kind == "muon" else 1),
                (lambda c: c.startswith("last_mod_ffn:"), 2 if kind == "muon" else 1),
                (lambda c: c.startswith("boss_lora_") and c.endswith("(new)"), 1),
                (lambda c: c.startswith(("combo_active_head.", "cand_combo.")) and c.endswith("(new)"), 1),
                (lambda c: ".attn_head_gate." in c and c.endswith("(new)"), 1),
            ]
            grown_new = any("interleave" in c for c in struct)
            if grown_new:
                self.grow_start = st["update"]
            all_appended = bool(struct) and all(any(fn(c) for fn, _ in appended_specs) for c in struct)
            n_new_opts = sum(cnt for fn, cnt in appended_specs if any(fn(c) for c in struct)) if all_appended else 0
            if not struct or all_appended:
                osd = st["optim"] if isinstance(st["optim"], list) else [st["optim"]]
                try:
                    n_old = len(self.opts) - n_new_opts
                    if len(osd) != n_old:
                        raise ValueError(f"optimizer count mismatch: saved {len(osd)} vs expected {n_old}")
                    for o, sd in zip(self.opts[:n_old], osd):
                        bases = [g["base_lr"] for g in o.param_groups]
                        o.load_state_dict(sd)
                        # the config's lr / muon_lr win over the ones saved in the optimizer state
                        for g, b in zip(o.param_groups, bases):
                            g["base_lr"] = b
                    self.warm_start = st.get("warm_start", 0)
                    if cand_grow:
                        expand_candidate_moments(self.net, self.opts, st["model"])
                        print(f"[resume] Candidate width -> {self.net.cand[0].out_features}, cand_h -> {self.net.cand_h.out_features}, preserved optimizer states", flush=True)
                    self.lr_mult = st.get("lr_mult", 1.0)
                    if n_new_opts > 0:
                        print(f"[resume] preserved {n_old} existing optimizers; {n_new_opts} new appended optimizer(s) start fresh", flush=True)
                    if warp_only:
                        self.opts[-1].param_groups[0]["warm_start"] = st["update"]
                        print("[resume] preserved existing optimizers, new Time Warp Adam", flush=True)
                    if loop_only:
                        for g in self.opts[-1].param_groups:
                            g["warm_start"] = st["update"]
                        print("[surgery] loop block only: old optimizer state kept, loop Adam warms up from scratch", flush=True)
                except (ValueError, KeyError) as ex:
                    if cand_grow:
                        raise RuntimeError("Candidate widening requires intact optimizer states") from ex
                    if warp_only:
                        raise RuntimeError("Time Warp resume requires intact prior optimizers") from ex
                    print(f"[resume] optimizer state not loaded ({ex}): fresh optimizer + LR warm-up", flush=True)
                    self.warm_start = st["update"]
            if struct and not all_appended:
                self.warm_start = st["update"]
            # keep the KL-adaptive LR multiplier across surgery / optimizer resets (otherwise a run that had
            # settled at 0.3x would jump back to 1x the moment a head is added)
            self.lr_mult = float(st.get("lr_mult", self.lr_mult))
            # a lowered ppo.kl_lr_max applies from the first update after a resume (not only at the first
            # KL adaptation, which is skipped during a post-surgery warm-up)
            self.lr_stage = int(st.get("lr_stage", 0))
            self.lr_mult = min(self.lr_mult, self._kl_lr_params()[1])
            self.update = st["update"]
            self.kick_hold_end = st.get("kick_hold_end")
            self.boost_start = st.get("boost_start")
            if not loop_new:
                self.loop_start = st.get("loop_start")
            if not grown_new:
                self.grow_start = st.get("grow_start")
            self.global_step = st["global_step"]
            self.ent_macro_start = st.get("ent_macro_start", self.global_step)
            self.transfer_start = st.get("boss_transfer_start")
            self.best_score = st.get("best_score", -1e9)
            self.episodes_total = st.get("episodes_total", 0)
            self.curr.load_state_dict(st.get("curriculum"))
            if st.get("elite_anneal_start") is not None:
                self.elite_anneal_start = int(st["elite_anneal_start"])
            if st.get("hp_anneal_start") is not None:
                self.hp_anneal_start = int(st["hp_anneal_start"])
            if st.get("floor_refund_start") is not None:
                self.floor_refund_start = int(st["floor_refund_start"])
            if st.get("boss_reward") and self.cfg["env"].get("reward", {}).get("boss_anneal"):
                # annealed boss rewards survive restarts only while boss_anneal is enabled
                self.cfg["env"].setdefault("reward", {})["boss"] = {int(k): float(v) for k, v in st["boss_reward"].items()}
                self.boss_annealed = set(st.get("boss_annealed", []))
            if st.get("practice_mix") and st.get("practice_mix_ver", 1) >= 2:
                pc_ = self.cfg["env"].setdefault("practice", {})
                bd_ = pc_.get("boss_dynamic") or {}
                bf0 = float(st["practice_mix"][0])
                if bd_:
                    bf0 = max(float(bd_.get("frac_min", 0.0)), min(float(bd_.get("frac_max", 1.0)), bf0))
                self.practice_mix = (bf0, st["practice_mix"][1])
                pc_["boss_fraction_live"] = bf0
                pc_["boss_act_weights_live"] = {int(k): float(v) for k, v in (self.practice_mix[1] or {}).items()}
            if st.get("act_weights_live"):
                self.act_weights_live = {int(k): float(v) for k, v in st["act_weights_live"].items()}
                self.cfg["env"].setdefault("practice", {})["act_weights_live"] = dict(self.act_weights_live)
            if st.get("temp_combat_live") is not None:
                # monotonic: never bounce back above saved value, while still respecting a lower manual config override
                self.temp_combat_live = min(self.temp_combat_live, float(st["temp_combat_live"]))
            if st.get("practice_frac_live") is not None:
                self.practice_frac_live = min(self.practice_frac_live, float(st["practice_frac_live"]))
                self.cfg["env"].setdefault("practice", {})["fraction_live"] = self.practice_frac_live
            self.eps_anchor = {k: tuple(v) for k, v in (st.get("eps_anchor") or {}).items()}
            if self.explorer.enabled and st.get("explore_rare") is not None:
                if not self.explorer.load_state_dict(st["explore_rare"]):
                    print("[explore_rare] saved state has another key layout -> starting fresh", flush=True)
            set_rng_state(st["rng"])
            print(f"[resume] {latest}  update={self.update}  steps={self.global_step:,}", flush=True)
        else:
            torch.manual_seed(cfg.get("seed", 1))
            np.random.seed(cfg.get("seed", 1))
            print("[start] fresh run", flush=True)

        # kickstart distillation (spirenet): a trained teacher (e.g. the previous run's best.pt) supplies
        # policy and value targets; the term is held for hold_updates, then faded out over fade_updates
        #   ent_scale: true        entropy bonus x (1 - teacher policy coef): no tug of war with the teacher
        #   hold_until_kl: 0.04    hold lasts until the recent kick_kl mean drops to this (at least hold_updates,
        #                          at most hold_max_updates), then the fade starts
        #   anchor_coef / anchor_updates: after the fade a small policy-only KL to the teacher stays and decays
        #                          linearly to 0 over anchor_updates (guards the hand-over against drift)
        self.kick = dict(cfg.get("kickstart") or {})
        self.teacher = None
        he = self._kick_hold_end_now()
        if self.kick.get("teacher") and (he is None or self.update < he + int(self.kick.get("fade_updates", 0))
                                         + self._kick_anchor_updates()):
            tpath = self.kick["teacher"]
            if not os.path.isabs(tpath):
                tpath = os.path.join(ROOT, tpath)
            tst = CheckpointManager.load(tpath, "cpu")
            self.teacher = build_model(tst["config"].get("model")).to(self.dev).eval()
            load_net(self.teacher, tst["ema"], tst.get("obs_layout"), self.obs_layout)
            for p_ in self.teacher.parameters():
                p_.requires_grad_(False)
            print(f"[kickstart] teacher {tpath} (update {tst['update']}, {tst['global_step']/1e6:.1f}M steps); "
                  f"hold {self.kick.get('hold_updates', 0)} + fade {self.kick.get('fade_updates', 0)} updates", flush=True)
            if not latest and self.kick.get("inherit_curriculum", True) and tst.get("curriculum"):
                # inherit only the unlocked level a*, NOT the teacher's win-rate history (otherwise the
                # teacher's old wins would inflate early best_score and lock best.pt to a weak early student)
                self.curr.level = int(tst["curriculum"].get("level", self.curr.level))
                print(f"[kickstart] curriculum level inherited from teacher: a*={self.curr.level} (fresh win-rate history)", flush=True)
            del tst
        n_params = sum(p.numel() for p in self.net.parameters())
        print(f"model params: {n_params/1e6:.2f}M  device: {self.dev}  optimizer: "
              + (muon_summary(self.net) if len(self.opts) > 1 else "fused Adam" if self.dev.type == "cuda" else "Adam"), flush=True)
        self._set_lr()
        for opt in self.opts:
            for group in opt.param_groups:
                for tag in ("boss_lora", "combo_head", "attn_head_gate"):
                    if group.get(tag):
                        print(f"[lr] {tag} base={group['base_lr']:.7g} live={group['lr']:.7g}", flush=True)

        self.stop = False
        self.stop_at_update = None
        self.stop_at_time = None
        signal.signal(signal.SIGINT, self._on_sigint)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, self._on_sigint)
        if hasattr(signal, "SIGTERM") and os.name != "nt":
            # Linux shutdown / cloud Spot preemption (~30 s notice): best-effort save after the current update;
            # the periodic save (save_minutes) is what actually bounds the loss
            signal.signal(signal.SIGTERM, self._on_sigterm)

    def _on_sigint(self, *_):
        if self.stop:
            raise KeyboardInterrupt
        print("\n[Ctrl+C] finishing current update, saving checkpoint, then exiting (press again to force)", flush=True)
        self.stop = True

    def _on_sigterm(self, *_):
        if not self.stop:
            print("\n[SIGTERM] shutdown/preemption: saving after the current update, then exiting", flush=True)
        self.stop = True

    def state(self):
        return {
            "model": self.net.state_dict(), "ema": self.ema.state_dict(), "optim": [o.state_dict() for o in self.opts],
            "warm_start": self.warm_start, "lr_mult": self.lr_mult, "lr_stage": self.lr_stage, "update": self.update, "global_step": self.global_step,
            "best_score": self.best_score, "episodes_total": self.episodes_total, "rng": rng_state(), "config": self.cfg,
            "obs_layout": self.obs_layout, "curriculum": self.curr.state_dict(), "character": self.character,
            "boss_reward": dict(self.cfg["env"].get("reward", {}).get("boss", {})), "boss_annealed": sorted(self.boss_annealed),
            "practice_mix": self.practice_mix, "practice_mix_ver": 2,
            "act_weights_live": self.act_weights_live,
            "temp_combat_live": self.temp_combat_live,
            "ent_macro_start": self.ent_macro_start if self.cfg["ppo"].get("ent_macro_anneal") else self.global_step,
            "practice_frac_live": self.practice_frac_live,
            "kick_hold_end": self.kick_hold_end,
            "boost_start": self.boost_start,
            "boss_transfer_start": self.transfer_start,
            "loop_start": self.loop_start,
            "grow_start": self.grow_start,
            "explore_rare": self.explorer.state_dict() if self.explorer.enabled else None,
            "eps_anchor": dict(self.eps_anchor),
            "elite_anneal_start": self.elite_anneal_start,
            "elite_coef_live": self.elite_coef_live,
            "hp_anneal_start": self.hp_anneal_start,
            "hp_coef_live": self.hp_coef_live,
            "prac_hp_coef_live": self.prac_hp_coef_live,
            "floor_refund_start": self.floor_refund_start,
            "floor_refund_live": self.floor_refund_live,
        }

    def _old_blocks_damp(self) -> float:
        """Temporary LR damping on original (non-grown) Transformer blocks right after interleaved growth.
        Holds `old_blocks_damp` (e.g. 0.1) for hold_updates, then ramps linearly to 1.0 over ramp_updates."""
        pc = self.cfg["ppo"]
        damp = float(pc.get("old_blocks_damp", 1.0))
        tot = int(pc.get("old_blocks_damp_updates", 0))
        if damp >= 1.0 or tot <= 0 or self.grow_start is None:
            return 1.0
        elapsed = self.update - self.grow_start
        if elapsed >= tot:
            return 1.0
        hold = int(pc.get("old_blocks_damp_hold", int(tot * 0.7)))
        if elapsed < hold:
            return damp
        t = (elapsed - hold) / max(1, tot - hold)
        return damp + t * (1.0 - damp)

    def _compute_elite_coef(self):
        ea = (self.cfg["env"].get("reward") or {}).get("elite_anneal")
        if not ea:
            return self.elite_base
        if self.elite_anneal_start is None:
            self.elite_anneal_start = int(self.global_step)
            print(f"[reward] elite_anneal started at step {self.elite_anneal_start/1e6:.2f}M "
                  f"({self.elite_base:.4f} -> {float(ea.get('to', 0.0)):.4f} over "
                  f"{float(ea.get('steps', 1e8))/1e6:.1f}M steps)", flush=True)
        steps = max(1.0, float(ea.get("steps", 100_000_000)))
        to_val = float(ea.get("to", 0.0))
        t = min(1.0, max(0.0, (self.global_step - self.elite_anneal_start) / steps))
        return self.elite_base + t * (to_val - self.elite_base)

    def _compute_hp_coefs(self):
        ra = (self.cfg["env"].get("reward") or {}).get("hp_anneal")
        pa = (self.cfg["env"].get("practice") or {}).get("hp_anneal")
        if not ra and not pa:
            return self.hp_base, self.prac_hp_base, self.prac_hp_base, self.prac_hp_base
        if self.hp_anneal_start is None:
            self.hp_anneal_start = int(self.global_step)
        m_val = self.hp_base
        if ra:
            r_start = int(ra["start_step"]) if "start_step" in ra else self.hp_anneal_start
            r_from = float(ra["from"]) if "from" in ra else self.hp_base
            t = min(1.0, max(0.0, (self.global_step - r_start) / max(1.0, float(ra.get("steps", 1e8)))))
            m_val = r_from + t * (float(ra.get("to", r_from)) - r_from)
        p_val = self.prac_hp_base
        p_b12 = self.prac_hp_base
        p_b3 = self.prac_hp_base
        if pa:
            p_start = int(pa["start_step"]) if "start_step" in pa else self.hp_anneal_start
            p_from = float(pa["from"]) if "from" in pa else self.prac_hp_base
            t = min(1.0, max(0.0, (self.global_step - p_start) / max(1.0, float(pa.get("steps", 1e8)))))
            p_to = float(pa.get("to", p_from))
            p_val = p_from + t * (p_to - p_from)
            p_b12 = p_from + t * (float(pa.get("boss_act12_to", p_to)) - p_from)
            p_b3 = p_from + t * (float(pa.get("boss_act3_to", p_to)) - p_from)
        return m_val, p_val, p_b12, p_b3

    def _compute_floor_refund(self):
        fa = (self.cfg["env"].get("reward") or {}).get("floor_refund_anneal")
        if not fa:
            return self.floor_refund_base
        if fa.get("start_step") is not None:
            self.floor_refund_start = int(fa["start_step"])
        elif self.floor_refund_start is None:
            self.floor_refund_start = int(self.global_step)
            print(f"[reward] floor_refund_anneal started at step {self.floor_refund_start/1e6:.2f}M "
                  f"({self.floor_refund_base:.3f} -> {float(fa.get('to', 1.0)):.3f} over "
                  f"{float(fa.get('steps', 1e8))/1e6:.1f}M steps)", flush=True)
        steps = max(1.0, float(fa.get("steps", 100_000_000)))
        to_val = float(fa.get("to", 1.0))
        t = min(1.0, max(0.0, (self.global_step - self.floor_refund_start) / steps))
        return self.floor_refund_base + t * (to_val - self.floor_refund_base)

    def _set_lr(self):
        warm = max(1, int(self.cfg["ppo"].get("warmup_updates", 20)))
        f = min(1.0, (self.update - self.warm_start + 1) / warm) * self.lr_mult
        # ppo.loop_freeze_updates: right after the loop block is added only it trains (old params lr 0)
        nf = int(self.cfg["ppo"].get("loop_freeze_updates", 0))
        frozen = self.loop_start is not None and self.update - self.loop_start < nf
        if self.loop_start is not None and nf > 0 and getattr(self, "_loop_frozen_logged", None) != frozen:
            self._loop_frozen_logged = frozen
            print(f"[loop] update {self.update}: old params {'frozen (loop block only)' if frozen else 'trainable'}", flush=True)
        for o in self.opts:
            for g in o.param_groups:
                ws = g.get("warm_start", self.warm_start)   # loop Adam added later keeps its own warm-up
                gf = min(1.0, (self.update - ws + 1) / warm) * self.lr_mult
                g["lr"] = 0.0 if (frozen and not g.get("loop")) else g["base_lr"] * gf
        self._set_block_boost()
        self._set_eps()
        return f

    def _set_eps(self):
        """ppo.adam_eps (main Adam groups) / ppo.loop_adam_eps (the loop block's Adam): anneal eps log-linearly from
        the value the optimizer had when the option was first seen (normally 1e-5) to the target over
        ppo.eps_anneal_updates updates. eps 1e-5 throttles parameters whose gradient RMS is far below it: in the
        2026-12-07 checkpoints the loop block's own weights got 1-8% of a full Adam step (only the gates learned)
        and the out-of-combat value output layer ~0.2%. A sudden switch would multiply those steps 10-400x at
        once. Re-applied every update: loading optimizer state restores the saved eps."""
        pc = self.cfg["ppo"]
        n = max(1, int(pc.get("eps_anneal_updates", 300)))
        for key, tgt in (("main", pc.get("adam_eps")), ("loop", pc.get("loop_adam_eps"))):
            if tgt is None:
                continue
            groups = [g for o in self.opts if isinstance(o, torch.optim.Adam) for g in o.param_groups
                      if bool(g.get("loop")) == (key == "loop")]
            if not groups:
                continue
            if key not in self.eps_anchor:
                self.eps_anchor[key] = (self.update, float(groups[0]["eps"]))
                print(f"[eps] {key} Adam eps {groups[0]['eps']:.1e} -> {float(tgt):.1e} over {n} updates", flush=True)
            u0, e0 = self.eps_anchor[key]
            t = min(1.0, max(0.0, (self.update - u0) / n))
            eps = math.exp(math.log(e0) + t * (math.log(float(tgt)) - math.log(e0)))
            for g in groups:
                g["eps"] = eps
            self.eps_now[key] = eps

    def _ror_act4_target(self):
        """practice.ror_act4_min_level: keyed rest-of-run practice (Act 4 / the Heart) only once the curriculum
        level a* has reached it; below it the fraction is 0. None = not configured (ror_act4_frac used as is)."""
        pc_ = self.cfg["env"].get("practice") or {}
        if pc_.get("ror_act4_min_level") is None:
            return None
        on = (not self.curr.enabled) or self.curr.level >= int(pc_["ror_act4_min_level"])
        return float(pc_.get("ror_act4_frac", 0.0)) if on else 0.0

    def _block_boost_now(self):
        """ppo.block_boost {from_layer, names, mult, updates, fade}: Muon matrices of transformer blocks >= from_layer
        (blocks grown with zero output projections) and of parameters whose name starts with one of `names` get mult x the update for `updates` updates, then the
        multiplier falls linearly to 1 over `fade`. Muon's step size does not depend on the gradient size, so
        zero-initialised blocks otherwise grow only ~lr * 0.2 * sqrt(n) * sqrt(rank) per update and stay
        near-identity for hundreds of millions of steps (a20_v9_grow5: 0.5% residual update after 30M steps)."""
        bb = self.cfg["ppo"].get("block_boost")
        if not bb or float(bb.get("mult", 1.0)) == 1.0:
            return 1.0
        if self.boost_start is None:
            self.boost_start = self.update
        k = self.update - self.boost_start
        n, fade, m = int(bb.get("updates", 300)), int(bb.get("fade", 100)), float(bb["mult"])
        if k < n:
            return m
        if k < n + fade:
            return m + (1.0 - m) * (k - n) / max(1, fade)
        return 1.0

    def _set_block_boost(self):
        bb = self.cfg["ppo"].get("block_boost")
        if not bb:
            return
        b = self._block_boost_now()
        lo = bb.get("from_layer")              # grown transformer blocks (None: none)
        pre = tuple(bb.get("names") or ())     # other new Muon matrices by name prefix, e.g. ["obs_skip"]
        ids = [id(p) for n, p in self.net.named_parameters() if is_muon_param(n, p) and (
               (lo is not None and n.startswith("blocks.") and int(n.split(".")[1]) >= int(lo))
               or (pre and n.startswith(pre)))]
        for o in self.opts:
            if isinstance(o, Muon):
                o.p_scale = {i: b for i in ids} if b != 1.0 else {}
        if getattr(self, "_boost_logged", None) != round(b, 2):
            self._boost_logged = round(b, 2)
            print(f"[block_boost] update {self.update}: {len(ids)} Muon matrices (blocks >= {lo}, names {list(pre)}) x{b:.2f}", flush=True)

    def _kick_hold_end_now(self):
        """Update at which the full-weight hold ends; None while a KL-gated hold is still running."""
        if self.kick.get("hold_until_kl") is None:
            return int(self.kick.get("hold_updates", 0))
        return self.kick_hold_end

    def _kick_anchor_updates(self) -> int:
        return int(self.kick.get("anchor_updates", 0)) if float(self.kick.get("anchor_coef", 0.0)) > 0 else 0

    def _kick_coefs(self):
        """(kc, kpi): kc weights the value target and drives freeze_lr_mult; kpi = max(kc, anchor) weights the
        policy KL. Ends a KL-gated hold when due."""
        hold = int(self.kick.get("hold_updates", 0))
        fade = int(self.kick.get("fade_updates", 0))
        he = self._kick_hold_end_now()
        if he is None and self.update >= hold:
            rk = list(self.kick_kl_hist)[-20:]
            ok = len(rk) >= 10 and float(np.mean(rk)) <= float(self.kick["hold_until_kl"])
            if ok or self.update >= int(self.kick.get("hold_max_updates", hold)):
                self.kick_hold_end = he = self.update
                print(f"[kickstart] hold ends at update {he} (recent kick_kl "
                      f"{float(np.mean(rk)) if rk else float('nan'):.3f}, {'reached' if ok else 'hold_max_updates'})"
                      f" -> fade over {fade} updates", flush=True)
        if he is None or self.update < he:
            kc = 1.0
        elif fade > 0 and self.update < he + fade:
            kc = 1.0 - (self.update - he) / fade
        else:
            kc = 0.0
        anc = 0.0
        an_n = self._kick_anchor_updates()
        if an_n > 0:
            t = self.update - (he if he is not None else self.update) - fade
            anc = float(self.kick["anchor_coef"]) * min(1.0, max(0.0, 1.0 - max(0, t) / an_n))
        return kc, max(kc, anc)

    def _kick_frozen(self) -> bool:
        """kickstart.freeze_lr_mult: while the teacher term dominates (coef >= 0.5) neither the KL-adaptive LR
        nor the target_kl early stop applies; in the second half of the fade both work again, so lr_mult has
        settled before pure PPO starts."""
        return (self.teacher is not None and bool(self.kick.get("freeze_lr_mult", False))
                and getattr(self, "kick_coef", 0.0) >= 0.5)

    def _adapt_lr(self, kl):
        """KL-adaptive LR (rl_games style): shrink when an update moves the policy too far, grow back
        (never above the configured LR) when it is too timid."""
        pc = self.cfg["ppo"]
        tgt, cap = self._kl_lr_params()
        if not tgt or not math.isfinite(kl):
            return
        if self.update - self.warm_start < int(pc.get("warmup_updates", 20)):
            return  # during warm-up the LR is tiny, so a small KL says nothing (would ratchet the multiplier up)
        if self._kick_frozen():
            return  # kickstart: the student is meant to move fast toward the teacher; a large KL is expected there
        if kl > 2.0 * tgt:
            self.lr_mult /= 1.5
        elif kl < 0.5 * tgt:
            self.lr_mult *= 1.5
        self.lr_mult = float(min(cap, max(pc.get("kl_lr_min", 0.05), self.lr_mult)))

    def _kl_lr_params(self):
        """(kl_lr_target, kl_lr_max) in force: the ppo values, overridden by every ppo.lr_stages entry reached."""
        pc = self.cfg["ppo"]
        tgt, cap = pc.get("kl_lr_target"), float(pc.get("kl_lr_max", 1.0))
        for stg in (pc.get("lr_stages") or [])[:self.lr_stage]:
            tgt = stg.get("kl_lr_target", tgt)
            cap = float(stg.get("kl_lr_max", cap))
        return tgt, cap

    def _check_lr_stage(self):
        """ppo.lr_stages: a fresh run starts with the full LR; stage i applies once the curriculum a* reaches its
        `level` OR global_step reaches its `steps` (whichever comes first: a fast run is gated by progress, a stuck
        one by time). Stages only advance; the cap (kl_lr_max) and KL target they set replace the ppo values."""
        stages = self.cfg["ppo"].get("lr_stages") or []
        lvl = self.curr.level if self.curr.enabled else int(self.cfg["env"].get("ascension", 20))
        while self.lr_stage < len(stages):
            stg = stages[self.lr_stage]
            by_lvl = stg.get("level") is not None and lvl >= int(stg["level"])
            by_step = stg.get("steps") is not None and self.global_step >= float(stg["steps"])
            if not (by_lvl or by_step):
                break
            self.lr_stage += 1
            tgt, cap = self._kl_lr_params()
            old = self.lr_mult
            self.lr_mult = min(self.lr_mult, cap)
            print(f"[lr] stage {self.lr_stage}/{len(stages)} ({'a*=' + str(lvl) if by_lvl else 'step %.1fM' % (self.global_step / 1e6)})"
                  f": kl_lr_target {tgt}, kl_lr_max {cap}, lr_mult {old:.3f} -> {self.lr_mult:.3f}", flush=True)

    def save(self, st=None):
        path = self.ckpt.save(self.state() if st is None else st, self.global_step)
        print(f"[save] {path}", flush=True)

    def save_backup(self, st=None):
        path = self.ckpt.save_backup(self.state() if st is None else st, self.global_step, self.update)
        print(f"[backup] {path}", flush=True)

    @torch.no_grad()
    def _ema_update(self, decay):
        if not hasattr(self, "_ema_pairs"):
            self._ema_pairs = (list(self.ema.parameters()), list(self.net.parameters()))
        torch._foreach_lerp_(self._ema_pairs[0], self._ema_pairs[1], 1 - decay)  # one fused op, not ~180

    def run(self):
        """One full wave per policy version. The inference replica is refreshed only between waves."""
        import threading
        from torch.utils.tensorboard import SummaryWriter

        cfg, pc = self.cfg, self.cfg["ppo"]
        nw, epw = cfg["workers"], cfg["envs_per_worker"]
        N, T = nw * epw, pc["rollout_steps"]
        dev = self.dev
        async_collect = bool(pc.get("async_collect", False)) and dev.type == "cuda"
        prefetch_limit = int(pc.get("async_prefetch_segments", 4)) if async_collect else 0
        if async_collect:
            if prefetch_limit != 0 or pc["max_stale_updates"] != 0:
                raise ValueError("single version requires zero prefetch and zero stale updates")
            # learner and collector threads share the GIL; the learner runs Python non-stop, so every time the
            # collector blocks (14 worker pipes, GPU syncs) it waits up to one switch interval (default 5 ms)
            # to get the GIL back. A short interval keeps the collector responsive.
            import sys as _sys
            _sys.setswitchinterval(float(os.environ.get("STS_SWITCH", pc.get("gil_switch_interval", 0.0005))))
        if dev.type == "cuda":
            # Hard cap: when the cap is reached PyTorch frees its cache instead of letting Windows spill
            # GPU memory into system RAM (which slows training down 3-10x).
            torch.cuda.set_per_process_memory_fraction(float(pc.get("gpu_mem_fraction", 0.85)))
        # purge_step: on resume, drop logged points past the checkpoint so restarted runs don't overlap
        writer = SummaryWriter(self.log_dir, purge_step=self.global_step if self.global_step > 0 else None)
        cfg["env"]["asc_probs"] = self.curr.probs()
        cfg["env"]["eval_probs"] = self.curr.eval_probs()
        if self.curr.enabled:
            print(f"[curriculum] a*={self.curr.level}  mix=" + ", ".join(f"A{a}:{p:.0%}" for a, p in enumerate(self.curr.probs()) if p > 0), flush=True)
        ror4_live = self._ror_act4_target()
        if ror4_live is not None:
            cfg["env"].setdefault("practice", {})["ror_act4_frac_live"] = ror4_live
            print(f"[practice] ror_act4_frac {ror4_live:.2f} (a*={self.curr.level}, on from a*>="
                  f"{int(cfg['env']['practice']['ror_act4_min_level'])})", flush=True)
        self.elite_coef_live = self._compute_elite_coef()
        cfg["env"].setdefault("reward", {})["elite"] = self.elite_coef_live
        self.hp_coef_live, self.prac_hp_coef_live, self.prac_hp_boss12_live, self.prac_hp_boss3_live = self._compute_hp_coefs()
        cfg["env"].setdefault("reward", {})["hp_coef"] = self.hp_coef_live
        cfg["env"].setdefault("practice", {})["hp_coef"] = self.prac_hp_coef_live
        cfg["env"].setdefault("practice", {})["hp_coef_boss12"] = self.prac_hp_boss12_live
        cfg["env"].setdefault("practice", {})["hp_coef_boss3"] = self.prac_hp_boss3_live
        print(f"[reward] hp_coef live: main={self.hp_coef_live:.3f} prac={self.prac_hp_coef_live:.3f} "
              f"boss12={self.prac_hp_boss12_live:.3f} boss3={self.prac_hp_boss3_live:.3f}", flush=True)
        if self.transfer:
            if self.transfer.get("start_step") is not None:
                self.transfer_start = int(self.transfer["start_step"])
            elif self.transfer_start is None:
                self.transfer_start = int(self.global_step)
            rates, win, progress = boss_transfer_rates(self.boss_high, self.win_base, self.transfer,
                                                       self.global_step - self.transfer_start)
            cfg["env"]["reward"].update(boss=rates, win=win)
            print(f"[boss_transfer] start={self.transfer_start} progress={progress:.5f} boss={rates} win={win:.6f}", flush=True)
        print(f"[sampling] macro temp={pc.get('temp_macro', 1.)} eps={pc.get('explore_macro', 0.)}", flush=True)
        clip_lo_cfg = float(pc["clip"])
        clip_hi_cfg = float(pc.get("clip_high", clip_lo_cfg))
        if clip_hi_cfg != clip_lo_cfg:
            print(f"[ppo] asymmetric clip=[{1 - clip_lo_cfg:.2f}, {1 + clip_hi_cfg:.2f}] (DAPO Clip-Higher)", flush=True)
        rg_sz = int(cfg["env"].get("run_group_size", 1))
        pg_sz = int((cfg["env"].get("practice") or {}).get("group_size", 1))
        if rg_sz > 1 or pg_sz > 1:
            print(f"[crn] run_group_size={rg_sz}  practice.group_size={pg_sz}", flush=True)
        ds_c = cfg["env"].get("dead_seed") or {}
        if ds_c.get("enabled"):
            mode_s = "PPO + target battle SIL" if ds_c.get("sil_enabled") else "PPO"
            print(f"[dead_seed] enabled slots/w={ds_c.get('slots_per_worker', 0)} (total {nw * int(ds_c.get('slots_per_worker', 0))}) "
                  f"one-shot copies={ds_c.get('copies', 8)} no_ban={ds_c.get('no_random_ban', True)} mode={mode_s}", flush=True)
        cfg["env"]["epoch_id"]=self.update
        pool = WorkerPool(nw, epw, dict(cfg["env"], single_wave=True), seed=cfg.get("seed", 1) * 1_000_003 + self.update)
        pool.hang_dir = os.path.join(self.ckpt.dir, "hangs")   # watchdog timeouts dump start + actions here
        bank_path = os.path.join(self.ckpt.dir, "bank.pkl")
        bank_save_every = float((cfg["env"].get("practice") or {}).get("bank_save_minutes", 5)) * 60
        last_bank_save = time.time()
        if self.update > 0 and float((cfg["env"].get("practice") or {}).get("fraction", 0.0)) > 0:
            ok, bmsg = pool.load_bank(bank_path)
            if ok or bmsg != "not found":
                print(f"[bank] {bmsg}", flush=True)
        sb = pool.buf.arr

        class Buf:  # One segment. Large observations stay on the host.
            def __init__(self):
                self.obs = torch.zeros((T, N, E.OBS_SIZE), dtype=torch.float16, device="cpu")
                self.tok = torch.zeros((T, N, E.MAX_TOKENS, 3), dtype=torch.int16, device="cpu")
                self.tokf = torch.zeros((T, N, E.MAX_TOKENS, E.TOKEN_FLT), dtype=torch.float16, device="cpu")
                self.mask = torch.zeros((T, N, E.NUM_ACTIONS), dtype=torch.bool, device="cpu")
                self.act = torch.zeros((T, N), dtype=torch.long, device=dev)
                self.logp = torch.zeros((T, N), dtype=torch.float32, device=dev)      # behaviour (tempered) mu
                self.logp_old = torch.zeros((T, N), dtype=torch.float32, device=dev)  # untempered actor pi_old
                self.val = torch.zeros((T, N), dtype=torch.float32, device=dev)
                self.ib = torch.zeros((T, N), dtype=torch.bool, device=dev)
                self.boost = torch.zeros((T, N), dtype=torch.bool, device=dev)   # action had an explore_rare bias
                self.rx = []   # explore_rare: (keys, margins, picked) of every decided offer in this rollout
                self.rew = np.zeros((T, N), np.float32)
                self.tok_len = np.zeros((T, N), np.int16)
                self.done = np.zeros((T, N), np.float32)
                self.last_v = None
                if use_aux:
                    self.aux_p = torch.zeros((T, N, N_AUX), dtype=torch.float32, device=dev)
                    self.aux_r = np.zeros((T, N, N_AUX), np.float32)
                    self.aux_cut = np.zeros((T, N), np.uint8)
                    self.last_aux = None
                self.sil_events = []
                if sil_enabled:
                    self.sil_top = torch.empty((T,N),device=dev)
                self.finished, self.crashed, self.t = [], [], 0.0
                self.error = None

        use_aux = getattr(self.net, "aux_heads", 0) > 0
        use_hl = getattr(self.net, "value_bins", 0) > 0
        # greedy evaluation envs: the last n_eval envs of every worker act by argmax and are never trained on
        n_eval = int(cfg["env"].get("eval_envs_per_worker", 0))
        eval_np = np.zeros(N, bool)
        for w_ in range(nw):
            for i_ in eval_slots(epw, n_eval):
                eval_np[w_ * epw + i_] = True
        eval_t = torch.from_numpy(eval_np).to(dev)
        ds_cfg = cfg["env"].get("dead_seed") or {}
        n_ds_w = int(ds_cfg.get("slots_per_worker", 0)) if ds_cfg.get("enabled") else 0
        sil_coef = float(ds_cfg.get("sil_coef", 0.01))
        sil_batch = int(ds_cfg.get("sil_batch", 512))
        sil_max_reuses = float(ds_cfg.get("sil_max_reuses", 2.0))
        sil_nll_cap = float(ds_cfg.get("sil_nll_cap", 8.0))
        sil_enabled = ds_cfg.get("sil_enabled") and n_ds_w > 0 and sil_coef > 0
        sil_buf = SILBuffer(ds_cfg.get("sil_buffer_steps",32768),cfg.get("seed",1)) if sil_enabled else None
        if sil_enabled and min(sil_batch,sil_max_reuses,sil_nll_cap) <= 0:
            raise ValueError("Invalid SIL sampling parameters")
        train_cols = np.flatnonzero(~eval_np)
        assert async_collect and not pc.get("compile_actor",False)
        assert len(train_cols)%rg_sz==0 and (n_ds_w*nw)%rg_sz==0
        assert not cfg["env"]["practice"]["fraction"]
        if rg_sz != int(ds_cfg.get("copies",rg_sz)) or not ds_cfg.get("no_random_ban",True):
            raise ValueError("Use matched K and no per-lane dead-seed bans")
        groups = Groups(rg_sz,pc['max_stale_updates'],pc['target_steps_per_update'])
        cur = Buf()
        overlap_ingest = pc.get("overlap_ingest", True) and dev.type == "cuda"
        alternate = Buf() if overlap_ingest else None
        spare = []
        pending = collections.deque()
        actor = copy.deepcopy(self.net).eval() if async_collect else self.net
        from sts1ai.matchkeep import make_torch_scorer
        mk=make_torch_scorer(actor,dev,E.LAYOUT["rw_card"],E.LAYOUT["rw_skip"])
        pool.mk_scorer=lambda ver,*args:mk(*args)
        if async_collect:  # (in sync mode the actor IS the learner network: keep its gradients)
            for p in actor.parameters():
                p.requires_grad_(False)
        stream = torch.cuda.Stream(device=dev) if async_collect else None

        eps = collections.deque(maxlen=cfg.get("stats_window", 1000))       # full runs
        peps = collections.deque(maxlen=cfg.get("stats_window", 1000))      # combat practice fights
        geps = collections.deque(maxlen=int(cfg.get("eval_window", 500)))   # greedy evaluation runs
        dseps = collections.deque(maxlen=500)                                # one-shot dead-seed replay runs
        death_hist = collections.deque(maxlen=int(cfg["env"].get("practice", {}).get("boss_dynamic", {}).get("window", 500)))
        act_hist = collections.deque(maxlen=int(cfg["env"].get("practice", {}).get("act_dynamic", {}).get("window", 1000)))
        boss_hist = collections.deque(maxlen=300)   # practice boss fights of the annealed act (reward.boss_anneal)
        eps_since_best = 0
        last_save = time.time()
        save_every = cfg.get("save_minutes", 15) * 60
        backup_every = float(cfg.get("backup_minutes", 30)) * 60
        last_backup = time.time()
        if backup_every > 0 and self.update > 0 and not self.ckpt.has_backup_step(self.global_step):
            self.save_backup()
        # bf16 on Ampere+ (3090/4090/4060); GPUs without bf16 (V100, T4, ...) use fp16 + gradient scaling
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        amp = dict(device_type="cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=dev.type == "cuda", cache_enabled=False)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and not use_bf16)
        import faulthandler as _fh
        if hasattr(signal, "SIGUSR1"):
            try:
                _fh.register(signal.SIGUSR1, all_threads=True)
            except Exception:
                pass
        serial_warmup = 0
        compact_cfg = bool(pc.get("compact_blocks", False))
        if pc.get("compile_backbone", False) and dev.type == "cuda":
            nets = [("learner", self.net)]
            serial_warmup = 2
            if actor is not self.net and pc.get("compile_actor", False):
                nets.append(("actor", actor))

            for role, net in nets:
                compile_rollout_parts(net, role, compact_cfg)
            if len(nets) > 1:
                print("[compile] actor/old_actor foreground only, prefetch eager", flush=True)
        elif compact_cfg and hasattr(self.net, "_blocks_core") and getattr(self.net, "loop_n", 0) == 0:
            self.net._compact_blocks = True
        print(f"mixed precision: {'bf16' if use_bf16 else 'fp16 + grad scaler'}  "
              f"collection: strict single version, prefetch=0, SIL pool reuses={sil_max_reuses}", flush=True)

        vram_total = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else 0
        halves = [(0, nw)]

        def fetch(lo, hi):
            lens_np = sb["tok_len"][lo:hi]
            max_l = max(1, int(lens_np.max()))
            obs = torch.from_numpy(sb["obs"][lo:hi]).to(dev, non_blocking=True)
            tok = torch.from_numpy(sb["tok"][lo:hi, :max_l]).to(dev, non_blocking=True)
            tokf = torch.from_numpy(sb["tokf"][lo:hi, :max_l]).to(dev, non_blocking=True)
            mask = torch.from_numpy(sb["mask"][lo:hi]).to(dev, non_blocking=True).bool()
            ib = obs[:, BATTLE_SCREEN] > 0.5
            return obs, tok, tokf, mask, ib, lens_np, max_l

        roll_budget = int(pc.get("rollout_token_budget", pc.get("token_budget", 160_000)))
        extra_tok = 6 if (cfg.get("model") or {}).get("arch", "v1") == "v2" else 1

        host_idx = pc.get("rollout_pre_idx", True) and supports_pre_idx(actor)
        def infer(obs, tok, tokf, mask, ib, lens_np, max_l, conds=None):
            """actor forward on length buckets: envs sorted on CPU (zero GPU sync), each bucket padded only to
            its own longest member and kept under the token budget; results scattered back to env order"""
            if obs.shape[0] * (max_l + extra_tok) <= roll_budget:
                # common case: one pass, no sorting
                pre = rollout_kwargs(conds, dev)
                lg, vv, ex = actor(obs, tok, tokf, mask, ib, max_len=max_l, return_extra=True, **pre)
                return lg, vv, ex.get("aux")
            order_np = np.argsort(lens_np, kind="mergesort")
            lens_list = lens_np[order_np].tolist()
            chunks = bucket_chunks(lens_list, roll_budget, max_chunks=2, extra_tokens=extra_tok)
            order = torch.from_numpy(order_np).to(obs.device, dtype=torch.long, non_blocking=True)
            logits = torch.empty((obs.shape[0], E.NUM_ACTIONS), dtype=torch.float32, device=obs.device)
            value = torch.empty((obs.shape[0],), dtype=torch.float32, device=obs.device)
            aux = torch.empty((obs.shape[0], N_AUX), dtype=torch.float32, device=obs.device) if use_aux else None
            for a_, b_ in chunks:
                j = order[a_:b_]
                lm = max(1, lens_list[b_ - 1])
                pre = rollout_kwargs(conds, dev, order_np[a_:b_])
                lg, vv, ex = actor(obs[j], tok[j, :lm], tokf[j, :lm], mask[j], ib[j], max_len=lm, return_extra=True, **pre)
                logits[j] = lg.float(); value[j] = vv.float()
                if use_aux:
                    aux[j] = ex["aux"].float()
            return logits, value, aux

        t_macro = float(pc.get("temp_macro", 1.0))
        t_macro_draft = float(pc.get("temp_macro_draft", t_macro))        # REWARDS / BOSS_RELIC / CARD_SELECT
        t_macro_route = float(pc.get("temp_macro_route", t_macro))        # Neow + Act 1/2 MAP near-greedy lock
        eps_macro = float(pc.get("explore_macro", 0.0))   # epsilon-uniform mixing on out-of-combat decisions
        eps_boss_relic = float(pc.get("explore_boss_relic", eps_macro))   # higher exploration on Boss Relic screen
        eps_neow = float(pc.get("explore_neow", eps_macro))               # higher exploration on Neow blessing screen
        print(f"[macro] start={self.ent_macro_start} coef={macro_entropy_coef(pc,self.global_step,self.ent_macro_start)} schedule={pc.get('ent_macro_anneal')} temp={t_macro} draft={t_macro_draft} route={t_macro_route} ent_scale(draft/route)={pc.get('ent_macro_draft_scale',0.4)}/{pc.get('ent_macro_route_scale',0.0)} eps={eps_macro} boss={eps_boss_relic} neow={eps_neow} rare={sorted(self.explorer.types) if self.explorer.enabled else []}", flush=True)
        eps_any = eps_macro > 0 or eps_boss_relic > 0 or eps_neow > 0
        lay_map = {n: s for n, s, _ in self.obs_layout}
        scr0 = lay_map["screen"]
        rw_col = scr0 + 2                                 # ScreenState::REWARDS
        boss_rel_col = scr0 + 3                           # ScreenState::BOSS_RELIC_REWARDS
        cs_col = scr0 + 4                                 # ScreenState::CARD_SELECT
        map_col = scr0 + 5                                # ScreenState::MAP_SCREEN
        run0 = lay_map["run"]                             # act1=run0+5, act2=run0+6
        neow_col = lay_map["event"] + 5                   # Event::NEOW (only set on EVENT_SCREEN)

        rx = self.explorer if self.explorer.enabled else None
        if rx is not None:
            rx.tau = t_macro   # explore_rare solves its bias for the tempered macro sampling distribution

        def collect(b):
            host = {k: getattr(b, k).numpy() for k in ("obs", "tok", "tokf", "mask")}
            try:
                t0 = time.time()
                t_combat = self.temp_combat_live          # snapshot once per rollout (thread-safe with async_collect)
                temp_on = t_combat != 1.0 or t_macro != 1.0 or t_macro_draft != 1.0 or t_macro_route != 1.0 or eps_any or rx is not None
                b.versions=np.empty((T,N),np.int64)
                b.finished, b.crashed = [], []
                b.rx = []
                b.sil_events.clear()
                ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
                in_flight = [False] * len(halves)

                def step_infer(t_idx, h_idx):
                    w_lo, w_hi = halves[h_idx]
                    lo, hi = w_lo * epw, w_hi * epw
                    obs, tok, tokf, mask, ib, lens_np, max_l = fetch(lo, hi)
                    conds = host_conditions(actor, sb["obs"][lo:hi], sb["mask"][lo:hi], E.LAYOUT) if host_idx else None
                    b.tok_len[t_idx, lo:hi] = lens_np
                    versions=sb["version"][lo:hi].copy()
                    b.versions[t_idx,lo:hi]=versions
                    assert ((versions==-1)|(versions==self.update)).all()
                    with torch.autocast(**amp):
                        if versions.min()==self.update:
                            logits, value, aux_p = infer(obs, tok, tokf, mask, ib, lens_np, max_l, conds)
                        else:
                            logits=torch.zeros((hi-lo,E.NUM_ACTIONS),device=dev)
                            value=torch.zeros(hi-lo,device=dev)
                            aux_p=torch.zeros((hi-lo,N_AUX),device=dev) if use_aux else None
                            rows=np.flatnonzero(versions==self.update)
                            if len(rows):
                                idx=torch.from_numpy(rows).to(dev)
                                lm=max(1,int(lens_np[rows].max()))
                                pre=rollout_kwargs(conds, dev, rows)
                                lg,vv,ex=actor(obs[idx],tok[idx,:lm],tokf[idx,:lm],mask[idx],ib[idx],max_len=lm,return_extra=True,**pre)
                                logits[idx]=lg.float()
                                value[idx]=vv.float()
                                if use_aux:aux_p[idx]=ex["aux"].float()
                    # Snapshot shared rows before send_step lets workers overwrite them.
                    np.copyto(host["obs"][t_idx, lo:hi], sb["obs"][lo:hi])
                    np.copyto(host["tok"][t_idx, lo:hi, :max_l], sb["tok"][lo:hi, :max_l])
                    np.copyto(host["tokf"][t_idx, lo:hi, :max_l], sb["tokf"][lo:hi, :max_l])
                    np.copyto(host["mask"][t_idx, lo:hi], sb["mask"][lo:hi], casting="unsafe")
                    raw_logits = logits.float()
                    rx_c = None
                    if rx is not None:
                        # explore_rare: add the one-sided quantile bias to the offered rare options (never on greedy
                        # eval envs); the margins of every offer are recorded from the unbiased raw logits
                        rx_c = rx.candidates(sb["obs"][lo:hi], sb["tok"][lo:hi], sb["tok_len"][lo:hi],
                                             sb["mask"][lo:hi], eval_np[lo:hi])
                        bmat, rx_m = rx.apply(raw_logits, mask, *rx_c)
                        logits = raw_logits + bmat
                    if temp_on:
                        # per-decision-type sampling temperature (decoupled PPO, Hilton et al. 2021): actions are
                        # sampled from the tempered mu; the learner clips against the untempered pi_old and
                        # corrects pi_old/mu with a separate truncated importance weight
                        tau = torch.where(ib, logits.new_tensor(t_combat if temp_on else 1.0),
                                          logits.new_tensor(t_macro if temp_on else 1.0))
                        if t_macro_draft != t_macro:
                            is_draft = (~ib) & ((obs[:, rw_col] > 0.5) | (obs[:, boss_rel_col] > 0.5) | (obs[:, cs_col] > 0.5))
                            tau = torch.where(is_draft, logits.new_tensor(t_macro_draft), tau)
                        is_route_lock = None
                        if t_macro_route != t_macro:
                            is_route_lock = (~ib) & ((obs[:, neow_col] > 0.5) | (obs[:, map_col] > 0.5))
                            tau = torch.where(is_route_lock, logits.new_tensor(t_macro_route), tau)
                        logits = (logits if rx is not None else raw_logits) / tau.unsqueeze(1)
                    if eps_any:
                        # out-of-combat exploration (spirenet: strategic exploration): mu = (1-eps) pi + eps uniform
                        # over the legal actions, so options the policy has given up on (v6: shop card removal 1 of
                        # 722 times; v9: Runic Pyramid / Neow slots 0%) keep being tried; same decoupled correction
                        eps = torch.where(ib, logits.new_tensor(0.0), logits.new_tensor(eps_macro if eps_any else 0.0))
                        if eps_any and eps_boss_relic != eps_macro:
                            eps = torch.where((~ib) & (obs[:, boss_rel_col] > 0.5), logits.new_tensor(eps_boss_relic), eps)
                        if eps_any and eps_neow != eps_macro:
                            eps = torch.where((~ib) & (obs[:, neow_col] > 0.5), logits.new_tensor(eps_neow), eps)
                        if t_macro_route != t_macro and is_route_lock is not None:
                            eps = torch.where(is_route_lock, logits.new_tensor(0.0), eps)
                        eps = eps.unsqueeze(1)
                        uni = mask.float() / mask.float().sum(1, keepdim=True).clamp(min=1)
                        probs = (1 - eps) * torch.softmax(logits, -1) + eps * uni
                        dist = torch.distributions.Categorical(probs=probs)
                    else:
                        dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    ev = eval_t[lo:hi]
                    if n_eval > 0:
                        a = torch.where(ev, raw_logits.argmax(-1), a)   # greedy evaluation envs
                    a_np = a.cpu().numpy()
                    pool.send_step(a_np, w_lo, w_hi)
                    in_flight[h_idx] = True
                    b.act[t_idx, lo:hi] = a
                    lp = dist.log_prob(a)
                    b.logp[t_idx, lo:hi] = lp
                    b.logp_old[t_idx, lo:hi] = (F.log_softmax(raw_logits, -1).gather(1, a.unsqueeze(1)).squeeze(1)
                                                if temp_on else lp)
                    if sil_enabled:
                        b.sil_top[t_idx,lo:hi] = raw_logits.softmax(-1).amax(-1)
                    b.val[t_idx, lo:hi] = value
                    b.ib[t_idx, lo:hi] = ib
                    if use_aux:
                        b.aux_p[t_idx, lo:hi] = aux_p
                    if rx_c is not None:
                        b.boost[t_idx, lo:hi] = bmat.gather(1, a.unsqueeze(1)).squeeze(1) > 0
                        r_, a_, k_ = rx_c
                        if r_.size:
                            dec = rx.decided(r_, a_, k_, a_np)
                            if dec.any():
                                b.rx.append((k_[dec], rx_m.cpu().numpy()[dec], (a_np[r_] == a_)[dec]))

                def recv_half(t_idx, h_idx):
                    w_lo, w_hi = halves[h_idx]
                    lo, hi = w_lo * epw, w_hi * epw
                    finished, crashed = pool.recv_step(w_lo, w_hi, b.sil_events if sil_enabled else None, t_idx)
                    in_flight[h_idx] = False
                    b.crashed.extend(crashed)
                    b.rew[t_idx, lo:hi] = sb["rew"][lo:hi]
                    b.done[t_idx, lo:hi] = sb["done"][lo:hi]
                    if use_aux:
                        b.aux_r[t_idx, lo:hi] = sb["aux"][lo:hi]
                        b.aux_cut[t_idx, lo:hi] = sb["aux_cut"][lo:hi]
                    for meta in finished: meta["_t"] = t_idx
                    b.finished.extend(finished)

                with ctx, torch.no_grad():
                    b.tok.zero_()  # padded tail stays 0 while each step only writes [:max_l]
                    try:
                        # One full batch. Workers step while we record policy statistics.
                        for h_idx in range(len(halves)):
                            if abort.is_set():
                                raise RuntimeError("collector aborted")
                            step_infer(0, h_idx)
                        for t in range(1, T):
                            for h_idx in range(len(halves)):
                                recv_half(t - 1, h_idx)
                                if (sb["version"] == -1).all():
                                    b.versions[t:]=-1
                                    b.done[t:]=0
                                    if stream is not None:
                                        stream.synchronize()
                                    b.t=time.time()-t0
                                    b.error=None
                                    return
                                if abort.is_set():
                                    raise RuntimeError("collector aborted")
                                step_infer(t, h_idx)
                        for h_idx in range(len(halves)):
                            recv_half(T - 1,h_idx)
                    finally:
                        for h_idx in range(len(halves)):
                            if in_flight[h_idx]:
                                w_lo, w_hi = halves[h_idx]
                                try:
                                    pool.recv_step(w_lo, w_hi)
                                except Exception:
                                    pass
                                in_flight[h_idx] = False
                if stream is not None:
                    stream.synchronize()
                b.t = time.time() - t0
                b.error = None
            except BaseException as ex:  # surface collector errors in the main thread
                b.error = ex

        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(dev))
        abort = threading.Event()
        live_th = [None]  # the collector thread that may still be running (joined in finally)

        # Only the collector writes pending. Do not touch Groups, SIL or the
        # learner's buffer on this thread. Join before advancing the epoch.
        pause = threading.Event()

        def prefetch(version):
            for buf in spare:
                if pause.is_set() or abort.is_set():
                    break
                buf.version = version
                collect(buf)
                pending.append(buf)
                if buf.error is not None or buf.crashed:
                    break

        def ingest(buf):
            if buf.error is not None:
                raise buf.error
            if buf.crashed:
                raise RuntimeError(f"RLOO worker restarted: {buf.crashed}")
            if sil_buf is not None:
                sil_buf.ingest(buf)
            groups.ingest(buf, train_cols, use_aux, self.update)

        if _GN_DEBUG and hasattr(self.net, "base_head"):
            def _hook(mod, inp, out):
                if torch.is_grad_enabled():
                    self.net._dbg_hin = inp[0].detach()
            self.net.base_head.register_forward_hook(_hook)
        # Single FIFO owner for Groups and SIL. A completed collection stream
        # has already synchronized before handing a buffer to this worker.
        io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episodes") if overlap_ingest else None
        staging = None
        if pc.get("stage_learner_obs", True) and dev.type == "cuda":
            staging = ObsStager(pc["minibatch"], E.OBS_SIZE, dev)
        def finish_segment(buf, number, oldslots, queued):
            nonlocal hits
            ingest(buf)
            complete = sum(len(g[2]) == rg_sz for g in groups.ready)
            if complete >= pc["group_target"] and hits is None:
                hits = (number, complete, oldslots, queued, round(time.time()-t0,2))
                print("GATE", self.update, hits, flush=True)
            return complete
        try:
            while not self.stop:
                actor.eval()
                hits=None
                t0=time.time()
                all_finished,all_crashed,all_rx = [],[],[]
                collect_time = 0.
                segments = 0
                # The pool has already advanced past these segments. Replay
                # them in order before looking at live slots or publishing.
                outstanding = []
                consumed = len(pending)
                while pending:
                    buf = pending.popleft()
                    if buf.version != self.update - 1 or (buf.versions != buf.version).any():
                        raise RuntimeError("prefetched trajectory crossed actor versions")
                    if io is None:
                        ingest(buf)
                    else:
                        outstanding.append(io.submit(ingest, buf))
                    all_finished.extend(buf.finished)
                    all_rx.extend(buf.rx)
                    segments += 1
                while True:
                    cur.version = self.update
                    collect(cur)
                    for task in outstanding:
                        task.result()
                    outstanding.clear()
                    if cur.error is not None:
                        raise cur.error
                    segments += 1
                    collect_time += cur.t

                    all_finished.extend(cur.finished)
                    all_rx.extend(cur.rx)
                    oldslots = 0  # no previous policy, inactive rows carry -1
                    queued = sum(v < self.update for q in (pool.tickets,pool.dead_tickets) for v,_,_ in q)
                    # A group needs at least one non-eval terminal lane to finish.
                    # Never speculate past a possible publication boundary.
                    drained = bool((sb["version"] == -1).all())
                    if drained:
                        assert not pool.tickets and not pool.dead_tickets
                    ready = sum(len(g[2]) == rg_sz for g in groups.ready)
                    may_publish = drained and ready + sum(
                        not x.get("eval") and not x.get("practice") for x in cur.finished
                    ) >= pc["group_target"]
                    if io is None:
                        complete = finish_segment(cur, segments, oldslots, queued)
                    else:
                        job = io.submit(finish_segment, cur, segments, oldslots, queued)
                        if may_publish or drained:
                            complete = job.result()
                        else:
                            outstanding.append(job)
                            cur, alternate = alternate, cur
                            complete = 0
                    if drained:
                        assert not groups.pending and not groups.active
                        assert complete and not outstanding
                        print("WAVE",self.update,"fill",round(groups.steps/(segments*T*len(train_cols)),4),
                              "groups",complete,"eval",sum(bool(x['eval']) for x in all_finished),flush=True)
                        assert len(all_finished)==N and len({m["env"] for m in all_finished})==N
                        groups.target=groups.steps
                        print("PUBLISH",self.update,segments,complete,round(time.time()-t0,2),flush=True)
                        batch=groups.pop(self.update,dev)
                        assert batch.age<=1 and not groups.steps
                        assert batch.age==0
                        break
                    if (self.stop or (self.stop_at_time and time.time() >= self.stop_at_time)
                            or os.path.exists(os.path.join(self.ckpt.dir,"STOP"))):
                        self.stop = True
                        break
                    if segments >= int(pc.get("max_collect_segments",512)):
                        raise RuntimeError(f"No complete batch after {segments} chunks: {groups.stats}")
                if self.stop:
                    stop_file = os.path.join(self.ckpt.dir,"STOP")
                    if os.path.isfile(stop_file):
                        os.remove(stop_file)
                    break
                cur.finished,cur.crashed,cur.rx = all_finished,all_crashed,all_rx
                # bookkeeping and curriculum first: the collector thread is idle here, so pool.set_asc_probs
                # cannot race with pool.step in the collector
                if rx is not None:
                    if cur.rx:
                        rx.fold(np.concatenate([x[0] for x in cur.rx]), np.concatenate([x[1] for x in cur.rx]),
                                np.concatenate([x[2] for x in cur.rx]))
                    else:
                        rx.fold(np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, bool))
                for w, err in cur.crashed:
                    print(f"[worker {w} crashed, restarted] {err.strip().splitlines()[-1] if err else ''}", flush=True)
                evals = [x for x in cur.finished if x.get("eval")]
                geps.extend(evals)
                runs = [x for x in cur.finished if not x.get("practice") and not x.get("eval") and not x.get("dead_seed")]
                dseps.extend(x for x in cur.finished if x.get("dead_seed"))
                peps.extend(x for x in cur.finished if x.get("practice"))
                eps.extend(runs)
                eps_since_best += len(runs)
                self.episodes_total += len(runs)
                for x in (evals if self.curr.greedy_eval else runs):
                    if not x.get("error"):
                        self.curr.add(int(x.get("asc", 20)), bool(x["won"]))
                if self.curr.enabled and self.update % int(cfg.get("curriculum", {}).get("check_every_updates", 20)) == 0:
                    if self.curr.update():
                        pool.set_asc_probs(self.curr.probs(), self.curr.eval_probs())
                        print(f"[curriculum] level up: a*={self.curr.level}  mix=" + ", ".join(f"A{a}:{p:.0%}" for a, p in enumerate(self.curr.probs()) if p > 0), flush=True)
                        r4 = self._ror_act4_target()
                        if r4 is not None and r4 != ror4_live:
                            ror4_live = r4
                            pool.set_ror_act4_fraction(r4)
                            print(f"[practice] ror_act4_frac -> {r4:.2f} (a*={self.curr.level})", flush=True)
                # All previous-version tickets and slots have drained. While
                # the learner mutates its own weights, every slot uses actor u.
                last_update = self.stop_at_update and self.update + 1 >= self.stop_at_update
                if spare and async_collect and not serial_warmup and not last_update:
                    pause.clear()
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    th = threading.Thread(target=prefetch, args=(self.update,), daemon=True)
                    th.start()
                    live_th[0] = th
                elif serial_warmup:
                    serial_warmup -= 1

                t_roll = collect_time
                t_upd0 = time.time()
                self.net.train()
                prepare(batch,self.net,amp,pc,compute_advantages,lambda_returns,CUT_DAMAGE,AUX_CUT)
                M_tr = len(batch.act)
                tr_idx_np = np.arange(M_tr)
                len_all = batch.tok_len
                adv_t,ret_t = batch.adv,batch.ret
                if use_aux:
                    aux_t = batch.aux_target
                    no_win = torch.from_numpy((batch.aux_cut & NO_RUN_WIN)!=0).to(dev)
                f_obs,f_tok,f_tokf = batch.obs,batch.tok,batch.tokf
                f_mask,f_act,f_logp,f_ib = batch.mask,batch.act,batch.logp_old,batch.ib
                f_fatal = getattr(batch, "fatal_t", torch.zeros_like(f_ib))
                f_isw = (f_logp-batch.logp).clamp(max=math.log(float(pc.get("is_clip",2.)))).exp()
                if rx is not None:
                    f_isw = torch.where(batch.boost,f_isw.clamp(min=rx.is_floor),f_isw)
                rloo_metrics = dict(groups.stats, max_age=batch.age, macro_steps=batch.macro_changed,
                                    trained_steps=M_tr, chunks=segments, buffered_steps=groups.steps)
                rloo_metrics["boosted_frac_macro"] = float((batch.boost & ~f_ib).sum()) / max(1,int((~f_ib).sum()))
                del batch
                mb = pc["minibatch"]
                budget = int(pc.get("token_budget", 160_000))  # max samples*tokens per forward pass
                b_max_chunks = int(pc.get("bucket_max_chunks", 3))
                b_oh_tokens = int(pc.get("bucket_overhead_tokens", 180_000))
                use_compact = bool(getattr(self.net, "_compact_blocks", False))
                if use_compact:
                    _ms, _mst = self.net.mon_start, self.net.mon_stride
                    _mon = f_obs[:, _ms:_ms + 5 * _mst].view(M_tr, 5, _mst)
                    _mp = _mon[..., 1] > 0.5
                    if self.net.mon_halfdead:
                        _mp = _mp | (_mon[..., self.net.mon_halfdead_off] > 0.5)
                    true_len_all = (1 + _mp.sum(1).cpu().numpy()[tr_idx_np] + len_all).astype(np.int32)
                f_len = (f_tok[..., 0] > 0).sum(-1)
                stats = collections.defaultdict(list)
                kc = kpi = 0.0
                if self.teacher is not None:
                    kc, kpi = self._kick_coefs()
                    stats["kick_coef"].append(kc)
                    stats["kick_pi_coef"].append(kpi)
                    if kpi == 0.0:
                        print("[kickstart] teacher fully faded out -> pure PPO from here", flush=True)
                        self.teacher = None
                        torch.cuda.empty_cache()
                self.kick_coef = kc
                c2_boost = float(pc.get("cand2_new_boost", 1.0))
                c2_cap = float(pc.get("cand2_new_boost_cap", 2.0))
                c2_w = (self.net.cand[2].weight if (c2_boost > 1.0 and hasattr(self.net, "cand")
                        and self.net.cand[2].weight.shape[1] == 128) else None)
                c2_active = bool(c2_w is not None and c2_w[:, 64:].float().norm().item() < c2_cap)
                macro_coef = macro_entropy_coef(pc, self.global_step, self.ent_macro_start)
                sil_nlls = []
                sil_due = sil_offsets(self.global_step, M_tr, mb, int(ds_cfg.get("sil_interval_steps", 0))) if sil_enabled else set()
                for epoch in range(pc["epochs"]):
                    perm_cpu = torch.randperm(M_tr, device=dev).cpu().numpy()
                    kls = []
                    for s in range(0, M_tr, mb):
                        sel = perm_cpu[s:s + mb]
                        n_mb = int(sel.size)
                        # length bucketing on CPU (zero per-minibatch GPU->CPU sync; preserves GPU randperm stream)
                        if use_compact:
                            sel_tlen = true_len_all[sel]
                            sel_clen = len_all[sel]
                            order = np.argsort(sel_tlen, kind="stable")
                            tlen_list = sel_tlen[order].tolist()
                            clen_ord = sel_clen[order]
                            chunks = bucket_chunks(tlen_list, budget, max_chunks=b_max_chunks,
                                                   overhead_tokens=b_oh_tokens, extra_tokens=0)
                        else:
                            sel_len = len_all[sel]
                            order = np.argsort(sel_len, kind="stable")
                            lens_list = sel_len[order].tolist()
                            chunks = bucket_chunks(lens_list, budget, max_chunks=b_max_chunks,
                                                   overhead_tokens=b_oh_tokens, extra_tokens=extra_tok)
                        cpu_idx = torch.from_numpy(tr_idx_np[sel][order])
                        idx = cpu_idx.to(dev, non_blocking=True)
                        for o in self.opts:
                            o.zero_grad(set_to_none=True)
                        acc = torch.zeros(9, device=dev)  # kl, pg, v, clipfrac, ent_c, ent_m, kick_kl, v_mse, aux
                        cnt = torch.zeros(2, device=dev)
                        if staging is not None and not f_obs.is_cuda:
                            observations = staging.batches(f_obs, cpu_idx, chunks)
                        else:
                            observations = ((ms, me, f_obs[idx[ms:me]] if f_obs.is_cuda
                                             else f_obs[cpu_idx[ms:me]].to(dev)) for ms, me in chunks)
                        for ms, me, obs_j in observations:
                            j = idx[ms:me]
                            w = j.numel() / n_mb
                            if use_compact:
                                lm = max(1, int(clen_ord[ms:me].max()))
                                mv = max(1, int(tlen_list[me - 1]))
                            else:
                                lm = max(1, lens_list[me - 1])
                                mv = None
                            tok_j = f_tok[j, :lm]
                            tokf_j = f_tokf[j, :lm]
                            mask_j = f_mask[j]
                            ibm = f_ib[j]
                            t_logits = t_v = None
                            if kpi > 0:
                                # teacher first: its activations are freed before the student's graph is built
                                # (run after, both peaks stacked: OOM on the 8G laptop with a 5-layer student)
                                with torch.no_grad(), torch.autocast(**amp):
                                    t_logits, t_v = self.teacher(obs_j, tok_j, tokf_j, mask_j, ibm, max_len=lm)
                            with torch.autocast(**amp):
                                if use_compact:
                                    logits, v, ex = self.net(obs_j, tok_j, tokf_j, mask_j, ibm, max_len=lm, return_extra=True, max_valid=mv)
                                else:
                                    logits, v, ex = self.net(obs_j, tok_j, tokf_j, mask_j, ibm, max_len=lm, return_extra=True)
                            logp_all = F.log_softmax(logits.float(), -1)
                            newlogp = logp_all.gather(1, f_act[j].unsqueeze(1)).squeeze(1)
                            logratio = newlogp - f_logp[j]
                            ratio = logratio.clamp(-10.0, 10.0).exp()
                            A = adv_t[j]
                            # decoupled PPO + dual-clip (Ye et al. 2020): clip pi_new/pi_old on both sides,
                            # and cap negative-advantage ratio at dual_clip (default 3.0) so a single off-policy
                            # / rare-explore outlier with ratio >> 1 and A < 0 cannot explode pg & grad_norm.
                            pg_obj = torch.min(ratio * A, ratio.clamp(1 - clip_lo_cfg, 1 + clip_hi_cfg) * A)
                            dual_c = float(pc.get("dual_clip", 3.0))
                            if dual_c > 1.0:
                                pg_obj = torch.where(A < 0, torch.max(pg_obj, dual_c * A), pg_obj)
                            # dead-action floor: A < 0 and pi_new(a) already < e^floor -> no further push-down.
                            # d logp/d logit = 1 - p never vanishes as p -> 0, so explore-forced picks of a ~0-prob
                            # option (explore_rare floors pi_old/mu at 0.2) drove the other Neow logits to -1e7 on
                            # watcher_v2 (trunk output 8e5, every minibatch with a Neow sample clipped ~500x)
                            lp_floor = pc.get("neg_logp_floor", -10.0)
                            if lp_floor is not None:
                                pg_obj = torch.where((A < 0) & (newlogp.detach() < float(lp_floor)),
                                                     pg_obj.detach(), pg_obj)
                            pg = -(f_isw[j] * pg_obj).mean()
                            p = logp_all.exp()
                            ent = -(p * logp_all.masked_fill(~mask_j, 0.0)).sum(-1)
                            ent_m_coef = torch.full_like(ent, macro_coef)
                            if t_macro_route != t_macro:
                                ent_route_scale = float(pc.get("ent_macro_route_scale", 0.0))
                                is_rt_j = (~ibm) & ((obs_j[:, neow_col] > 0.5) | (obs_j[:, map_col] > 0.5))
                                ent_m_coef = torch.where(is_rt_j, ent_m_coef * ent_route_scale, ent_m_coef)
                            if t_macro_draft != t_macro:
                                ent_draft_scale = float(pc.get("ent_macro_draft_scale", 0.4))
                                is_dr_j = (~ibm) & ((obs_j[:, rw_col] > 0.5) | (obs_j[:, boss_rel_col] > 0.5) | (obs_j[:, cs_col] > 0.5))
                                ent_m_coef = torch.where(is_dr_j, ent_m_coef * ent_draft_scale, ent_m_coef)
                            ent_coef = torch.where(ibm, torch.full_like(ent, pc["ent_combat"]), ent_m_coef)
                            if kpi > 0 and self.kick.get("ent_scale"):
                                ent_coef = ent_coef * (1.0 - kpi)
                            vm = (~f_fatal[j]).float()
                            vn = vm.sum().clamp_min(1.0)
                            v_mse = (0.5 * (v.float() - ret_t[j]).pow(2) * vm).sum() / vn
                            if use_hl:
                                # HL-Gauss: cross-entropy against a Gaussian-smeared target over the value bins
                                tgt = self.net.hl_target(ret_t[j])
                                v_loss = (-(tgt * F.log_softmax(ex["v_logits"], -1)).sum(-1) * vm).sum() / vn
                                loss = pg + pc.get("hl_coef", pc["vf_coef"]) * v_loss - (ent_coef * ent).mean()
                            else:
                                v_loss = v_mse
                                loss = pg + pc["vf_coef"] * v_loss - (ent_coef * ent).mean()
                            if use_aux:
                                aux_loss = auxiliary_loss(ex["aux"], aux_t[j], no_win[j])
                                loss = loss + float(pc.get("aux_coef", 0.5)) * aux_loss
                            else:
                                aux_loss = v_mse.new_zeros(())
                            kick_kl = None
                            if kpi > 0:
                                t_logp = F.log_softmax(t_logits.float(), -1)
                                kick_kl = (t_logp.exp() * (t_logp - logp_all)).masked_fill(~mask_j, 0.0).sum(-1).mean()
                                kick_v = 0.5 * (v.float() - t_v.float()).pow(2).mean()
                                loss = loss + kpi * self.kick.get("pi_coef", 1.0) * kick_kl + kc * self.kick.get("v_coef", 0.5) * kick_v
                            if _GN_DEBUG:
                                logits.retain_grad()
                                _hin = getattr(self.net, "_dbg_hin", None)
                                if _hin is not None:
                                    hn = _hin.float().norm(dim=1)
                                    kk = int(hn.argmax())
                                    if float(hn[kk]) > 3 * float(hn.median()):
                                        lgk = logits[kk].float(); mkk = mask_j[kk]
                                        print(f"[gn-debug] h-norm max={float(hn[kk]):.3g} median={float(hn.median()):.3g} "
                                              f"act={int(f_act[j][kk])} A={float(A[kk]):.3f} ib={bool(ibm[kk])} "
                                              f"legal={mkk.nonzero().flatten().tolist()[:12]} "
                                              f"logits_legal={[round(x, 2) for x in lgk[mkk].tolist()[:12]]} "
                                              f"obs_absmax={float(obs_j[kk].abs().max()):.3g}@{int(obs_j[kk].abs().argmax())}",
                                              flush=True)
                            scaler.scale(loss * w).backward()
                            if _GN_DEBUG and logits.grad is not None:
                                with torch.no_grad():
                                    gr = logits.grad.float().norm(dim=1) * n_mb
                                    k = int(gr.argmax())
                                    if float(gr[k]) > 50:
                                        lg = logits[k].float()
                                        mk = mask_j[k]
                                        print(f"[gn-debug] sample grad*n={float(gr[k]):.1f} act={int(f_act[j][k])} "
                                              f"A={float(A[k]):.3f} ratio={float(ratio[k]):.4g} isw={float(f_isw[j][k]):.3f} "
                                              f"logp_old={float(f_logp[j][k]):.3f} logp_new={float(newlogp[k]):.3f} "
                                              f"ib={bool(ibm[k])} n_legal={int(mk.sum())} legal={mk.nonzero().flatten().tolist()[:12]} "
                                              f"logits_legal={[round(x, 2) for x in lg[mk].tolist()[:12]]} "
                                              f"max|logit|={float(lg.abs().max()):.3g} "
                                              f"top_grad={[(int(i), round(float(logits.grad[k, i]) * n_mb, 2)) for i in torch.topk(logits.grad[k].float().abs(), 3).indices]}",
                                              flush=True)
                            with torch.no_grad():
                                ibf = ibm.float()
                                kkl = w * kick_kl if kick_kl is not None else acc.new_zeros(())
                                # clamp logratio in k3 KL so 1 extreme off-policy sample (logratio >> 5)
                                # doesn't blow up mean KL to 1e6 and slam adaptive lr_mult to the floor
                                lr_k = logratio.clamp(-5.0, 5.0)
                                kl_k3 = (lr_k.exp() - 1) - lr_k
                                acc += torch.stack([w * kl_k3.mean(), w * pg, w * v_loss,
                                                    w * ((ratio - 1).abs() > pc["clip"]).float().mean(),
                                                    (ent * ibf).sum(), (ent * (1 - ibf)).sum(), kkl,
                                                    w * v_mse.detach(), w * aux_loss.detach()])
                                cnt += torch.stack([ibf.sum(), (1 - ibf).sum()])
                        # Once per rollout, accumulate alongside PPO before the shared unscale/clip/step.
                        sil_used = False
                        if sil_buf is not None and epoch == 0 and s in sil_due:
                            batch_s = sil_buf.sample(sil_batch, dev, sil_max_reuses)
                            if batch_s is not None:
                                aux_s, nll_s = imitation_loss(self.net, batch_s, amp, sil_nll_cap)
                                scaler.scale(sil_coef * aux_s).backward()
                                sil_used = True
                                del aux_s, batch_s
                        for o in self.opts:
                            scaler.unscale_(o)
                        gn = torch.nn.utils.clip_grad_norm_(self._gn_params, pc["max_grad_norm"])
                        # one GPU->CPU sync for grad norm + all minibatch metrics (replaces 3 separate syncs)
                        sv = torch.cat([acc, cnt, gn.reshape(1)]).tolist()
                        gn_v = sv[11]
                        if _GN_DEBUG and gn_v > _GN_DEBUG:
                            # debug: which parameters carry the big gradient (STS1AI_GN_DEBUG=<threshold>)
                            pn = sorted(((p.grad.float().norm().item(), n) for n, p in self.net.named_parameters()
                                         if p.grad is not None), reverse=True)[:8]
                            print(f"[gn-debug] gn={gn_v:.1f} " + " ".join(f"{n}={g:.2f}" for g, n in pn), flush=True)
                            bh = getattr(self.net, "base_head", None)
                            if bh is not None and bh.weight.grad is not None:
                                rn = bh.weight.grad.float().norm(dim=1)
                                top = torch.topk(rn, 5)
                                print("[gn-debug] base_head rows " + " ".join(
                                    f"a{int(k)}={float(v):.3f}" for v, k in zip(top.values, top.indices)), flush=True)
                        if math.isfinite(gn_v):
                            damp = self._old_blocks_damp()
                            if damp < 1.0:
                                gblks = set(getattr(self.net, "grown_blocks", ()))
                                old_ps = [p for n, p in self.net.named_parameters()
                                          if p.requires_grad and n.startswith("blocks.") and int(n.split(".")[1]) not in gblks]
                                saved_ps = [p.detach().clone() for p in old_ps]
                            c2_old = c2_w[:, 64:].detach().clone() if c2_active else None
                            for o in self.opts:
                                scaler.step(o)
                            if damp < 1.0:
                                with torch.no_grad():
                                    for p, sp in zip(old_ps, saved_ps):
                                        p.mul_(damp).add_(sp, alpha=1.0 - damp)
                            if c2_old is not None:
                                with torch.no_grad():
                                    c2_w[:, 64:].add_(c2_w[:, 64:] - c2_old, alpha=c2_boost - 1.0)
                            self._ema_update(pc.get("ema", 0.999))
                            if sil_used:
                                sil_buf.trained(sil_batch,sil_max_reuses)
                                sil_nlls.append(nll_s.item())
                        else:
                            stats["nonfinite"].append(1.0)
                        scaler.update()
                        a_, c_ = sv[:9], sv[9:11]
                        if use_hl:
                            stats["v_mse"].append(a_[7])
                        if use_aux:
                            stats["aux"].append(a_[8])
                        kls.append(a_[0])
                        stats["kl"].append(a_[0]); stats["pg"].append(a_[1]); stats["v"].append(a_[2]); stats["clipfrac"].append(a_[3])
                        if kpi > 0:
                            stats["kick_kl"].append(a_[6])
                        if c_[0] > 0:
                            stats["ent_combat"].append(a_[4] / c_[0])
                        if c_[1] > 0:
                            stats["ent_macro"].append(a_[5] / c_[1])
                        stats["gn"].append(gn_v)
                        stats["micro_batches"].append(len(chunks))
                    if np.mean(kls) > 1.5 * pc["target_kl"] and not self._kick_frozen():
                        stats["early_stop"].append(epoch)
                        break
                if kpi > 0 and stats.get("kick_kl"):
                    self.kick_kl_hist.append(float(np.mean([float(x) for x in stats["kick_kl"]])))
                t_upd = time.time() - t_upd0
                if dev.type == "cuda":
                    # the collector and learner use different CUDA streams whose cached blocks cannot be shared;
                    # return unused cache every update so reserved memory does not keep growing
                    if use_compact: del _mon, _mp
                    del f_obs, f_tok, f_tokf, f_mask, f_act, f_logp, f_isw, f_ib, f_len, adv_t, ret_t
                    if use_aux:
                        del aux_t
                if async_collect:
                    pause.set()
                    join_start = time.monotonic()
                    if live_th[0] is not None:
                        live_th[0].join()
                        live_th[0] = None
                    for buf in pending:
                        if buf.error is not None:
                            raise buf.error
                        if buf.crashed:
                            raise RuntimeError(f"RLOO prefetch worker restarted: {buf.crashed}")
                    join_sec = time.monotonic() - join_start
                    actor.load_state_dict(self.net.state_dict())
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    rloo_metrics.update(prefetch_used=consumed, prefetch_new=len(pending),
                                        prefetch_join_sec=join_sec)
                    print(f"[overlap] used={consumed} new={len(pending)} "
                          f"age={rloo_metrics['max_age']} join={join_sec:.3f}s", flush=True)
                self._check_lr_stage()
                self._adapt_lr(float(np.mean(stats["kl"])) if stats["kl"] else float("nan"))
                self.update += 1
                lr_f = self._set_lr()
                if self.stop_at_update and self.update >= self.stop_at_update:
                    self.stop = True
                if self.stop_at_time and time.time() >= self.stop_at_time:
                    self.stop = True
                stop_file = os.path.join(self.ckpt.dir, "STOP")
                if os.path.exists(stop_file):
                    os.remove(stop_file)
                    print("[STOP file] saving and exiting", flush=True)
                    self.stop = True
                self.global_step += M_tr

                pool.epoch_id=self.update
                sb["current"].fill(self.update)
                if not self.stop:
                    for pipe in pool.pipes:pipe.send("start_wave")
                    for w in range(nw):pool._expect_ready(w)
                    assert (sb["version"]==self.update).all()
                dt = time.time() - t0

                # ---- logging ----
                u, gs = self.update, self.global_step
                for key, vals in stats.items():
                    writer.add_scalar(f"train/{key}", float(np.mean(vals)), gs)
                writer.add_scalar("train/lr", self.cfg["ppo"]["lr"] * lr_f, gs)
                writer.add_scalar("train/lr_mult", self.lr_mult, gs)
                for opt in self.opts:
                    for group in opt.param_groups:
                        for tag in ("boss_lora", "combo_head", "attn_head_gate"):
                            if group.get(tag):
                                writer.add_scalar("train/lr_" + tag, group["lr"], gs)
                if pc.get("lr_stages"):
                    writer.add_scalar("train/lr_stage", self.lr_stage, gs)
                    writer.add_scalar("train/kl_lr_max", self._kl_lr_params()[1], gs)
                if self.cfg["ppo"].get("block_boost"):
                    writer.add_scalar("train/block_boost", self._block_boost_now(), gs)
                writer.add_scalar("train/ent_macro_coef", macro_coef, gs)
                writer.add_scalar("train/temp_combat", self.temp_combat_live, gs)
                for k_, v_ in self.eps_now.items():
                    writer.add_scalar(f"train/adam_eps_{k_}", v_, gs)
                if rx is not None:
                    smy = rx.summary()
                    for kk, vv in smy.items():
                        writer.add_scalar(f"explore/{kk}", vv, gs)
                    writer.add_scalar("explore/boosted_frac_macro", rloo_metrics["boosted_frac_macro"], gs)
                    for kind, name in (("boss_relic", "RUNIC_PYRAMID"), ("card", "APOTHEOSIS"), ("card", "BLOODLETTING"),
                                       ("card", "BERSERK"), ("card", "BURNING_PACT"), ("card", "OFFERING")):
                        kk = rx.key_of(kind, name)
                        if kk is not None:
                            writer.add_scalar(f"explore/realised_{name.lower()}", rx.rate(kk), gs)
                            writer.add_scalar(f"explore/bias_{name.lower()}", float(rx.bias[kk]), gs)
                    if self.update % 50 == 0:
                        top = np.argsort(-rx.bias)[:8]
                        top = [int(k_) for k_ in top if rx.bias[k_] > 0]
                        if top:
                            print("[explore_rare] " + f"{smy['n_boosted']} boosted / {smy['n_ready']} ready; top: " + ", ".join(
                                f"{rx.key_name(k_)} b={rx.bias[k_]:.2f} rate={rx.rate(k_):.1%} exp={rx.expected_rate(k_):.1%}" for k_ in top), flush=True)
                for tag,value in rloo_metrics.items():
                    writer.add_scalar("rloo/"+tag,value,gs)
                writer.add_scalar("perf/steps_per_sec", M_tr / dt, gs)
                writer.add_scalar("perf/rollout_sec", t_roll, gs)
                writer.add_scalar("perf/update_sec", t_upd, gs)
                writer.add_scalar("perf/worker_crashes", len(cur.crashed), gs)
                line = f"u{u} steps {gs/1e6:.2f}M  {M_tr/dt:,.0f} sps (roll {t_roll:.1f}s upd {t_upd:.1f}s"
                if dev.type == "cuda":
                    # current allocation (should stay flat; growth = leak) and this update's peak
                    line += f" mem {torch.cuda.memory_allocated()/2**30:.1f}G peak {torch.cuda.max_memory_allocated()/2**30:.1f}G"
                    writer.add_scalar("perf/gpu_mem_alloc_gb", torch.cuda.memory_allocated() / 2**30, gs)
                    writer.add_scalar("perf/gpu_mem_peak_gb", torch.cuda.max_memory_allocated() / 2**30, gs)
                    torch.cuda.reset_peak_memory_stats()
                line += ")"
                if eps:
                    e = list(eps)
                    wr = np.mean([x["won"] for x in e])
                    fl = np.mean([x["floor"] for x in e])
                    writer.add_scalar("game/win_rate", wr, gs)
                    writer.add_scalar("game/avg_floor", fl, gs)
                    writer.add_scalar("game/avg_return", np.mean([x["ret"] for x in e]), gs)
                    writer.add_scalar("game/episode_len", np.mean([x["len"] for x in e]), gs)
                    writer.add_scalar("game/bosses_killed", np.mean([x["bosses"] for x in e]), gs)
                    writer.add_scalar("game/elites_killed", np.mean([x["elites"] for x in e]), gs)
                    for act in (2, 3, 4):
                        writer.add_scalar(f"game/reach_act{act}", np.mean([x["act"] >= act for x in e]), gs)
                    writer.add_scalar("game/error_rate", np.mean([x["error"] for x in e]), gs)
                    writer.add_scalar("game/episodes_total", self.episodes_total, gs)
                    line += f"  win {wr*100:.1f}%  floor {fl:.1f}  eps {self.episodes_total}"
                    if self.curr.enabled:
                        writer.add_scalar("curriculum/level", self.curr.level, gs)
                        for a in self.curr.levels:
                            wa, na = self.curr.win_rate(a)
                            if na:
                                writer.add_scalar(f"curriculum/win_A{a}", wa, gs)
                        nxt_lvl = self.curr.next_level()
                        line += f"  a*={self.curr.level} A{nxt_lvl}-win {self.curr.win_rate(nxt_lvl)[0]*100:.0f}%"
                    if eps_since_best >= cfg.get("best_check_episodes", 300) and len(e) >= min(300, eps.maxlen):
                        # curriculum: best = furthest level (+ win rate one level up); otherwise win% + floor.
                        # floor term: greedy evaluation runs when there are enough (sampling noise hides the level)
                        fl_sel = float(np.mean([x["floor"] for x in geps])) if len(geps) >= 100 else fl
                        score = self.curr.score() * 1000 + fl_sel if self.curr.enabled else wr * 100 + fl_sel
                        eps_since_best = 0
                        if score > self.best_score:
                            self.best_score = score
                            self.ckpt.save_best(self.state())
                            line += "  [best]"
                if self.transfer:
                    rates, win, progress = boss_transfer_rates(self.boss_high, self.win_base, self.transfer,
                                                               self.global_step - self.transfer_start)
                    if win != cfg["env"]["reward"]["win"]:
                        pool.set_boss_reward(rates, win)
                    writer.add_scalar("reward/boss_transfer", progress, gs)
                    writer.add_scalar("reward/win", win, gs)
                    for act_id in (1, 2, 3):
                        writer.add_scalar(f"reward/boss_act{act_id}", rates[act_id], gs)
                # boss reward annealing (AlphaDefect: act 1 boss 0.5 -> 0.1 once its fights are won >= 90%, so the
                # policy stops over-valuing short-term attack cards that only serve the act 1 boss)
                ba = cfg["env"].get("reward", {}).get("boss_anneal") or {}
                if ba:
                    act_a = int(ba.get("act", 1))
                    if boss_hist.maxlen != int(ba.get("window", 300)):
                        boss_hist = collections.deque(boss_hist, maxlen=int(ba.get("window", 300)))
                    # real fights of full training runs (practice is sampled by learnability p(1-p), so its win
                    # rate sits near 50% by design): the act's boss was reached when the run got to its floor
                    boss_floor = {1: 16, 2: 33, 3: 50}.get(act_a, 99)
                    boss_hist.extend(dict(won=x["act"] > act_a or x["bosses"] >= act_a) for x in cur.finished
                                     if not x.get("practice") and not x.get("eval") and not x.get("error")
                                     and x["floor"] >= boss_floor)
                    # two-way and continuous (user 2026-12-04): reward = high at <= win_lo, low at >= win_hi, linear in
                    # between; re-checked every check_every_updates, so it rises again when a harder ascension
                    # mix (curriculum level up) pushes the act's boss win rate back down
                    if self.update % int(ba.get("check_every_updates", 50)) == 0 and len(boss_hist) >= int(ba.get("min_fights", 300)):
                        wr_b = float(np.mean([x["won"] for x in boss_hist]))
                        hi_r = float(ba.get("high", self.boss_high.get(act_a, 0.5)))
                        target_r = boss_anneal_reward(wr_b, ba, hi_r)
                        boss = {int(k): float(v) for k, v in cfg["env"]["reward"]["boss"].items()}
                        # dead band (min_change) + optional rate limit (max_step) so boss reward never jumps by
                        # -0.12 in a single update and shocks the Critic; endpoints (high / low) are always reached
                        cur_r = boss.get(act_a, hi_r)
                        lo_r = float(ba.get("low", ba.get("to", 0.15)))
                        max_step = float(ba.get("max_step", 0.0))
                        if max_step > 0:
                            new_r = round(cur_r + max(-max_step, min(max_step, target_r - cur_r)), 2)
                        else:
                            new_r = target_r
                        step_ok = abs(new_r - cur_r) >= float(ba.get("min_change", 0.05)) - 1e-9
                        end_ok = new_r in (hi_r, lo_r) and abs(new_r - cur_r) >= 0.005
                        if step_ok or end_ok:
                            print(f"[reward] act {act_a} boss win (full runs) {wr_b:.0%} over {len(boss_hist)} fights"
                                  f" -> act {act_a} boss reward {boss.get(act_a, hi_r)} -> {new_r}", flush=True)
                            boss[act_a] = new_r
                            cfg["env"]["reward"]["boss"] = boss
                            pool.set_boss_reward(boss)
                            if new_r < hi_r:
                                self.boss_annealed.add(act_a)
                            else:
                                self.boss_annealed.discard(act_a)
                    writer.add_scalar("reward/boss_act1", float(cfg["env"]["reward"]["boss"].get(1, 0.0)), gs)
                    if boss_hist:
                        writer.add_scalar(f"reward/boss_win_runs_act{act_a}", np.mean([x["won"] for x in boss_hist]), gs)
                # dynamic boss practice share (user 2026-12-04): every check_every_updates, from where recent lost
                # full runs died -> rises again when a level up makes the bosses kill more often
                bd = cfg["env"].get("practice", {}).get("boss_dynamic") or {}
                if bd:
                    death_hist.extend((x["floor"], bool(x["won"])) for x in cur.finished
                                      if not x.get("practice") and not x.get("eval") and not x.get("dead_seed")
                                      and not x.get("error") and not x.get("truncated"))
                    if self.update % int(bd.get("check_every_updates", 50)) == 0:
                        synth_base = self.act_weights_base if cfg["env"].get("practice", {}).get("synthetic_cold_start") else None
                        mix = practice_boss_mix(list(death_hist), bd, base_w=synth_base)
                        if mix is not None and (self.practice_mix is None or abs(mix[0] - self.practice_mix[0]) >= 0.01
                                                or any(abs(mix[1].get(a, 0) - (self.practice_mix[1] or {}).get(a, 0)) >= 0.02
                                                       for a in (mix[1] or {}))):
                            self.practice_mix = mix
                            pool.set_practice_mix(*mix)
                            print(f"[practice] boss share {mix[0]:.0%} (last {len(death_hist)} full runs)  per act "
                                  + ", ".join(f"{a}:{w:.0%}" for a, w in (mix[1] or {}).items()), flush=True)
                    if self.practice_mix is not None:
                        writer.add_scalar("practice/boss_share", self.practice_mix[0], gs)
                        for a_, w_ in (self.practice_mix[1] or {}).items():
                            writer.add_scalar(f"practice/boss_act_weight{a_}", w_, gs)
                # gentle dynamic act_weights for general practice (elite / hallway / rest-of-act)
                ad = cfg["env"].get("practice", {}).get("act_dynamic") or {}
                if ad:
                    act_hist.extend((x["floor"], bool(x["won"])) for x in cur.finished
                                    if not x.get("practice") and not x.get("eval") and not x.get("dead_seed")
                                    and not x.get("error") and not x.get("truncated"))
                    if self.update % int(ad.get("check_every_updates", 100)) == 0:
                        new_aw = practice_act_weights(list(act_hist), self.act_weights_base, ad)
                        if new_aw is not None:
                            cur_aw = self.act_weights_live or self.act_weights_base
                            min_ch = float(ad.get("min_change", 0.03))
                            if any(abs(new_aw.get(a, 0.0) - cur_aw.get(a, 0.0)) >= min_ch for a in (1, 2, 3, 4)):
                                self.act_weights_live = new_aw
                                pool.set_act_weights(new_aw)
                                print(f"[practice] act weights (last {len(act_hist)} full runs): "
                                      + ", ".join(f"{a}:{w:.0%}" for a, w in new_aw.items()), flush=True)
                    aw_log = self.act_weights_live or self.act_weights_base
                    for a_, w_ in aw_log.items():
                        writer.add_scalar(f"practice/gen_act_weight{a_}", w_, gs)
                new_elite = self._compute_elite_coef()
                if abs(new_elite - self.elite_coef_live) >= 1e-6:
                    self.elite_coef_live = new_elite
                    pool.set_elite_reward(new_elite)
                writer.add_scalar("reward/elite_coef", self.elite_coef_live, gs)
                new_mhp, new_php, new_b12, new_b3 = self._compute_hp_coefs()
                if (abs(new_mhp - self.hp_coef_live) >= 1e-6 or abs(new_php - self.prac_hp_coef_live) >= 1e-6
                        or abs(new_b12 - self.prac_hp_boss12_live) >= 1e-6 or abs(new_b3 - self.prac_hp_boss3_live) >= 1e-6):
                    self.hp_coef_live, self.prac_hp_coef_live, self.prac_hp_boss12_live, self.prac_hp_boss3_live = new_mhp, new_php, new_b12, new_b3
                    pool.set_hp_coef(new_mhp, new_php, new_b12, new_b3)
                writer.add_scalar("reward/hp_coef", self.hp_coef_live, gs)
                writer.add_scalar("practice/hp_coef", self.prac_hp_coef_live, gs)
                writer.add_scalar("practice/hp_coef_boss12", self.prac_hp_boss12_live, gs)
                writer.add_scalar("practice/hp_coef_boss3", self.prac_hp_boss3_live, gs)
                new_fr = self._compute_floor_refund()
                if abs(new_fr - self.floor_refund_live) >= 1e-6:
                    self.floor_refund_live = new_fr
                    pool.set_floor_refund(new_fr)
                writer.add_scalar("reward/floor_refund", self.floor_refund_live, gs)
                for k_, v_ in pool.bank_stats().items():
                    writer.add_scalar(k_, v_, gs)
                if peps:
                    pe = list(peps)
                    for kind, name in ((0, "elite"), (1, "boss"), (2, "hallway"), (3, "act"), (4, "ror")):
                        sub = [x for x in pe if x.get("kind") == kind and not x.get("rdeck")]
                        if sub:
                            pw = np.mean([x["won"] for x in sub])
                            writer.add_scalar(f"practice/{name}_win_rate", pw, gs)
                            line += f"  {name}-practice {pw*100:.0f}%"
                    sub = [x for x in pe if x.get("rdeck") and not x.get("synth")]
                    if sub:
                        writer.add_scalar("practice/random_deck_win_rate", np.mean([x["won"] for x in sub]), gs)
                    sub_s = [x for x in pe if x.get("synth")]
                    writer.add_scalar("practice/synthetic_share", len(sub_s) / len(pe), gs)   # min_synth_frac floor
                if dseps:
                    ds_l = list(dseps)
                    dwr = float(np.mean([x["won"] for x in ds_l]))
                    dfl = float(np.mean([x["floor"] for x in ds_l]))
                    writer.add_scalar("dead_seed/win_rate", dwr, gs)
                    writer.add_scalar("dead_seed/avg_floor", dfl, gs)
                    writer.add_scalar("dead_seed/dispatched_seeds", pool.ds_dispatched_seeds, gs)
                    writer.add_scalar("dead_seed/enqueued_seeds", pool.ds_enqueued_seeds, gs)
                    writer.add_scalar("dead_seed/queue_len", len(pool.dead_seed_q), gs)
                    line += f"  dead-seed {dwr*100:.0f}%"
                if sil_buf is not None:
                    for key,val in dict(buffer_steps=sil_buf.size, wins_committed=sil_buf.wins_committed,
                            losses_discarded=sil_buf.losses_discarded, steps_trained=sil_buf.steps_trained,
                            unique_seeds=len({sd for sd,_ in sil_buf.pool}),
                            low_prob_frac=sil_buf.low_prob/max(1,sil_buf.observed),
                            high_conf_frac=sil_buf.high_conf/max(1,sil_buf.observed),
                            entry_hp=sil_buf.hp_sum/max(1,sil_buf.wins_committed),
                            entry_deck=sil_buf.deck_sum/max(1,sil_buf.wins_committed)).items():
                        writer.add_scalar("sil/"+key,val,gs)
                    writer.add_scalar("sil/batches_due",len(sil_due),gs)
                    writer.add_scalar("sil/batches_done",len(sil_nlls),gs)
                    writer.add_scalar("sil/fresh_budget",sil_buf.fresh_budget,gs)
                    writer.add_scalar("sil/steps_per_million",1e6*sil_batch*len(sil_nlls)/M_tr,gs)
                    if sil_nlls:
                        writer.add_scalar("sil/nll",np.mean(sil_nlls),gs)
                    line += f" sil_batches={len(sil_nlls)}/{len(sil_due)}"
                    line += f" sil={sil_buf.wins_committed}w/{sil_buf.steps_trained}steps"
                if len(self.net.blocks) > 3 and self.update % 100 == 0:
                    try:
                        with torch.no_grad():
                            # Measure per-block residual output weight norms & activation delta ratio on a tiny slice
                            _co = cur.obs.reshape(-1, cur.obs.shape[-1])
                            j0 = torch.arange(min(64, _co.shape[0]), device=dev)
                            _obs0 = _co[:j0.numel()].to(dev, non_blocking=True)
                            lm0 = max(1, int(cur.tok_len.reshape(-1)[:j0.numel()].max()))
                            _tok0 = cur.tok.reshape(-1, cur.tok.shape[-2], cur.tok.shape[-1])[:j0.numel(), :lm0].to(dev, dtype=torch.long, non_blocking=True)
                            _tokf0 = cur.tokf.reshape(-1, cur.tokf.shape[-2], cur.tokf.shape[-1])[:j0.numel(), :lm0].to(dev, non_blocking=True)
                            _mask0 = cur.mask.reshape(-1, cur.mask.shape[-1])[:j0.numel()].to(dev, dtype=torch.bool, non_blocking=True)
                            _ib0 = _obs0[:, BATTLE_SCREEN] > 0.5
                            ratios = []
                            def _mk_hook(buf):
                                def _h(_m, inp, out):
                                    x0 = inp[0].float()
                                    d0 = (out.float() - x0).norm(dim=-1).mean()
                                    n0 = x0.norm(dim=-1).mean().clamp(min=1e-6)
                                    buf.append(float((d0 / n0).item()))
                                return _h
                            hs = []
                            for blk in self.ema.blocks:
                                b_ = []
                                ratios.append(b_)
                                hs.append(blk.register_forward_hook(_mk_hook(b_)))
                            try:
                                with torch.autocast(**amp):
                                    self.ema(_obs0, _tok0, _tokf0, _mask0, _ib0, max_len=lm0)
                            finally:
                                for h_ in hs:
                                    h_.remove()
                            r_str = " ".join(f"b{i}={r[0]:.3f}" if r else f"b{i}=?" for i, r in enumerate(ratios))
                            wn_str = " ".join(
                                f"w{i}={(self.net.blocks[i].attn.out_proj.weight.float().norm().item() + self.net.blocks[i].ff[2].weight.float().norm().item()):.2f}"
                                for i in getattr(self.net, "grown_blocks", ())
                            )
                            d_now = self._old_blocks_damp()
                            print(f"[depth] ema_res ({r_str})  net_grown ({wn_str})  old_damp={d_now:.2f}", flush=True)
                            for i, r in enumerate(ratios):
                                if r:
                                    writer.add_scalar(f"depth/blk{i}_res_ratio", r[0], gs)
                    except Exception as _ex:
                        print(f"[depth] hook diag skipped: {_ex}", flush=True)
                    pe = list(peps)
                    if pe and locals().get("sub_s"):
                        writer.add_scalar("practice/synthetic_win_rate", np.mean([x["won"] for x in sub_s]), gs)
                    writer.add_scalar("practice/fraction", self.practice_frac_live, gs)
                    for a_ in (1, 2, 3):   # rest-of-run practice by start act: clear rate and floor reached
                        sub = [x for x in pe if x.get("kind") == 4 and x.get("start_act") == a_]
                        if len(sub) >= 20:
                            writer.add_scalar(f"practice/ror_win_act{a_}", np.mean([x["won"] for x in sub]), gs)
                            writer.add_scalar(f"practice/ror_floor_act{a_}", np.mean([x["floor"] for x in sub]), gs)
                    sub_a4 = [x for x in pe if x.get("kind") == 4 and x.get("ror_act4")]
                    if len(sub_a4) >= 20:
                        writer.add_scalar("practice/ror_reach_act4", np.mean([x["act"] >= 4 for x in sub_a4]), gs)
                        writer.add_scalar("practice/ror_heart_win", np.mean([x["won"] and x["act"] >= 4 for x in sub_a4]), gs)
                    for a_ in (1, 2, 3):
                        sub = [x for x in pe if x.get("kind") == 1 and x.get("act") == a_ and not x.get("rdeck")]
                        if len(sub) >= 20:
                            writer.add_scalar(f"practice/boss_win_act{a_}", np.mean([x["won"] for x in sub]), gs)
                if geps:
                    ge = list(geps)
                    for lvl in sorted({int(x["asc"]) for x in ge}):
                        sub = [x for x in ge if int(x["asc"]) == lvl]
                        if len(sub) >= 20:
                            writer.add_scalar(f"greedy/win_A{lvl}", np.mean([x["won"] for x in sub]), gs)
                            writer.add_scalar(f"greedy/floor_A{lvl}", np.mean([x["floor"] for x in sub]), gs)
                            writer.add_scalar(f"greedy/reach_act3_A{lvl}", np.mean([x["act"] >= 3 for x in sub]), gs)
                    line += f"  greedy floor {np.mean([x['floor'] for x in ge]):.1f}"
                    # monotonic auto-schedule for temp_combat from greedy Act 3 reach rate (never bounces back up)
                    tc_sc = pc.get("temp_combat_schedule") or {}
                    if tc_sc and self.update % int(tc_sc.get("check_every_updates", 50)) == 0:
                        lvl_t = self.curr.next_level() if self.curr.enabled else int(cfg["env"].get("ascension", 20))
                        sub_t = [x for x in ge if int(x["asc"]) == lvl_t] if self.curr.enabled else ge
                        if len(sub_t) >= int(tc_sc.get("min_episodes", 150)):
                            r3 = float(np.mean([x["act"] >= 3 for x in sub_t]))
                            new_tc = temp_combat_step(r3, self.temp_combat_live, tc_sc)
                            if new_tc < self.temp_combat_live - 1e-9:
                                print(f"[temp] greedy A{lvl_t} reach_act3 {r3:.1%} (n={len(sub_t)})"
                                      f" -> temp_combat {self.temp_combat_live:.3f} -> {new_tc:.3f}", flush=True)
                                self.temp_combat_live = new_tc
                    # monotonic auto-schedule for practice.fraction (AlphaDefect cold-start 0.65 -> mid/late 0.35)
                    pf_sc = (cfg["env"].get("practice") or {}).get("fraction_schedule") or {}
                    if pf_sc and self.update % int(pf_sc.get("check_every_updates", 50)) == 0:
                        lvl_p = self.curr.next_level() if self.curr.enabled else int(cfg["env"].get("ascension", 20))
                        sub_p = [x for x in ge if int(x["asc"]) == lvl_p] if self.curr.enabled else ge
                        if len(sub_p) >= int(pf_sc.get("min_episodes", 150)):
                            r3 = float(np.mean([x["act"] >= 3 for x in sub_p]))
                            new_pf = practice_fraction_step(r3, self.practice_frac_live, pf_sc)
                            if new_pf < self.practice_frac_live - 1e-9:
                                print(f"[practice] greedy A{lvl_p} reach_act3 {r3:.1%} (n={len(sub_p)})"
                                      f" -> practice.fraction {self.practice_frac_live:.2f} -> {new_pf:.2f}", flush=True)
                                self.practice_frac_live = new_pf
                                pool.set_practice_fraction(new_pf)
                line += f"  kl {np.mean(stats['kl']):.4f}  ent c/m {np.mean(stats.get('ent_combat', [0])):.2f}/{np.mean(stats.get('ent_macro', [0])):.2f}"
                line += f" groups={groups.stats['groups']} mixed={groups.stats['mixed_groups']} macro={rloo_metrics['macro_steps']}"
                print(line, flush=True)

                now = time.time()
                do_save = now - last_save >= save_every
                do_backup = backup_every > 0 and now - last_backup >= backup_every
                if do_save or do_backup:
                    st = self.state()
                    if do_save:
                        self.save(st)
                        last_save = now
                    if do_backup:
                        self.save_backup(st)
                        last_backup = now
                if do_save or (bank_save_every > 0 and now - last_bank_save >= bank_save_every):
                    try:
                        if pool.save_bank(bank_path):
                            last_bank_save = now
                    except Exception as ex:
                        print(f"[bank] save failed: {ex}", flush=True)
        finally:
            if io is not None:
                io.shutdown(wait=True)
            if staging is not None:
                staging.close()
            th = live_th[0]
            if th is not None and th.is_alive():
                abort.set()            # the collector stops at its next step (one env step, ~ms)
                th.join(timeout=120)
                if th.is_alive():
                    print("[warn] collector thread did not stop; closing workers anyway", flush=True)
            if self.update > 0:
                self.save()
                try:
                    pool.save_bank(bank_path)
                except Exception as ex:
                    print(f"[bank] exit save failed: {ex}", flush=True)
            pool.close()
            writer.close()
            print("[exit] saved and stopped", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "combined.yaml"))
    ap.add_argument("--workers", type=int, default=None, help="env worker processes (default from config, max 12 recommended)")
    ap.add_argument("--envs-per-worker", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--max-updates", type=int, default=None, help="stop after this many updates (smoke tests)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-minutes", type=float, default=None, help="save and stop after this many minutes")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.workers:
        cfg["workers"] = a.workers
    if a.envs_per_worker:
        cfg["envs_per_worker"] = a.envs_per_worker
    if a.run_name:
        cfg["run_name"] = a.run_name
    tr = Trainer(cfg, fresh=a.fresh)
    if a.max_updates:
        tr.stop_at_update = tr.update + a.max_updates
    if a.max_minutes:
        tr.stop_at_time = time.time() + a.max_minutes * 60
    tr.run()


if __name__ == "__main__":
    main()
