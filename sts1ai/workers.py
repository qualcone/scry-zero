"""Environment worker processes. Observations travel through shared memory; pipes only carry commands."""
from __future__ import annotations

import collections
import multiprocessing as mp
import os
import pickle
import re
import threading
import signal
import traceback
from multiprocessing import shared_memory

import numpy as np

import time

import sts1ai.env as E
from sts1ai.snapbank import SnapshotBank, replay_record, replay_to_snapshot  # noqa: F401 (re-exported)
from sts1ai.matchkeep import resolve_match_keep

BATTLE_SCREEN = 9  # ScreenState::BATTLE index in the obs one-hot
# auxiliary prediction targets (spirenet aux heads): per-step reward channels whose undiscounted sums the
# aux heads learn to predict:
#   win      full runs only: 1 at a won run's end (-> P(clear)); practice fights give 0 (and never a target
#            of "win this fight" mixed into the same head)
#   floors   full runs only: floors still to climb / 55
#   dmg      damage still to take IN THIS FIGHT / max hp (damage only, no healing; the chain is cut at every
#            fight end, so it cannot collapse into "- current hp" the way a whole-run hp sum does)
AUX_NAMES = ("win", "floors", "dmg")
N_AUX = len(AUX_NAMES)
AUX_CUT = 2   # channel whose return chain also stops at fight ends (aux_cut flag)


CUT_DAMAGE = 1
NO_RUN_WIN = 2


def auxiliary_flags(prev, cur, run_like, invalid=False):
    ended = prev["in_battle"] and (not cur["in_battle"] or
                                   cur["battles_won"] > prev["battles_won"] or
                                   cur["bosses_won"] > prev["bosses_won"])
    return (CUT_DAMAGE if ended else 0) | (NO_RUN_WIN if invalid or not run_like else 0)


def boss_progress(info):
    """Credit completed bosses and partial progress on the active one."""
    target = max(1, int(info["practice_boss_target"]))
    beaten = min(int(info["bosses_won"]), target - 1)
    return (beaten + float(info["boss_damage_fraction"])) / target


def eval_slots(envs_per_worker, n_eval):
    """Local env indices (inside one worker) that play greedily for evaluation: the last n_eval."""
    return list(range(envs_per_worker - n_eval, envs_per_worker)) if n_eval > 0 else []


def dead_seed_slots(envs_per_worker, n_eval, n_ds):
    """Local env indices right before eval_slots dedicated to dead-seed replay."""
    if n_ds <= 0:
        return []
    hi = max(0, envs_per_worker - n_eval)
    lo = max(0, hi - n_ds)
    return list(range(lo, hi))


def _card_name_to_id() -> dict[str, int]:
    """Read CardId enum names -> ids from Cards.h (identical across upstream and sts1ai simulator)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("sts_lightspeed_sts1ai", "sts_lightspeed"):
        path = os.path.join(root, sub, "include", "constants", "Cards.h")
        if os.path.exists(path):
            src = open(path, encoding="utf-8", errors="ignore").read()
            m = re.search(r"enum class CardId\b[^{]*\{(.*?)\};", src, re.S)
            if m:
                body = re.sub(r"//.*", "", m.group(1))
                names = [x.split("=")[0].strip() for x in body.split(",") if x.strip()]
                return {n: i for i, n in enumerate(names)}
    return {}


def resolve_ban_cards(raw: dict | None) -> dict[int, float]:
    """Map {card_name_or_id: ban_prob} -> {card_id: ban_prob}."""
    if not raw:
        return {}
    tbl = None
    out = {}
    for k, v in raw.items():
        p = float(v)
        if p <= 0.0:
            continue
        p = min(1.0, p)
        if isinstance(k, int) or (isinstance(k, str) and k.isdigit()):
            cid = int(k)
        else:
            if tbl is None:
                tbl = _card_name_to_id()
            key = str(k).strip().upper()
            if key not in tbl:
                raise ValueError(f"unknown card name in env.ban_cards: {k!r}")
            cid = tbl[key]
        out[cid] = p
    return out


TRACE_LEN = 8192       # actions kept per env episode (episodes are capped by max_episode_steps, default 8000)
START_BYTES = 32768    # pickled start record per env (seed / kind / snapshot replay record)


def make_specs(n_envs):
    return {
        "obs": ((n_envs, E.OBS_SIZE), np.float16),
        "tok": ((n_envs, E.MAX_TOKENS, 3), np.int16),
        "tokf": ((n_envs, E.MAX_TOKENS, E.TOKEN_FLT), np.float16),
        "tok_len": ((n_envs,), np.int16),
        "mask": ((n_envs, E.NUM_ACTIONS), np.uint8),
        "act": ((n_envs,), np.int64),
        "rew": ((n_envs,), np.float32),
        "done": ((n_envs,), np.uint8),
        "version": ((n_envs,), np.int64),
        "current": ((n_envs,), np.int64),
        "aux": ((n_envs, N_AUX), np.float32),   # auxiliary reward channels, see AUX_NAMES
        "aux_cut": ((n_envs,), np.uint8),       # bit 0 ends fight damage, bit 1 masks missing win labels
        "dbg": ((n_envs, 8), np.int64),         # watchdog breadcrumb per worker (row lo): stage/env/act/screen/floor/pkind/id/ib
        # hang forensics (2026-12-07): how each env's episode started + every action since, so a watchdog
        # timeout can be replayed exactly (scripts/hang_replay.py). Written by the worker, read on timeout.
        "start": ((n_envs, START_BYTES), np.uint8),
        "start_n": ((n_envs,), np.int32),
        "trace": ((n_envs, TRACE_LEN), np.int16),
        "trace_n": ((n_envs,), np.int32),
    }


class SharedBuffers:
    def __init__(self, n_envs, names=None):
        self.specs = make_specs(n_envs)
        self.shm, self.arr = {}, {}
        for k, (shape, dt) in self.specs.items():
            nbytes = int(np.prod(shape)) * np.dtype(dt).itemsize
            if names is None:
                s = shared_memory.SharedMemory(create=True, size=nbytes)
            else:
                s = shared_memory.SharedMemory(name=names[k])
            self.shm[k] = s
            self.arr[k] = np.ndarray(shape, dtype=dt, buffer=s.buf)

    def names(self):
        return {k: s.name for k, s in self.shm.items()}

    def close(self, unlink=False):
        self.arr.clear()
        for s in self.shm.values():
            s.close()
            if unlink:
                try:
                    s.unlink()
                except FileNotFoundError:
                    pass


def hp_phi(h: float, concave: bool) -> float:
    """hp potential shape: linear h, or concave 1-(1-h)^2 (AlphaDefect: a hit at low hp costs far more than
    the same hit at full hp; derivative 0 at full hp, 2 at 0 hp)."""
    h = min(1.0, max(0.0, h))
    return 1.0 - (1.0 - h) ** 2 if concave else h


class RewardShaper:
    """Clear is what matters; milestones help the cold start (AlphaDefect sec. 7, spirenet):
    floor, elite kill, boss kill, win; death penalty; small potential-based hp term."""

    def __init__(self, cfg):
        self.win = cfg.get("win", 2.0)
        self.heart_win = cfg.get("heart_win", 2.0)
        self.loss = cfg.get("loss", 0.0)
        fl = cfg.get("floor", 0.02)   # per floor climbed; a dict = per act (act 1 is short-term, act 3 is the wall)
        self.floor = {int(k): float(v) for k, v in fl.items()} if isinstance(fl, dict) else {a: float(fl) for a in (1, 2, 3, 4)}
        self.elite = cfg.get("elite", 0.0)
        self.hp_coef = cfg.get("hp_coef", 0.0)
        self.boss = cfg.get("boss", {1: 0.5, 2: 0.5, 3: 0.75, 4: 0.0})
        self.hp_terminal_fix = bool(cfg.get("hp_terminal_fix", True))
        self.hp_concave = bool(cfg.get("hp_concave", False))
        self.floor_refund = float(cfg.get("floor_refund", 0.0))

    def floor_step(self, prev, cur):
        return self.floor.get(int(cur["act"]), 0.02) * max(0, cur["floor"] - prev["floor"])

    def __call__(self, prev, cur, terminated, won, floor_earned=0.0, boss_win=None):
        boss, win = boss_win if boss_win is not None else (self.boss, self.win)
        fr = self.floor_step(prev, cur)
        r = fr
        r += self.elite * max(0, cur["elites_won"] - prev["elites_won"])
        if self.hp_coef and cur["max_hp"] > 0:
            # potential-based hp term: phi = hp_coef * hp / max_hp, reward = phi(cur) - phi(prev), damage AND
            # healing, in and out of combat. With gamma = 1 the whole-run sum telescopes to phi(end) - phi(start),
            # so it never changes which runs are better (Ng et al. 1999) and dying early can never "save"
            # penalty (the asymmetric version kept charging every hit of a long run). battle_hp is the live
            # in-combat hp (= run hp outside combat), so the penalty lands on the step that let damage through.
            if self.hp_terminal_fix:
                # phi(s) = hp_coef * hp / max_hp of that state (max hp changes are not charged as damage)
                c = self.hp_concave
                r += self.hp_coef * (hp_phi(cur["battle_hp"] / cur["max_hp"], c)
                                     - hp_phi(prev["battle_hp"] / max(1, prev["max_hp"]), c))
            else:
                r += self.hp_coef * (cur["battle_hp"] - prev["battle_hp"]) / cur["max_hp"]
        nb = cur["bosses_won"] - prev["bosses_won"]
        if nb > 0:
            r += nb * float(boss.get(prev["act"], boss.get(str(prev["act"]), 0.0)))
        if terminated:
            if won:
                r += win + (self.heart_win if cur["act"] >= 4 else 0.0)
                if self.hp_coef and self.hp_terminal_fix and cur["max_hp"] > 0:
                    # terminal potential is 0 (as at death): hp left over at a win is worth nothing, so the
                    # shaping term sums to -phi(start) for every run and cannot change which runs are better
                    r -= self.hp_coef * hp_phi(cur["battle_hp"] / cur["max_hp"], self.hp_concave)
            else:
                r += self.loss
                if self.floor_refund > 0.0:
                    r -= self.floor_refund * (floor_earned + fr)
        return r


def worker_main(wid, lo, hi, names, n_total, pipe, cfg, seed):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # main process handles Ctrl+C
    import sts1ai
    sts1ai.set_character(cfg.get("character", "ironclad"))
    sts1ai.set_multi_pick(bool(cfg.get("multi_pick", False)))
    sts1ai.set_lethal_hints(bool(cfg.get("lethal_hints", False)))
    sts1ai.set_rest_block(float(cfg.get("rest_block_frac", 1.0)))
    sts1ai.set_potion_swap(bool(cfg.get("potion_swap", False)))
    import sts_env

    buf = SharedBuffers(n_total, names)
    obs, tok, tokf, tok_len, mask = buf.arr["obs"], buf.arr["tok"], buf.arr["tokf"], buf.arr["tok_len"], buf.arr["mask"]
    act, rew, done, aux, aux_cut = buf.arr["act"], buf.arr["rew"], buf.arr["done"], buf.arr["aux"], buf.arr["aux_cut"]
    dbg = buf.arr["dbg"][lo]
    st_buf, st_n, tr_buf, tr_n = buf.arr["start"], buf.arr["start_n"], buf.arr["trace"], buf.arr["trace_n"]
    # test only (tmp/hang_dump_test.py): "wid:steps:path:mode" freezes this worker before a step of an env in
    # mode (any/run/practice/ror/synthetic) after `steps` env steps, after writing that env's state to path
    _th = os.environ.get("STS1AI_TEST_HANG", "").split(":", 3)
    test_hang = (int(_th[1]), _th[2], _th[3]) if len(_th) == 4 and int(_th[0]) == wid else None
    test_steps = 0

    def set_start(i, **d):
        """Record how env i's next episode starts (before the reset call, so a hang inside it is covered too)."""
        j = lo + i
        b = pickle.dumps(d, protocol=4)
        if len(b) > START_BYTES:                       # replay record too long: keep the rest
            d = dict(d, rec=None, rec_dropped=True)
            b = pickle.dumps(d, protocol=4)
        st_buf[j, :len(b)] = np.frombuffer(b, dtype=np.uint8)
        st_n[j] = len(b)
        tr_n[j] = 0
    rng = np.random.default_rng(seed)
    asc = int(cfg.get("ascension", 20))
    # difficulty curriculum: per-run ascension drawn from probabilities sent by the trainer
    asc_probs = np.asarray(cfg.get("asc_probs") or [0.0] * asc + [1.0], dtype=np.float64)
    # greedy evaluation envs (curriculum gate + clean greedy curves): fixed slots, never practice / ban
    eval_probs = np.asarray(cfg.get("eval_probs") or [1.0] + [0.0] * asc, dtype=np.float64)
    n_eval = int(cfg.get("eval_envs_per_worker", 0))
    is_eval = [False] * (hi - lo)
    for i in eval_slots(hi - lo, n_eval):
        is_eval[i] = True
    # random ban (spirenet): in some runs a random subset of card ids cannot be taken from rewards / shops,
    # forcing other builds (breaks the always-the-same-attack-cards rut, more diverse decks to learn from)
    ban_cfg = cfg.get("random_ban") or {}
    ban_prob, ban_frac = float(ban_cfg.get("prob", 0.0)), float(ban_cfg.get("frac", 0.2))
    # per-card targeted ban (e.g. PERFECTED_STRIKE: 0.8): applied per full training run, never on eval slots
    card_ban_probs = resolve_ban_cards(cfg.get("ban_cards"))
    G_REWARD, G_SHOP = dict(sts_env.CARD_GROUPS)["reward"], dict(sts_env.CARD_GROUPS)["shop"]
    A_RW, A_SHOP = E.LAYOUT["rw_card"], E.LAYOUT["shop_card"]
    A_SKIP, A_GOLD, A_RELIC = E.LAYOUT["rw_skip"], E.LAYOUT["rw_gold"], E.LAYOUT["rw_relic"]
    max_steps = int(cfg.get("max_episode_steps", 8000))
    shaper = RewardShaper(cfg.get("reward", {}))
    gold_first = bool(cfg.get("gold_first", False))
    _rw_scr = next(st for nm, st, _ in sts_env.obs_layout() if nm == "screen") + 2
    _rw_c0, _rw_gold = A_RW, A_GOLD
    seed_base = int(cfg.get("train_seed_base", 10**9))

    envs = [sts_env.Env() for _ in range(hi - lo)]
    prev = [None] * len(envs)
    prev_tok_len = [E.MAX_TOKENS] * len(envs)
    ep = [dict(ret=0.0, len=0) for _ in envs]

    # combat practice (AlphaDefect sec. 8): some envs play fights from snapshots of full runs, taken at map
    # decisions. Snapshots live in the main process (sts1ai/snapbank.py, shared by all workers) as
    # (seed, ascension, action list) and are replayed here when used.
    pc_cfg = cfg.get("practice", {}) or {}
    practice_frac = float(pc_cfg.get("fraction_live", pc_cfg.get("fraction", 0.0)))
    actp_frac = float(pc_cfg.get("act_practice_fraction", 0.0))
    # rest-of-run practice (kind 4): continue a real act 2/3 snapshot to the run's own end with fresh randomness;
    # rewarded, observed and aux-trained exactly like a full run (shorter horizon, far more act-3 data, no
    # act-boss myopia). Share of all envs, carved out of the practice slots like act_practice_fraction.
    ror_frac = float(pc_cfg.get("run_practice_fraction", 0.0))
    ror_aw = {int(k): float(v) for k, v in (pc_cfg.get("run_practice_act_weights") or {2: 0.5, 3: 0.5}).items()}
    # 2026-12-07 grouped CRN practice + draft-screen rewind:
    # - group_size K > 1: reuse each sampled (snapshot, rng seed[, bans]) across K resets in this worker via a
    #   zero-wait ticket queue so K envs run matched Common-Random-Number trajectories in the same PPO batches.
    # - ror_draft_rewind: rewind rest-of-run snapshots to their most recent pure card-reward decision (no free
    #   gold/relic pending) so a K-group starts right at the card pick and forms a clean counterfactual comparison.
    group_size = max(1, int(pc_cfg.get("group_size", 1)))
    ror_draft_rewind = bool(pc_cfg.get("ror_draft_rewind", False))
    # ror_act4_frac_live: set by the trainer (practice.ror_act4_min_level gates it on the curriculum level)
    ror_act4_frac = min(1.0, max(0.0, float(pc_cfg.get("ror_act4_frac_live", pc_cfg.get("ror_act4_frac", 0.0)))))
    if hasattr(sts_env, "set_elite_weights") and pc_cfg.get("elite_weights_live"):
        for _a, _ws in pc_cfg["elite_weights_live"].items():
            sts_env.set_elite_weights(int(_a), [float(x) for x in _ws])
    ror_q = []       # queued tickets: (rid, snap, g_seed, g_ban_salt, g_banned_cids, g_act4)
    combat_q = []    # queued tickets: (is_syn, kind, a_pick, rid_or_asc, snap, g_seed, rdeck)
    is_ror_act4 = [False] * len(envs)
    # act-4 snapshots from keyed rest-of-run practice (2026-12-08): full runs almost never collect the keys, so the
    # act-4 pools went stale; a keyed ror episode that reaches act 4 records its map decisions as two-stage records
    ror4_gen_prob = float(pc_cfg.get("ror_act4_snapshot_prob", 0.5))        # act-4 map decisions -> gen pool (Shield & Spear)
    ror4_boss_prob = float(pc_cfg.get("ror_act4_boss_snapshot_prob", 1.0))  # floor-54 map screen -> boss pool (the Heart)
    ror_base = [None] * len(envs)        # keyed ror episode: dict(seed, asc, acts, to_draft, pseed) of its start
    ror_hist = [[] for _ in envs]        # its actions since the practice reset
    synth_on = bool(pc_cfg.get("synthetic_cold_start", False))
    practice_on = practice_frac > 0
    ds_cfg = cfg.get("dead_seed") or {}
    ds_enabled = bool(ds_cfg.get("enabled", False))
    n_ds_cfg = int(ds_cfg.get("slots_per_worker", 0)) if ds_enabled else 0
    ds_no_ban = bool(ds_cfg.get("no_random_ban", True))
    from sts1ai.sil import target_step
    sil_enabled = ds_enabled and bool(ds_cfg.get("sil_enabled", False))
    ds_fatal_battle = ds_enabled and bool(ds_cfg.get("fatal_battle_only", False))
    ds_targets = [None] * len(envs)
    battle_entry = [(0, 0)] * len(envs)
    is_fatal_battle = [False] * len(envs)
    import itertools
    serial = itertools.count()
    run_ids = [None] * len(envs)
    ds_q = collections.deque(maxlen=max(16, 4 * max(1, n_ds_cfg)))
    run_group_size = max(1, int(cfg.get("run_group_size", 1)))
    run_q = collections.deque()   # CRN tickets for non-eval main full runs: (seed, asc, ban_salt, banned_cids)
    wants_practice = [False] * len(envs)
    wants_actp = [False] * len(envs)
    wants_ror = [False] * len(envs)
    wants_dead_seed = [False] * len(envs)
    is_dead_seed = [False] * len(envs)
    ep_seed = [None] * len(envs)

    ds_slot_set = set(dead_seed_slots(len(envs), n_eval, n_ds_cfg))
    for idx_ in range(len(envs)):
        wants_dead_seed[idx_] = (idx_ in ds_slot_set) and not is_eval[idx_]

    def rebuild_practice_slots(frac):
        nonlocal practice_frac, practice_on
        practice_frac = max(0.0, min(1.0, float(frac)))
        practice_on = practice_frac > 0
        max_p = max(0, len(envs) - n_eval - len(ds_slot_set))
        n_p = min(int(round(len(envs) * practice_frac)), max_p)
        n_a = min(n_p, int(round(len(envs) * actp_frac)))
        n_r = min(n_p - n_a, int(round(len(envs) * ror_frac)))
        for idx_ in range(len(envs)):
            wants_practice[idx_] = idx_ < n_p and not is_eval[idx_] and not wants_dead_seed[idx_]
            wants_actp[idx_] = n_p - n_a <= idx_ < n_p and not is_eval[idx_] and not wants_dead_seed[idx_]
            wants_ror[idx_] = n_p - n_a - n_r <= idx_ < n_p - n_a and not is_eval[idx_] and not wants_dead_seed[idx_]

    rebuild_practice_slots(practice_frac)
    is_synth = [False] * len(envs)
    boss_frac = float(pc_cfg.get("boss_fraction", 0.3))
    hall_frac = float(pc_cfg.get("hallway_fraction", 0.0))      # normal (strong pool) fights of the act
    hall_ratio = hall_frac / max(1e-6, 1.0 - boss_frac)         # hallway : elite split of the non-boss share stays fixed
    boss_act_w = None                                            # dynamic per-act weights for boss practice (None = act_w)
    if "boss_fraction_live" in pc_cfg:                           # dynamic mix already set (respawned worker)
        boss_frac = float(pc_cfg["boss_fraction_live"])
        boss_act_w = {int(k): float(v) for k, v in (pc_cfg.get("boss_act_weights_live") or {}).items()} or None
    rdeck_frac = float(pc_cfg.get("random_deck_fraction", 0.0))  # fights with a redrawn random deck
    ban_salt = [None] * len(envs)
    banned_cids = [frozenset() for _ in envs]
    snap_prob = float(pc_cfg.get("snapshot_prob", 0.03))        # per map decision of a full run (all workers share the bank)
    boss_snap_prob = float(pc_cfg.get("boss_snapshot_prob", 0.3))   # at the map decision right before the boss
    # boss practice uses the state right before the boss (map screen after the last rest site: deck, relics,
    # potions and hp as the run really arrives); early-act snapshots made boss practice unrealistically weak
    # (v6: act 1 boss practice 42% vs 98% in real runs)
    pre_boss_floors = {15: 1, 32: 2, 49: 3, 54: 4}   # map screen after the last rest site (bosses: 16, 33, 50, heart 55)

    def pre_boss_act(floor, asc_):
        """Act whose boss comes next from this map screen, or None. A20's act-3 double boss (floors 50, 51) shifts
        act 4 by one floor: rest 53, shop 54, elite 55, Heart 56 -> the pre-Heart map is floor 55 (54 below A20;
        until 2026-12-08 floor 54 was used at A20 too, i.e. before the shop and the elite)."""
        if floor in (15, 32, 49):
            return pre_boss_floors[floor]
        return 4 if floor == (55 if asc_ >= 20 else 54) else None
    use_live_mk = bool(cfg.get("live_match_keep", True)) and hasattr(envs[0], "external_match_keep")
    for _e in envs:
        if use_live_mk:
            _e.external_match_keep = True
    hist = [[] for _ in envs]            # actions of the current full run (snapshot = seed + these)
    mk_hist = [[] for _ in envs]
    ror_mk_hist = [[] for _ in envs]

    def _pipe_mk_score(ver, obs_np, tok_np, tokf_np, mask_np, n_cards: int):
        pipe.send(("mk_probe", obs_np, tok_np, tokf_np, mask_np, int(n_cards), ver))
        rep = pipe.recv()
        if isinstance(rep, tuple) and rep[0] == "mk_scores":
            return rep[1]
        return [0.0] * int(n_cards)

    def _resolve_mk(idx_e: int):
        if not use_live_mk:
            return
        e_ = envs[idx_e]
        if e_.in_match_keep():
            pairs = resolve_match_keep(e_, lambda *args: _pipe_mk_score(int(buf.arr["version"][lo+idx_e]), *args))
            if run_meta[idx_e] is not None:
                mk_hist[idx_e].extend(pairs)
            elif ror_base[idx_e] is not None:
                ror_mk_hist[idx_e].extend(pairs)
    run_meta = [None] * len(envs)        # (seed, ascension) of the current full run
    new_recs, results = [], []           # sent to the main process with every step reply
    view, rdata = {}, {}                 # bank view {(kind, act): (ids, weights)} and replay data {id: (seed, asc, actions)}
    pmeta = [None] * len(envs)           # current practice episode: (id, kind, random deck, start hp, start floor, start act)
    boss_floor_of = {1: 16, 2: 33, 3: 50, 4: 55}
    replay_env = sts_env.Env()
    replay_env.rest_block_frac = 2.0     # replays runs recorded under any campfire rule (never masks rest)
    bad_rids = set()                     # snapshots whose practice was already over at reset (skipped here)

    REWARDS_SCREEN = 2

    def replay(rid, to_draft=False):
        d = rdata.get(rid)
        if d is None:
            return None
        dbg[0] = 2; dbg[2] = int(to_draft); dbg[6] = int(rid)
        seed, asc_, acts, ext = d
        return replay_record(replay_env, seed, asc_, acts, ext, to_draft)
    act_w = {int(k): float(v) for k, v in (pc_cfg.get("act_weights_live") or pc_cfg.get("act_weights") or {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}).items()}
    p_hp = float(pc_cfg.get("hp_coef", 0.0))   # dense practice reward: -hp lost / max hp per step
    p_hp_boss12 = float(pc_cfg.get("hp_coef_boss12", p_hp))
    p_hp_boss3 = float(pc_cfg.get("hp_coef_boss3", p_hp))
    p_hp_concave = shaper.hp_concave   # same hp shape as full runs
    pool_ramp = max(1, int(pc_cfg.get("pool_ramp", 30)))   # an act's share ramps up until it has this many live snapshots
    # floor on the synthetic share (acts 1-3) once the real pool is full: synthetic fights carry random relics
    # (incl. boss relics the policy stopped taking, e.g. Runic Pyramid), so it keeps seeing them (2026-12-07)
    min_synth = min(1.0, max(0.0, float(pc_cfg.get("min_synth_frac", 0.0))))
    p_win, p_loss = float(pc_cfg.get("win", 1.0)), float(pc_cfg.get("loss", -1.0))
    p_boss_partial = float(pc_cfg.get("boss_loss_partial", 0.5))
    p_win_hp = float(pc_cfg.get("win_hp_bonus", 0.0))   # extra reward for hp kept when winning a practice fight
    MAP_SCREEN = 5

    def write(i):
        e, j = envs[i], lo + i
        obs[j] = e.obs()
        t, tf = e.cards()
        n_tok = int(np.count_nonzero(t[:, 0]))
        tok_len[j] = n_tok
        if n_tok > 0:
            tok[j, :n_tok] = t[:n_tok]
            tokf[j, :n_tok] = tf[:n_tok]
        old_n = prev_tok_len[i]
        if old_n > n_tok:
            tok[j, n_tok:old_n] = 0
        prev_tok_len[i] = n_tok
        m = e.mask()
        if (ban_salt[i] is not None or banned_cids[i]) and n_tok > 0:
            g = t[:n_tok, 1]
            sel = np.flatnonzero((g == G_REWARD) | (g == G_SHOP))
            if sel.size:
                m = m.copy()
                bcids = banned_cids[i]
                bsalt = ban_salt[i]
                for k in sel:
                    cid = int(t[k, 0]) >> 1
                    if (cid in bcids) or (bsalt is not None and hash((cid, bsalt)) % 1000 < ban_frac * 1000):
                        a_idx = (A_RW if g[k] == G_REWARD else A_SHOP) + int(t[k, 2])
                        m[a_idx] = 0
                if not m.any():       # never leave the policy without a legal action
                    m = e.mask()
        mask[j] = m
        if gold_first and obs[j, _rw_scr] > 0.5 and mask[j, _rw_gold]:
            mask[j, _rw_c0:_rw_c0 + 20] = 0

    def _sample_bans():
        bs = int(rng.integers(0, 1000)) if (ban_prob > 0 and rng.random() < ban_prob) else None
        bc = frozenset(cid for cid, p_ in card_ban_probs.items() if rng.random() < p_) if card_ban_probs else frozenset()
        return bs, bc

    def reset(i):
        buf.arr["version"][lo+i]=buf.arr["current"][lo+i]
        e = envs[i]
        e.give_keys = False
        started = False
        pmeta[i] = None
        is_synth[i] = False
        is_ror_act4[i] = False
        ror_base[i] = None
        ror_hist[i] = []
        ror_mk_hist[i] = []
        ror_bans = None
        cur_ticket_tag = None   # ("ror", rid) or ("combat", g_seed) for pruning bad duplicates
        if wants_ror[i]:
            ticket = ror_q.pop() if ror_q else None
            if ticket is None:
                avail = [a for a in sorted(ror_aw) if ror_aw[a] > 0 and (4, a) in view]
                if avail:
                    wts = np.asarray([ror_aw[a] for a in avail], dtype=np.float64)
                    a_pick = avail[int(rng.choice(len(avail), p=wts / wts.sum()))]
                    ids, _ = view[(4, a_pick)]
                    rid = int(ids[int(rng.integers(len(ids)))])
                    snap = replay(rid, to_draft=ror_draft_rewind) if rid not in bad_rids else None
                    if snap is not None:
                        g_seed = int(rng.integers(0, 2**62))
                        g_bs, g_bc = _sample_bans()
                        g_act4 = bool(ror_act4_frac > 0 and rng.random() < ror_act4_frac)
                        ticket = (rid, snap, g_seed, g_bs, g_bc, g_act4)
                        if group_size > 1:
                            for _ in range(group_size - 1):
                                ror_q.append(ticket)
            if ticket is not None:
                rid, snap, g_seed, g_bs, g_bc, g_act4 = ticket
                dbg[0] = 3; dbg[1] = i; dbg[2] = 4; dbg[5] = 4; dbg[6] = int(rid); dbg[7] = int(g_act4)
                e.give_keys = g_act4
                set_start(i, mode="practice", kind=4, rid=int(rid), rec=rdata.get(rid), to_draft=ror_draft_rewind,
                          seed=int(g_seed), rdeck=False, give_keys=bool(g_act4))
                started = e.reset_practice(snap, 4, g_seed, False)
                if started:
                    inf0 = e.info()
                    pmeta[i] = (rid, 4, False, inf0["battle_hp"], inf0["floor"], inf0["act"])
                    is_ror_act4[i] = g_act4
                    ror_bans = (g_bs, g_bc)
                    base = rdata.get(rid)
                    base_ext = base[3] if base is not None else None
                    if g_act4 and base is not None and (not base_ext or "racts" not in base_ext) and (ror4_gen_prob > 0 or ror4_boss_prob > 0):
                        ror_base[i] = dict(seed=base[0], asc=base[1], acts=base[2], to_draft=ror_draft_rewind, pseed=int(g_seed),
                                           mk=(base_ext.get("mk") if isinstance(base_ext, dict) else None))
                    cur_ticket_tag = ("ror", g_seed)
                else:
                    e.give_keys = False
        elif wants_practice[i] and (view or (synth_on and not wants_actp[i]) or (not wants_actp[i] and combat_q)):
            if wants_actp[i]:
                kind = 3
                aw = act_w
                avail = [a for a in (1, 2, 3, 4) if (kind, a) in view and aw.get(a, 0) > 0]
                if avail:
                    wts = np.array([aw[a] * min(1.0, len(view[(kind, a)][0]) / pool_ramp) for a in avail])
                    a_pick = avail[int(rng.choice(len(avail), p=wts / wts.sum()))]
                    ids, iw = view[(kind, a_pick)]
                    rid = int(ids[int(rng.choice(len(ids), p=iw / iw.sum()))])
                    snap = replay(rid) if rid not in bad_rids else None
                    if snap is not None:
                        p_seed = int(rng.integers(0, 2**62))
                        set_start(i, mode="practice", kind=kind, rid=int(rid), rec=rdata.get(rid), to_draft=False,
                                  seed=p_seed, rdeck=False, give_keys=False)
                        started = e.reset_practice(snap, kind, p_seed, False)
                        if started:
                            inf0 = e.info()
                            pmeta[i] = (rid, kind, False, inf0["battle_hp"], inf0["floor"], inf0["act"])
            else:
                ticket = combat_q.pop() if combat_q else None
                if ticket is None:
                    x = rng.random()
                    kind = 1 if x < boss_frac else 2 if x < boss_frac + (1.0 - boss_frac) * hall_ratio else 0
                    aw = boss_act_w if (kind == 1 and boss_act_w) else act_w
                    if synth_on:
                        # Synthetic cold-start gap-fill (AlphaDefect): acts 1-3 get full weight from step 0;
                        # as real snapshots accumulate up to pool_ramp, real share ramps 0% -> 100% smoothly.
                        avail, wts_l = [], []
                        for a in (1, 2, 3, 4):
                            w_a = aw.get(a, 0.0)
                            if w_a <= 0:
                                continue
                            n_real = len(view[(kind, a)][0]) if (kind, a) in view else 0
                            if a <= 3:
                                avail.append(a)
                                wts_l.append(w_a)
                            elif n_real > 0:
                                avail.append(a)
                                wts_l.append(w_a * min(1.0, n_real / pool_ramp))
                        if avail:
                            wts = np.asarray(wts_l, dtype=np.float64)
                            a_pick = avail[int(rng.choice(len(avail), p=wts / wts.sum()))]
                            n_real = len(view[(kind, a_pick)][0]) if (kind, a_pick) in view else 0
                            use_real = n_real > 0 and (a_pick == 4 or rng.random() < min(1.0 - min_synth, n_real / pool_ramp))
                            if use_real:
                                ids, iw = view[(kind, a_pick)]
                                rid = int(ids[int(rng.choice(len(ids), p=iw / iw.sum()))])
                                snap = replay(rid) if rid not in bad_rids else None
                                if snap is not None:
                                    rdeck = bool(rng.random() < rdeck_frac)
                                    ticket = (False, kind, a_pick, rid, snap, int(rng.integers(0, 2**62)), rdeck)
                            elif a_pick <= 3:
                                a_run = int(rng.choice(len(asc_probs), p=asc_probs / asc_probs.sum()))
                                ticket = (True, kind, a_pick, a_run, None, int(rng.integers(0, 2**62)), False)
                    else:
                        avail = [a for a in (1, 2, 3, 4) if (kind, a) in view and aw.get(a, 0) > 0]
                        if avail:
                            wts = np.array([aw[a] * min(1.0, len(view[(kind, a)][0]) / pool_ramp) for a in avail])
                            a_pick = avail[int(rng.choice(len(avail), p=wts / wts.sum()))]
                            ids, iw = view[(kind, a_pick)]
                            rid = int(ids[int(rng.choice(len(ids), p=iw / iw.sum()))])   # learnability p(1-p)
                            snap = replay(rid) if rid not in bad_rids else None
                            if snap is not None:
                                rdeck = bool(rng.random() < rdeck_frac)
                                ticket = (False, kind, a_pick, rid, snap, int(rng.integers(0, 2**62)), rdeck)
                    if ticket is not None and group_size > 1:
                        for _ in range(group_size - 1):
                            combat_q.append(ticket)
                if ticket is not None:
                    is_syn, kind, a_pick, rid_or_asc, snap, g_seed, rdeck = ticket
                    dbg[0] = 4 if is_syn else 3; dbg[1] = i; dbg[2] = int(kind); dbg[5] = int(kind); dbg[6] = int(rid_or_asc); dbg[7] = int(a_pick)
                    if is_syn:
                        set_start(i, mode="synthetic", act=int(a_pick), kind=int(kind), asc=int(rid_or_asc), seed=int(g_seed))
                        started = e.reset_synthetic_practice(a_pick, kind, rid_or_asc, g_seed)
                        if started:
                            is_synth[i] = True
                            cur_ticket_tag = ("combat", g_seed)
                    else:
                        set_start(i, mode="practice", kind=int(kind), rid=int(rid_or_asc), rec=rdata.get(rid_or_asc),
                                  to_draft=False, seed=int(g_seed), rdeck=bool(rdeck), give_keys=False)
                        started = e.reset_practice(snap, kind, g_seed, rdeck)
                        if started:
                            inf0 = e.info()
                            pmeta[i] = (rid_or_asc, kind, rdeck, inf0["battle_hp"], inf0["floor"], inf0["act"])
                            cur_ticket_tag = ("combat", g_seed)
        if started and e.done():
            # a practice that is already over (error / ended) right after its reset would get an all-zero mask,
            # the policy would pick an arbitrary action and step() rejects it ("illegal action" worker crash,
            # watcher_v1 cloud 2026-12-05: same floor-6 snapshot in many envs) -> drop it, play a full run instead
            inf0 = e.info()
            rid0 = pmeta[i][0] if pmeta[i] is not None else None
            if rid0 is not None:
                bad_rids.add(rid0)
            if cur_ticket_tag is not None:
                q_name, bad_seed = cur_ticket_tag
                if q_name == "ror":
                    ror_q[:] = [t_ for t_ in ror_q if t_[2] != bad_seed]
                else:
                    combat_q[:] = [t_ for t_ in combat_q if t_[5] != bad_seed]
            if len(bad_rids) <= 20:
                print(f"[worker {wid}] practice done at reset (kind {inf0.get('practice_kind')}, snapshot {rid0},"
                      f" synthetic {is_synth[i]}, error '{inf0.get('error_msg', '')}'): {e.describe()} -> full run",
                      flush=True)
            started = False
            pmeta[i] = None
            is_synth[i] = False
            is_ror_act4[i] = False
            ror_base[i] = None
            e.give_keys = False
            ror_bans = None
        ban_salt[i] = None
        banned_cids[i] = frozenset()
        if started and pmeta[i] is not None and pmeta[i][1] == 4:
            # rest-of-run practice plays on like a full training run: same random / per-card bans (shared across
            # a CRN group so members face identical legal card pools)
            if ror_bans is not None:
                ban_salt[i], banned_cids[i] = ror_bans
            else:
                ban_salt[i], banned_cids[i] = _sample_bans()
        hist[i] = []
        mk_hist[i] = []
        battle_entry[i] = (0, 0)
        ds_targets[i] = run_ids[i] = None
        is_dead_seed[i] = False
        is_fatal_battle[i] = False
        ep_seed[i] = None
        if not started:
            if not is_eval[i]:
                probs=asc_probs/asc_probs.sum()
                proposal=(int(seed_base+rng.integers(0,2**62)),int(rng.choice(len(probs),p=probs)),*_sample_bans())
                pipe.send(("lease",bool(wants_dead_seed[i]),proposal))
                ver,mode,ticket=pipe.recv()
                buf.arr["version"][lo+i]=ver
                if mode=="dead": ds_q.append(ticket)
                else: run_q.append(ticket)
            if wants_dead_seed[i] and ds_q:
                tk = ds_q.popleft()
                if len(tk) == 5:
                    run_seed, a_run, ds_targets[i], fatal_entry, run_ids[i] = tk
                else:
                    run_seed, a_run, ds_targets[i], run_ids[i] = tk
                    fatal_entry = None
                replayed_ok = False
                if ds_fatal_battle and fatal_entry is not None:
                    pre_acts, pre_mk = fatal_entry
                    set_start(i, mode="dead_battle", seed=run_seed, asc=a_run)
                    if hasattr(e, "set_match_keep_replay"):
                        e.set_match_keep_replay(list(pre_mk) if pre_mk else [])
                    try:
                        e.reset(run_seed, a_run)
                        ok_r = True
                        for a_ in pre_acts:
                            if not e.step(int(a_)) or e.done():
                                ok_r = False
                                break
                        if ok_r and not e.done() and e.info().get("in_battle"):
                            replayed_ok = True
                            is_fatal_battle[i] = True
                    finally:
                        if hasattr(e, "set_match_keep_replay"):
                            e.set_match_keep_replay([])
                if not replayed_ok:
                    set_start(i, mode="dead_seed", seed=run_seed, asc=a_run)
                    e.reset(run_seed, a_run)
                is_dead_seed[i] = True
                ep_seed[i] = int(run_seed)
                run_meta[i] = None   # don't bias snapshot bank with dead-seed runs
                if not ds_no_ban:
                    ban_salt[i], banned_cids[i] = _sample_bans()
            else:
                if not is_eval[i] and run_group_size > 1:
                    run_seed, a_run, bs_, bc_, run_ids[i] = run_q.popleft()
                    set_start(i, mode="run", seed=run_seed, asc=a_run)
                    e.reset(run_seed, a_run)
                    ep_seed[i] = int(run_seed)
                    run_meta[i] = (run_seed, a_run)
                    ban_salt[i], banned_cids[i] = bs_, bc_
                else:
                    probs = eval_probs if is_eval[i] else asc_probs
                    a_run = int(rng.choice(len(probs), p=probs / probs.sum()))
                    run_seed = int(seed_base + rng.integers(0, 2**62))
                    set_start(i, mode="run", seed=run_seed, asc=a_run)
                    e.reset(run_seed, a_run)
                    ep_seed[i] = int(run_seed)
                    run_meta[i] = (run_seed, a_run)
                    if not is_eval[i]:
                        ban_salt[i], banned_cids[i] = _sample_bans()
        else:
            run_meta[i] = None
        prev[i] = e.info()
        ep[i] = dict(ret=0.0, len=0)
        # Pin the two rates together across all rollout boundaries of this run.
        if cfg.get("reward", {}).get("boss_transfer"):
            ep[i]["boss_win"] = (shaper.boss, shaper.win)
        write(i)

    def practice_reward(info, won):
        if won:
            return p_win + (p_win_hp * info["battle_hp"] / info["max_hp"] if p_win_hp and info.get("max_hp", 0) > 0 else 0.0)
        r = p_loss
        if info.get("practice_kind", 0) == 1 and "boss_damage_fraction" in info:  # partial credit at bosses
            r += p_boss_partial * boss_progress(info)
        return r

    try:
        for i in range(len(envs)):
            reset(i)
        pipe.send(("ready", wid))
        while True:
            cmd = pipe.recv()
            if isinstance(cmd, tuple) and cmd[0] == "curriculum":
                asc_probs = np.asarray(cmd[1], dtype=np.float64)
                if len(cmd) > 2 and cmd[2] is not None:
                    eval_probs = np.asarray(cmd[2], dtype=np.float64)
                continue
            if isinstance(cmd, tuple) and cmd[0] == "boss_reward":
                shaper.boss = dict(cmd[1])
                if cmd[2] is not None:
                    shaper.win = cmd[2]
                continue
            if isinstance(cmd, tuple) and cmd[0] == "elite_reward":
                shaper.elite = float(cmd[1])
                continue
            if isinstance(cmd, tuple) and cmd[0] == "hp_coef":
                shaper.hp_coef = float(cmd[1])
                p_hp = float(cmd[2])
                p_hp_boss12 = float(cmd[3]) if len(cmd) > 3 else p_hp
                p_hp_boss3 = float(cmd[4]) if len(cmd) > 4 else p_hp
                continue
            if isinstance(cmd, tuple) and cmd[0] == "floor_refund":
                shaper.floor_refund = float(cmd[1])
                continue
            if isinstance(cmd, tuple) and cmd[0] == "practice_mix":
                boss_frac = float(cmd[1])
                boss_act_w = {int(k): float(v) for k, v in cmd[2].items()} if cmd[2] else None
                continue
            if isinstance(cmd, tuple) and cmd[0] == "act_weights":
                act_w = {int(k): float(v) for k, v in cmd[1].items()}
                continue
            if isinstance(cmd, tuple) and cmd[0] == "practice_frac":
                rebuild_practice_slots(float(cmd[1]))
                continue
            if isinstance(cmd, tuple) and cmd[0] == "ror_act4":
                ror_act4_frac = min(1.0, max(0.0, float(cmd[1])))
                continue
            if isinstance(cmd, tuple) and cmd[0] == "elite_weights":
                if hasattr(sts_env, "set_elite_weights"):
                    for _a, _ws in cmd[1].items():
                        sts_env.set_elite_weights(int(_a), [float(x) for x in _ws])
                continue
            if isinstance(cmd, tuple) and cmd[0] == "dead_seeds":
                ds_q.extend(cmd[1])
                continue
            if isinstance(cmd, tuple) and cmd[0] == "bank":
                view = cmd[1]
                for rid, sd, asc_, acts, ext in cmd[2]:
                    rdata[rid] = (sd, asc_, acts, ext)
                # prune by ALL live bank records (not just view), so pre-min boss snapshots
                # sent before boss_pool_min is reached are kept instead of permanently dropped
                live = set(cmd[3].tolist())
                for rid in [k for k in rdata if k not in live]:
                    del rdata[rid]
                continue
            if cmd == "start_wave":
                for i in range(len(envs)):
                    assert buf.arr["version"][lo+i] == -1
                    reset(i)
                pipe.send(("ready", wid))
                continue
            if cmd == "step":
                finished = []
                sil_events = []
                for i, e in enumerate(envs):
                    j = lo + i
                    if cfg.get("single_wave", False) and buf.arr["version"][j] == -1:
                        rew[j]=done[j]=0
                        continue
                    a = int(act[j])
                    if e.done():
                        # never step a finished env (would read as an illegal action): start the next episode;
                        # this transition carries no reward and cuts the advantage chain
                        rew[j] = 0.0
                        done[j] = 1
                        aux[j] = (0.0, 0.0, 0.0)
                        aux_cut[j] = CUT_DAMAGE | NO_RUN_WIN
                        reset(i)
                        continue
                    pv0 = prev[i]
                    pm0 = pmeta[i]
                    dbg[0] = 1; dbg[1] = i; dbg[2] = a
                    dbg[3] = int(pv0["screen"]) if pv0 else -1
                    dbg[4] = int(pv0["floor"]) if pv0 else -1
                    dbg[5] = int(pm0[1]) if pm0 is not None else -1
                    dbg[6] = int(pm0[0]) if pm0 is not None else (int(run_meta[i][0]) if run_meta[i] else -1)
                    dbg[7] = int(pv0["in_battle"]) if pv0 else -1
                    n_tr = int(tr_n[j])
                    if n_tr < TRACE_LEN:
                        tr_buf[j, n_tr] = a
                    tr_n[j] = n_tr + 1
                    if test_hang is not None:
                        test_steps += 1
                        md = ("synthetic" if is_synth[i] else "ror" if (pm0 is not None and pm0[1] == 4)
                              else "practice" if pm0 is not None else "run")
                        if (test_steps >= test_hang[0] and test_hang[2] in ("any", md) and n_tr >= 5
                                and not os.path.exists(test_hang[1])):     # once (respawned workers carry on)
                            import hashlib
                            with open(test_hang[1], "w") as f_:
                                f_.write(f"{md} {n_tr + 1} {a} {hashlib.md5(e.obs().tobytes()).hexdigest()}"
                                         + chr(10) + e.describe() + chr(10))
                            while True:
                                time.sleep(1)
                    if not e.step(a):
                        raise RuntimeError(f"illegal action {a} in env {j}: {e.describe()}")
                    _resolve_mk(i)
                    if run_meta[i] is not None:
                        hist[i].append(a)
                    elif ror_base[i] is not None:
                        ror_hist[i].append(a)
                    info = e.info()
                    term = bool(e.done())
                    won = bool(e.won())
                    err = bool(info["error"])
                    is_practice = bool(info["practice"])
                    pv = prev[i]
                    if (run_meta[i] is not None and not term and info["in_battle"]
                            and (not pv["in_battle"] or info["floor"] != pv["floor"] or info["encounter"] != pv["encounter"])):
                        battle_entry[i] = (len(hist[i]), len(mk_hist[i]))
                    if is_fatal_battle[i] and not term and not err:
                        if any(info[k] > pv[k] for k in ("battles_won", "bosses_won")) or not info["in_battle"]:
                            term = True
                            won = True
                    run_like = ((not is_practice) or info.get("practice_kind", 0) == 4) and not is_fatal_battle[i]
                    # Capture both fights even when the simulator enters fight two inside step().
                    if (is_practice and pv["practice_kind"] == 1 and pv["act"] == 3
                            and pv["ascension"] == 20 and pv["in_battle"] and not err
                            and (term or info["bosses_won"] > pv["bosses_won"])):
                        ep[i].setdefault("boss_fights", []).append(
                            (pv["encounter"], bool(won or info["bosses_won"] > pv["bosses_won"])))
                    a_win = 1.0 if (term and won and not err and run_like) else 0.0
                    a_fl = max(0, info["floor"] - pv["floor"]) / 55.0 if run_like else 0.0
                    a_dmg = (max(0, pv["battle_hp"] - info["battle_hp"]) / info["max_hp"]
                             if pv["in_battle"] and info.get("max_hp", 0) > 0 and not err else 0.0)
                    aux[j] = (a_win, a_fl, a_dmg)
                    aux_cut[j] = auxiliary_flags(pv, info, run_like, err or (not term and ep[i]["len"] + 1 >= max_steps))
                    if is_fatal_battle[i]:
                        r = (shaper.win if won else shaper.loss) if (term and not err) else 0.0
                    elif is_practice and not run_like:
                        r = practice_reward(info, won) if (term and not err) else 0.0
                        pk = info.get("practice_kind", 0)
                        if pk == 1:
                            hp_c = p_hp_boss3 if pv.get("act", info.get("act", 0)) >= 3 else p_hp_boss12
                        else:
                            hp_c = p_hp
                        if hp_c and info.get("max_hp", 0) > 0 and not err:
                            r += hp_c * (hp_phi(info["battle_hp"] / info["max_hp"], p_hp_concave)
                                         - hp_phi(prev[i]["battle_hp"] / max(1, prev[i]["max_hp"]), p_hp_concave))
                            if term and won and pk == 3 and shaper.hp_terminal_fix:
                                # rest-of-act practice includes campfires/events: zero terminal potential on win
                                # so resting purely to pad end-of-act hp cannot outscore smithing
                                r -= hp_c * hp_phi(info["battle_hp"] / info["max_hp"], p_hp_concave)
                    else:
                        fe = ep[i].get("floor_rew", 0.0)
                        r = shaper(prev[i], info, term and not err, won, fe, ep[i].get("boss_win"))
                        ep[i]["floor_rew"] = fe + shaper.floor_step(prev[i], info)
                        if (practice_on and not is_eval[i] and not term and run_meta[i] is not None
                                and info["screen"] == MAP_SCREEN and not info["in_battle"]):
                            sd, asc_ = run_meta[i]
                            pb_act = pre_boss_act(info["floor"], asc_)
                            if pb_act is not None:
                                if rng.random() < boss_snap_prob:
                                    ext_mk = {"mk": list(mk_hist[i])} if mk_hist[i] else None
                                    new_recs.append(("boss", pb_act, info["floor"], sd, asc_,
                                                     np.asarray(hist[i], dtype=np.uint8), ext_mk))
                            elif rng.random() < snap_prob:
                                ext_mk = {"mk": list(mk_hist[i])} if mk_hist[i] else None
                                new_recs.append(("gen", int(info["act"]), info["floor"], sd, asc_,
                                                 np.asarray(hist[i], dtype=np.uint8), ext_mk))
                        elif (ror_base[i] is not None and not term and int(info["act"]) == 4
                              and info["screen"] == MAP_SCREEN and not info["in_battle"]):
                            rb = ror_base[i]
                            pool_ = "boss" if pre_boss_act(info["floor"], rb["asc"]) == 4 else "gen"
                            if rng.random() < (ror4_boss_prob if pool_ == "boss" else ror4_gen_prob):
                                ext = dict(to_draft=rb["to_draft"], pseed=rb["pseed"], keys=True, seed_battles=True,
                                           racts=np.asarray(ror_hist[i], dtype=np.uint8))
                                if rb.get("mk"):
                                    ext["mk"] = list(rb["mk"])
                                if ror_mk_hist[i]:
                                    ext["rmk"] = list(ror_mk_hist[i])
                                new_recs.append((pool_, 4, info["floor"], rb["seed"], rb["asc"], rb["acts"], ext))
                    prev[i] = info
                    ep[i]["ret"] += r
                    ep[i]["len"] += 1
                    trunc = ep[i]["len"] >= max_steps
                    rew[j] = r
                    done[j] = 1 if (term or trunc) else 0
                    if sil_enabled and ds_targets[i] is not None:
                        status = target_step(ds_targets[i], pv, info, term, won, err or (trunc and not term))
                        if status is not None:
                            sil_events.append((j, ep_seed[i], status, pv["battle_hp"], pv["deck_size"]))
                            if status:
                                ds_targets[i] = None
                    if term or trunc:
                        if pmeta[i] is not None and not err:
                            rid, pk, rd, hp0, fl0, act0 = pmeta[i]
                            if not rd and pk != 4:      # kind 4 never feeds learnability (see SnapshotBank.view)
                                mx = max(1, info.get("max_hp", 1))
                                if pk == 3:
                                    # kind 3 exits battle on death (in_battle=False): measure act progress + last fight damage
                                    pm = pv.get("monster_max_hp", 0)
                                    pv_dmg = (1.0 - pv["monster_hp"] / pm) if (pm and pv.get("in_battle")) else 0.0
                                    bfl = boss_floor_of.get(act0, 50)
                                    edmg = max(0.0, min(1.0, (max(0, info["floor"] - fl0 - 1) + pv_dmg) / max(1, bfl - fl0)))
                                elif pk == 1:
                                    edmg = boss_progress(info)
                                else:
                                    mm = info.get("monster_max_hp", 0)
                                    edmg = (1.0 - info["monster_hp"] / mm) if (mm and info.get("in_battle")) else 0.0
                                results.append((rid, pk, bool(won and term), (hp0 - info["battle_hp"]) / mx, edmg))
                        finished.append(dict(
                            ret=ep[i]["ret"], len=ep[i]["len"], floor=info["floor"], act=info["act"],
                            won=won and not err, error=err, error_msg=info["error_msg"], truncated=trunc and not term,
                            bosses=info["bosses_won"], elites=info["elites_won"], encounter=info["encounter"],
                            hp=info["hp"], deck=info["deck_size"], practice=is_practice,
                            kind=info["practice_kind"], asc=info["ascension"], eval=is_eval[i],
                            rdeck=bool(info.get("practice_random_deck", False)),
                            synth=is_synth[i],
                            boss_fights=ep[i].get("boss_fights", ()),
                            boss_rid=pmeta[i][0] if pmeta[i] is not None else None,
                            start_act=(pmeta[i][5] if pmeta[i] is not None else None),
                            start_floor=(pmeta[i][4] if pmeta[i] is not None else None),
                            ror_act4=is_ror_act4[i],
                            lethal_target=(int(pv["floor"]), int(pv["encounter"]))
                                if term and not won and not err and pv["in_battle"] else None,
                            fatal_entry=(np.asarray(hist[i][:battle_entry[i][0]], dtype=np.uint8),
                                         tuple(mk_hist[i][:battle_entry[i][1]]))
                                if (ds_fatal_battle and term and not won and not err and pv["in_battle"]
                                    and run_meta[i] is not None) else None,
                            fatal_battle=is_fatal_battle[i],
                            env=j, rloo_ticket=run_ids[i],
                            seed=ep_seed[i],
                            dead_seed=is_dead_seed[i],
                            banned=(ban_salt[i] is not None or bool(banned_cids[i]))))
                        if not cfg.get("single_wave", False):
                            reset(i)
                            continue
                        # Mark padding only after writing the terminal event.
                        buf.arr["version"][j]=-1
                        mask[j].fill(0)
                        mask[j,0]=1
                        obs[j].fill(0)
                        buf.arr["tok_len"][j]=0
                    else:
                        write(i)
                dbg[0] = 0
                pipe.send(("ok", finished, new_recs, results, sil_events))
                new_recs, results = [], []
            elif cmd == "close":
                break
    except Exception:
        try:
            pipe.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        buf.close()


class WorkerPool:
    def __init__(self, n_workers, envs_per_worker, cfg, seed):
        self.n_workers = n_workers
        self.epw = envs_per_worker
        self.n = n_workers * envs_per_worker
        self.cfg = cfg
        self.seed = seed
        self.buf = SharedBuffers(self.n)
        self.ctx = mp.get_context("spawn")
        self.procs = [None] * n_workers
        self.pipes = [None] * n_workers
        self.respawns = 0
        self.mk_scorer = None
        self.pending_probs = [None] * n_workers
        self.pending_boss = [None] * n_workers
        self.pending_elite = [None] * n_workers
        self.pending_hp = [None] * n_workers
        self.pending_frefund = [None] * n_workers
        self.pending_mix = [None] * n_workers
        self.pending_act_w = [None] * n_workers
        self.pending_pfrac = [None] * n_workers
        self.pending_ror4 = [None] * n_workers
        self.pending_elite_w = [None] * n_workers
        self._last_elite_w = None
        ds_cfg = (cfg or {}).get("dead_seed") or {}
        self.ds_enabled = bool(ds_cfg.get("enabled", False))
        self.ds_slots = int(ds_cfg.get("slots_per_worker", 0)) if self.ds_enabled else 0
        self.ds_copies = max(1, int(ds_cfg.get("copies", 8)))
        self.ds_fatal_battle = self.ds_enabled and bool(ds_cfg.get("fatal_battle_only", False))
        self.dead_seed_q = collections.deque(maxlen=max(1, int(ds_cfg.get("max_queue", 64))))
        self.dead_seed_main_q = collections.deque(maxlen=max(1, int(ds_cfg.get("max_queue", 64))))
        self._ds_main_seen = collections.deque(maxlen=512)
        self.pending_ds = [[] for _ in range(n_workers)]
        self._ds_cursor = 0
        self.ds_dispatched_seeds = 0
        self.epoch_id=int(cfg["epoch_id"])
        self.buf.arr["current"].fill(self.epoch_id)
        self.tickets=collections.deque()
        self.dead_tickets=collections.deque()
        self.serial=0
        self.ds_enqueued_seeds = 0
        self.lock = threading.Lock()
        # shared practice snapshots: workers report new ones + practice results with every step reply; each
        # worker gets the live set (ids, learnability weights, replay data it has not seen) every bank_period s
        self.bank = SnapshotBank((cfg or {}).get("practice"))
        self.bank_period = float(((cfg or {}).get("practice") or {}).get("bank_period", 10.0))
        self.step_timeout = float((cfg or {}).get("worker_step_timeout", 60.0))
        self.hang_dir = "hangs"     # train.py points this at checkpoints/<run>/hangs
        self.bank_last_id = [-1] * n_workers
        self.bank_time = [0.0] * n_workers
        self._view, self._view_ver = {}, -1
        self._live_ids = np.empty(0, dtype=np.int64)
        for w in range(n_workers):
            self._spawn(w)
        for w in range(n_workers):
            self._expect_ready(w)

    def _spawn(self, w):
        parent, child = self.ctx.Pipe()
        lo, hi = w * self.epw, (w + 1) * self.epw
        seed = (self.seed * 7919 + w * 104729 + self.respawns * 13) % (2**63)
        p = self.ctx.Process(target=worker_main, args=(w, lo, hi, self.buf.names(), self.n, child, self.cfg, seed), daemon=True)
        p.start()
        self.procs[w], self.pipes[w] = p, parent

    def lease(self, request):
        _,wants_dead,proposal=request
        if wants_dead and (self.dead_tickets or self.dead_seed_q or self.dead_seed_main_q):
            if not self.dead_tickets:
                item = self.dead_seed_q.popleft() if self.dead_seed_q else self.dead_seed_main_q.popleft()
                gid=("dead",self.ds_dispatched_seeds)
                self.ds_dispatched_seeds+=1
                self.dead_tickets.extend((self.epoch_id,"dead",(*item,(gid,i))) for i in range(self.ds_copies))
            return self.dead_tickets.popleft()
        if not self.tickets:
            gid=("main",self.serial)
            self.serial+=1
            self.tickets.extend((self.epoch_id,"main",(*proposal,(gid,i))) for i in range(self.cfg["run_group_size"]))
        return self.tickets.popleft()

    def _expect_ready(self, w):
        msg = self.pipes[w].recv()
        while msg[0]=="lease":
            self.pipes[w].send(self.lease(msg))
            msg=self.pipes[w].recv()
        if msg[0] != "ready":
            raise RuntimeError(f"worker {w} failed to start: {msg}")

    def set_asc_probs(self, probs, eval_probs=None):
        """Delivered to each worker right before its next step command (lock-protected hand-off)."""
        p_list = list(map(float, probs))
        e_list = list(map(float, eval_probs)) if eval_probs is not None else None
        with self.lock:
            for w in range(self.n_workers):
                self.pending_probs[w] = (p_list, e_list)
            self.cfg["asc_probs"] = p_list   # respawned workers start with the latest mix
            if e_list is not None:
                self.cfg["eval_probs"] = e_list

    def set_boss_reward(self, boss, win=None):
        """New per-act boss reward table for the full-run reward (reward annealing)."""
        b = {int(k): float(v) for k, v in boss.items()}
        with self.lock:
            for w in range(self.n_workers):
                self.pending_boss[w] = (b, win)
            if win is not None:
                self.cfg.setdefault("reward", {})["win"] = win
            self.cfg.setdefault("reward", {})["boss"] = b   # respawned workers start with it

    def set_elite_reward(self, elite):
        """Linearly annealed elite kill reward for full runs (leaves elite practice intact)."""
        val = float(elite)
        with self.lock:
            for w in range(self.n_workers):
                self.pending_elite[w] = val
            self.cfg.setdefault("reward", {})["elite"] = val  # respawned workers start with it

    def set_hp_coef(self, main_hp, prac_hp, boss12_hp=None, boss3_hp=None):
        """Linearly annealed HP shaping coefficients for full runs/RoR and battle practice."""
        b12 = prac_hp if boss12_hp is None else boss12_hp
        b3 = prac_hp if boss3_hp is None else boss3_hp
        v = (float(main_hp), float(prac_hp), float(b12), float(b3))
        with self.lock:
            for w in range(self.n_workers):
                self.pending_hp[w] = v
            self.cfg.setdefault("reward", {})["hp_coef"] = v[0]
            self.cfg.setdefault("practice", {})["hp_coef"] = v[1]
            self.cfg.setdefault("practice", {})["hp_coef_boss12"] = v[2]
            self.cfg.setdefault("practice", {})["hp_coef_boss3"] = v[3]

    def set_floor_refund(self, coef):
        """Linearly annealed floor reward refund on loss (0.0 -> 1.0)."""
        val = max(0.0, min(1.0, float(coef)))
        with self.lock:
            for w in range(self.n_workers):
                self.pending_frefund[w] = val
            self.cfg.setdefault("reward", {})["floor_refund"] = val

    def set_practice_mix(self, boss_frac, boss_act_w):
        """Boss share of practice fights and its per-act weights (dynamic, from where full runs die)."""
        m = (float(boss_frac), {int(k): float(v) for k, v in (boss_act_w or {}).items()})
        with self.lock:
            for w in range(self.n_workers):
                self.pending_mix[w] = m
            pc = self.cfg.setdefault("practice", {})
            pc["boss_fraction_live"], pc["boss_act_weights_live"] = m   # respawned workers start with it

    def set_act_weights(self, act_w):
        """Per-act weights for general practice (elite / hallway / rest-of-act)."""
        aw = {int(k): float(v) for k, v in act_w.items()}
        with self.lock:
            for w in range(self.n_workers):
                self.pending_act_w[w] = aw
            self.cfg.setdefault("practice", {})["act_weights_live"] = aw   # respawned workers start with it

    def set_practice_fraction(self, frac):
        """Dynamic fraction of envs running combat practice (e.g. cold-start 0.65 -> mid/late 0.35)."""
        f = max(0.0, min(1.0, float(frac)))
        with self.lock:
            for w in range(self.n_workers):
                self.pending_pfrac[w] = f
            self.cfg.setdefault("practice", {})["fraction_live"] = f       # respawned workers start with it

    def set_ror_act4_fraction(self, frac):
        """Share of rest-of-run practice episodes that start with all 3 keys (-> Act 4 / the Heart)."""
        f = max(0.0, min(1.0, float(frac)))
        with self.lock:
            for w in range(self.n_workers):
                self.pending_ror4[w] = f
            self.cfg.setdefault("practice", {})["ror_act4_frac_live"] = f   # respawned workers start with it

    def send_step(self, actions, w_lo=0, w_hi=None):
        """Dispatch step command to workers [w_lo, w_hi). actions: np.int64 for envs [w_lo*epw, w_hi*epw)."""
        if w_hi is None:
            w_hi = self.n_workers
        with self.lock:
            pends = [self.pending_probs[w] for w in range(w_lo, w_hi)]
            pboss = [self.pending_boss[w] for w in range(w_lo, w_hi)]
            pelite = [self.pending_elite[w] for w in range(w_lo, w_hi)]
            php = [self.pending_hp[w] for w in range(w_lo, w_hi)]
            pfref = [self.pending_frefund[w] for w in range(w_lo, w_hi)]
            pmix = [self.pending_mix[w] for w in range(w_lo, w_hi)]
            pactw = [self.pending_act_w[w] for w in range(w_lo, w_hi)]
            ppfrac = [self.pending_pfrac[w] for w in range(w_lo, w_hi)]
            pror4 = [self.pending_ror4[w] for w in range(w_lo, w_hi)]
            pelitew = [self.pending_elite_w[w] for w in range(w_lo, w_hi)]
            pds = [self.pending_ds[w] for w in range(w_lo, w_hi)]
            for w in range(w_lo, w_hi):
                self.pending_probs[w] = None
                self.pending_boss[w] = None
                self.pending_elite[w] = None
                self.pending_hp[w] = None
                self.pending_frefund[w] = None
                self.pending_mix[w] = None
                self.pending_act_w[w] = None
                self.pending_pfrac[w] = None
                self.pending_ror4[w] = None
                self.pending_elite_w[w] = None
                self.pending_ds[w] = []
        now = time.time()
        for w in range(w_lo, w_hi):
            if now - self.bank_time[w] >= self.bank_period and self.bank.recs:
                with self.lock:
                    if self._view_ver != self.bank.version:
                        self._view, self._view_ver = self.bank.view(), self.bank.version
                        self._live_ids = np.fromiter(self.bank.recs.keys(), dtype=np.int64, count=len(self.bank.recs))
                    recs = self.bank.records_after(self.bank_last_id[w])
                    self.bank_last_id[w] = self.bank.next_id - 1
                self.pipes[w].send(("bank", self._view, recs, self._live_ids))
                self.bank_time[w] = now
        for idx, w in enumerate(range(w_lo, w_hi)):
            if pends[idx] is not None:
                self.pipes[w].send(("curriculum", *pends[idx]))
            if pboss[idx] is not None:
                self.pipes[w].send(("boss_reward", *pboss[idx]))
            if pelite[idx] is not None:
                self.pipes[w].send(("elite_reward", pelite[idx]))
            if php[idx] is not None:
                self.pipes[w].send(("hp_coef", *php[idx]))
            if pfref[idx] is not None:
                self.pipes[w].send(("floor_refund", pfref[idx]))
            if pmix[idx] is not None:
                self.pipes[w].send(("practice_mix", *pmix[idx]))
            if pactw[idx] is not None:
                self.pipes[w].send(("act_weights", pactw[idx]))
            if ppfrac[idx] is not None:
                self.pipes[w].send(("practice_frac", ppfrac[idx]))
            if pror4[idx] is not None:
                self.pipes[w].send(("ror_act4", pror4[idx]))
            if pelitew[idx] is not None:
                self.pipes[w].send(("elite_weights", pelitew[idx]))
            if pds[idx]:
                self.pipes[w].send(("dead_seeds", pds[idx]))
        self.buf.arr["act"][w_lo * self.epw:w_hi * self.epw] = actions
        for w in range(w_lo, w_hi):
            self.pipes[w].send("step")

    def _dump_hang(self, w, d, text):
        """Watchdog timeout: save the hung env's start record + action trace (scripts/hang_replay.py replays it)."""
        try:
            stage, i = int(d[0]), int(d[1])
            out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), worker=w, dbg=[int(x) for x in d], text=text,
                       character=self.cfg.get("character", "ironclad"), multi_pick=bool(self.cfg.get("multi_pick", False)),
                       rest_block_frac=float(self.cfg.get("rest_block_frac", 1.0)))
            if 0 <= i < self.epw:
                j = w * self.epw + i
                a = self.buf.arr
                n_st = int(a["start_n"][j])
                out["env"] = j
                out["start"] = pickle.loads(a["start"][j, :n_st].tobytes()) if n_st > 0 else None
                n_tr = int(a["trace_n"][j])
                out["trace_len"] = n_tr
                out["trace"] = a["trace"][j, :min(n_tr, TRACE_LEN)].astype(np.int64).tolist()
            if stage == 2:   # hung while replaying a bank snapshot: dbg id is the snapshot
                with self.lock:
                    r = self.bank.recs.get(int(d[6]))
                if r is not None:
                    out["replay"] = dict(rid=int(d[6]), seed=r["seed"], asc=r["asc"], acts=r["actions"], to_draft=bool(d[2]),
                                         ext=r.get("ext"))
            os.makedirs(self.hang_dir, exist_ok=True)
            path = os.path.join(self.hang_dir, time.strftime("hang_%Y%m%d_%H%M%S") + f"_w{w}.pkl")
            with open(path, "wb") as f:
                pickle.dump(out, f, protocol=4)
            return path
        except Exception as ex:   # never let forensics break the respawn
            print(f"[watchdog] hang dump failed: {ex!r}", flush=True)
            return None

    def recv_step(self, w_lo=0, w_hi=None, sil_events=None, t_idx=0):
        """Collect step replies from workers [w_lo, w_hi), respawning any crashed worker."""
        if w_hi is None:
            w_hi = self.n_workers
        finished, crashed = [], []
        _DBG_STAGE = {0: "idle", 1: "step", 2: "replay", 3: "reset_prac", 4: "reset_synth"}
        for w in range(w_lo, w_hi):
            p = self.pipes[w]
            try:
                while True:
                    if self.step_timeout > 0 and not p.poll(self.step_timeout):
                        d = self.buf.arr["dbg"][w * self.epw]
                        st_s = _DBG_STAGE.get(int(d[0]), str(int(d[0])))
                        msg = ("error", f"worker {w} timed out after {self.step_timeout:.0f}s "
                               f"(stage={st_s} env={int(d[1])} act={int(d[2])} screen={int(d[3])} "
                               f"floor={int(d[4])} pkind={int(d[5])} id={int(d[6])} ib={int(d[7])})")
                        path = self._dump_hang(w, d, msg[1])
                        if path:
                            msg = ("error", msg[1] + f" -> {path}")
                        break
                    msg = p.recv()
                    if msg[0]=="lease":
                        p.send(self.lease(msg))
                        continue
                    if isinstance(msg, tuple) and msg[0] == "mk_probe":
                        try:
                            sc = self.mk_scorer(msg[6],msg[1], msg[2], msg[3], msg[4], msg[5]) if self.mk_scorer is not None else [0.0] * int(msg[5])
                        except Exception as _mk_ex:
                            print(f"[mk_probe error w={w}] {_mk_ex}", flush=True)
                            sc = [0.0] * int(msg[5])
                        p.send(("mk_scores", sc))
                        continue
                    break
            except (EOFError, ConnectionResetError, BrokenPipeError):
                msg = ("error", "worker process died (simulator assert?)")
            if msg[0] == "ok":
                if sil_events is not None:
                    sil_events.extend((t_idx,*event) for event in msg[4])
                finished.extend(msg[1])
                with self.lock:
                    for episode in msg[1]:
                        if episode["boss_fights"]:
                            self.bank.observe_bosses(episode)
                        self.bank.observe_elite(episode)
                        if (self.ds_enabled and self.ds_slots > 0
                                and not episode.get("won") and not episode.get("error") and not episode.get("truncated")
                                and not episode.get("practice") and not episode.get("dead_seed")
                                and episode.get("seed") is not None):
                            if episode.get("eval"):
                                if self.ds_fatal_battle:
                                    if episode.get("fatal_entry") is not None:
                                        self.dead_seed_q.append((int(episode["seed"]), int(episode["asc"]),
                                                                 episode["lethal_target"], episode["fatal_entry"]))
                                        self.ds_enqueued_seeds += 1
                                else:
                                    self.dead_seed_q.append((int(episode["seed"]), int(episode["asc"]),
                                                             episode["lethal_target"]))
                                    self.ds_enqueued_seeds += 1
                            elif self.ds_fatal_battle and episode.get("fatal_entry") is not None:
                                sd_ = int(episode["seed"])
                                if sd_ not in self._ds_main_seen:
                                    self._ds_main_seen.append(sd_)
                                    self.dead_seed_main_q.append((sd_, int(episode["asc"]),
                                                                  episode["lethal_target"], episode["fatal_entry"]))
                                    self.ds_enqueued_seeds += 1
                    if self.bank.elite_focus:
                        ew = self.bank.elite_focus_weights()
                        if ew != self._last_elite_w:
                            self._last_elite_w = ew
                            self.cfg.setdefault("practice", {})["elite_weights_live"] = ew
                            for _w in range(self.n_workers):
                                self.pending_elite_w[_w] = ew
                    for rec in msg[2]:       # (pool, act, floor, seed, asc, actions[, ext])
                        self.bank.add(*rec)
                    for rid, kind, won, hp_loss, edmg in msg[3]:
                        self.bank.result(rid, kind, won, hp_loss, edmg)
            else:
                crashed.append((w, msg[1]))
        for w, err in crashed:
            # restart the worker; its envs start fresh episodes (current trajectories are cut)
            lo, hi = w * self.epw, (w + 1) * self.epw
            try:
                self.procs[w].kill()
                self.procs[w].join(timeout=2)
                self.procs[w].close()
            except Exception:
                pass
            try:
                self.pipes[w].close()
            except Exception:
                pass
            self.respawns += 1
            self.bank_last_id[w] = -1      # a new process has no replay data: resend everything
            self.bank_time[w] = 0.0
            self._spawn(w)
            self._expect_ready(w)
            self.buf.arr["done"][lo:hi] = 1
            self.buf.arr["rew"][lo:hi] = 0.0
            self.buf.arr["aux"][lo:hi] = 0.0
            self.buf.arr["aux_cut"][lo:hi] = CUT_DAMAGE | NO_RUN_WIN
        return finished, crashed

    def bank_stats(self) -> dict:
        with self.lock:
            return self.bank.stats()

    def save_bank(self, path: str) -> bool:
        """Snapshot the shared practice bank under lock, then write atomically to disk outside lock."""
        with self.lock:
            if not self.bank.recs:
                return False
            sd = self.bank.state_dict()
        SnapshotBank.write_state(sd, path)
        return True

    def load_bank(self, path: str) -> tuple[bool, str]:
        """Restore a persisted SnapshotBank (replay-verified against the current simulator binary)."""
        import sts_env
        verify_env = sts_env.Env()
        verify_env.rest_block_frac = 2.0
        with self.lock:
            ok, msg = self.bank.load_file(path, verify_env=verify_env)
            if ok:
                self._view_ver = -1
                self.bank_last_id = [-1] * self.n_workers
                self.bank_time = [0.0] * self.n_workers
        return ok, msg

    def step(self, actions):
        """actions: np.int64[n]. Returns list of finished-episode dicts and list of crashed worker ids."""
        self.send_step(actions)
        return self.recv_step()

    def close(self):
        for p in self.pipes:
            try:
                p.send("close")
            except Exception:
                pass
        for pr in self.procs:
            pr.join(timeout=3)
            if pr.is_alive():
                pr.kill()
        self.buf.close(unlink=True)
