"""Shared practice-snapshot bank (lives in the main process, shared by all workers).

A snapshot is stored as (seed, ascension, action list): replaying it in a fresh Env reproduces the state
exactly (tmp/replay_test.py: 300/300 identical, ~0.2 ms each), so it can be sent to every worker as a few
hundred bytes instead of a C++ object.

Pools per act:
  gen  - random map decisions of full runs (elite / hallway / rest-of-act practice; boss fallback)
  boss - the map decision right before the boss (deck, relics, potions, hp as the run arrives)

Learnability (AlphaDefect / user, 2026-12-04): every (snapshot, practice kind) keeps recent results. After
`min_tries` tries a kind is switched off for that snapshot when it is
  trivial:  win rate >= easy_win and mean hp lost when winning < easy_hp_loss (of max hp)
  hopeless: win rate <= hard_win and mean enemy hp removed when losing < hard_enemy_dmg
Live snapshots are sampled by weight p(1-p) with p = (wins + 0.5) / (tries + 1) (new ones: 0.25).
Random-deck fights do not count (different deck).

Two-stage records (2026-12-08): act-4 snapshots taken inside rest-of-run practice that started with all three keys
(ror_act4). That episode began from a bank snapshot (optionally rewound to its last card-reward screen) and was
reset with fresh randomness + keys, so it cannot be replayed from the run's start alone. Such a record keeps the
base run (seed, asc, actions) plus ext = dict(to_draft, pseed, keys, racts): replay the base, reset_practice(snap, 4,
pseed) with give_keys, then step racts. Plain records have ext None; old bank.pkl files load unchanged.
"""
from __future__ import annotations

import collections
import os
import pickle

import numpy as np

import sts1ai.env as E


def replay_to_snapshot(env, seed, asc, acts, to_draft=False, mk_pairs=None):
    """Replay a recorded run (seed, ascension, actions) on env and return its snapshot; with to_draft, the
    snapshot of the last pure card-reward screen on the way (no gold / relic pending), if there was one.
    None if an action is rejected."""
    L = E.LAYOUT
    a_rw, a_skip, a_gold, a_relic = L["rw_card"], L["rw_skip"], L["rw_gold"], L["rw_relic"]
    if hasattr(env, "set_match_keep_replay"):
        env.set_match_keep_replay(list(mk_pairs) if mk_pairs else [])
    env.reset(int(seed), int(asc))
    draft_snap = None
    for a_ in acts:
        ai = int(a_)
        if to_draft and a_rw <= ai <= a_skip and env.info()["screen"] == 2:   # rewards screen
            m_ = env.mask()
            if m_[a_rw:a_rw + 20].any() and not (m_[a_gold] or m_[a_relic:a_skip].any()):
                draft_snap = env.snapshot()
        if not env.step(ai):
            return None
    return draft_snap if (to_draft and draft_snap is not None) else env.snapshot()


def replay_record(env, seed, asc, acts, ext=None, to_draft=False):
    """Snapshot of a bank record (plain or two-stage, see module doc); to_draft applies to plain records only.
    Leaves env in the record's state (callers may read env.info()). None if the replay fails."""
    if not ext or "racts" not in ext:
        mk = ext.get("mk") if isinstance(ext, dict) else None
        return replay_to_snapshot(env, seed, asc, acts, to_draft, mk_pairs=mk)
    snap = replay_to_snapshot(env, seed, asc, acts, bool(ext.get("to_draft", False)), mk_pairs=ext.get("mk"))
    if snap is None:
        return None
    env.give_keys = bool(ext.get("keys", False))
    if hasattr(env, "set_match_keep_replay"):
        env.set_match_keep_replay(list(ext.get("rmk") or []))
    try:
        if not env.reset_practice(snap, 4, int(ext["pseed"]), False, bool(ext.get("seed_battles", False))):
            return None
    finally:
        env.give_keys = False
    for a_ in ext["racts"]:
        if not env.step(int(a_)):
            return None
    return env.snapshot()


def _character():
    # the process-wide character (sts1ai.set_character / STS1AI_CHARACTER); snapshots replay only for it
    return os.environ.get("STS1AI_CHARACTER", "ironclad").lower()

def _ext(ext):
    """Normalised replay metadata: optional Match&Keep pairs ('mk') and/or two-stage RoR data."""
    if not ext:
        return None
    out = {}
    if ext.get("mk"):
        out["mk"] = [(int(a), int(b)) for a, b in ext["mk"]]
    if "racts" in ext:
        out.update(to_draft=bool(ext.get("to_draft", False)), pseed=int(ext["pseed"]),
                   keys=bool(ext.get("keys", False)), seed_battles=bool(ext.get("seed_battles", False)),
                   racts=np.asarray(ext["racts"], dtype=np.uint8).copy())
        if ext.get("rmk"):
            out["rmk"] = [(int(a), int(b)) for a, b in ext["rmk"]]
    return out or None


KINDS = (0, 1, 2, 3)          # elite, boss, hallway, rest of the act
GEN_KINDS = {0, 1, 2, 3}
BOSS_KINDS = {1}


# MonsterEncounter, not MonsterId. Preserve the actual pair and its order.
ACT3_BOSSES = {53: "awakened", 54: "time_eater", 55: "donu_deca"}
ACT_ELITES = {
    1: [(15, "nob"), (16, "lagavulin"), (17, "sentries")],
    2: [(34, "leader"), (35, "slavers"), (36, "book")],
    3: [(50, "giant_head"), (51, "nemesis"), (52, "reptomancer")],
}
_ELITE_TO_ACT = {eid: a for a, lst in ACT_ELITES.items() for eid, _ in lst}


class SnapshotBank:
    def __init__(self, cfg: dict | None):
        cfg = cfg or {}
        self.size = {"gen": int(cfg.get("pool_size", 1000)), "boss": int(cfg.get("boss_pool_size", 400))}
        self.focus = cfg.get("boss_focus") or {}
        self.focus_min = int(self.focus.get("min_fights", 50))
        self.focus_cap = float(self.focus.get("max_multiplier", 1.5))
        window = int(self.focus.get("window", 300))
        if not (1 <= self.focus_min <= window and 1 <= self.focus_cap <= 3):
            raise ValueError("invalid boss_focus settings")
        self.fights = {(slot, b): collections.deque(maxlen=window)
                       for slot in (0, 1) for b in ACT3_BOSSES}
        self.elite_focus = cfg.get("elite_focus") or {}
        self.elite_focus_min = int(self.elite_focus.get("min_fights", 50))
        self.elite_focus_cap = float(self.elite_focus.get("max_multiplier", 1.8))
        ewin = int(self.elite_focus.get("window", 300))
        if self.elite_focus and not (1 <= self.elite_focus_min <= ewin and 1.0 <= self.elite_focus_cap <= 3.0):
            raise ValueError("invalid elite_focus settings")
        self.elite_fights = {eid: collections.deque(maxlen=ewin) for eid in _ELITE_TO_ACT}
        self.boss_min = int(cfg.get("boss_pool_min", 30))
        lc = cfg.get("learnability") or {}
        self.min_tries = int(lc.get("min_tries", 4))
        self.window = int(lc.get("window", 8))          # stats are halved once tries reach 2x window
        self.easy_win = float(lc.get("easy_win", 0.9))
        self.easy_hp_loss = float(lc.get("easy_hp_loss", 0.1))
        self.hard_win = float(lc.get("hard_win", 0.1))
        self.hard_enemy_dmg = float(lc.get("hard_enemy_dmg", 0.3))
        self.w_floor = float(lc.get("min_weight", 0.02))
        self.recs: dict[int, dict] = {}
        self.fifo = {(p, a): collections.deque() for p in ("gen", "boss") for a in (1, 2, 3, 4)}
        self.boss_ready = {a: False for a in (1, 2, 3, 4)}   # once an act's pre-boss pool hits boss_min, never fall back to early-act gen
        self.next_id = 0
        self.version = 0
        self.pruned = collections.Counter()   # ("easy"|"hard", kind) -> count
        self.added = collections.Counter()

    # ---------------- records ----------------
    def add(self, pool: str, act: int, floor: int, seed: int, asc: int, actions, ext=None) -> int:
        act = min(4, max(1, int(act)))
        rid = self.next_id
        self.next_id += 1
        self.recs[rid] = dict(id=rid, pool=pool, act=act, floor=int(floor), seed=int(seed), asc=int(asc),
                              actions=np.asarray(actions, dtype=np.uint8), stats={}, off=set(), ext=_ext(ext))
        q = self.fifo[(pool, act)]
        q.append(rid)
        while len(q) > self.size[pool]:
            self.recs.pop(q.popleft(), None)
        if pool == "boss" and len(q) >= self.boss_min:
            self.boss_ready[act] = True
        self.added[pool] += 1
        if ext:
            self.added[f"{pool}_ror4"] += 1
        self.version += 1
        return rid

    def result(self, rid: int, kind: int, won: bool, hp_loss: float, enemy_dmg: float):
        r = self.recs.get(rid)
        if r is None:
            return
        st = r["stats"].setdefault(kind, [0.0, 0.0, 0.0, 0.0])   # tries, wins, hp lost (wins), enemy dmg (losses)
        st[0] += 1
        if won:
            st[1] += 1
            st[2] += max(0.0, hp_loss)
        else:
            st[3] += max(0.0, enemy_dmg)
        if st[0] >= 2 * self.window:
            for k in range(4):
                st[k] *= 0.5
        n, w = st[0], st[1]
        if n >= self.min_tries and kind not in r["off"]:
            wr = w / n
            hp_l = st[2] / w if w > 0 else 0.0
            dmg = st[3] / (n - w) if n > w else 1.0
            verdict = None
            if wr >= self.easy_win and hp_l < self.easy_hp_loss:
                verdict = "easy"
            elif wr <= self.hard_win and dmg < self.hard_enemy_dmg:
                verdict = "hard"
            if verdict:
                r["off"].add(kind)
                self.pruned[(verdict, kind)] += 1
                need = BOSS_KINDS if r["pool"] == "boss" else ({0, 2, 3} if self.boss_ready[r["act"]] else GEN_KINDS)
                if r["off"] >= need:
                    self._drop(rid)
        self.version += 1

    def _drop(self, rid):
        r = self.recs.pop(rid, None)
        if r is not None:
            try:
                self.fifo[(r["pool"], r["act"])].remove(rid)
            except ValueError:
                pass

    # ---------------- what workers sample from ----------------
    def _weight(self, r, kind):
        st = r["stats"].get(kind)
        n, w = (st[0], st[1]) if st else (0.0, 0.0)
        p = (w + 0.5) / (n + 1.0)
        return max(self.w_floor, p * (1.0 - p))

    def observe_bosses(self, episode):
        if not self.focus or any(episode[k] for k in ("error", "truncated", "synth", "rdeck")):
            return
        rec = self.recs.get(episode["boss_rid"])
        for slot, (boss, won) in enumerate(episode["boss_fights"]):
            if (slot, boss) not in self.fights:
                continue
            self.fights[slot, boss].append(int(won))
            if rec is not None:
                rec.setdefault("boss_order", {})[slot] = boss
        self.version += 1

    def focus_weights(self):
        # Compare like positions. A 10 percentage point shortfall adds 10% weight.
        factors = {}
        for slot in (0, 1):
            rows = {b: self.fights[slot, b] for b in ACT3_BOSSES}
            if min(map(len, rows.values())) < self.focus_min:
                continue
            losses = {b: 1.0 - (sum(v) / len(v)) for b, v in rows.items()}
            mean_loss = sum(losses.values()) / len(losses)
            for b, loss in losses.items():
                factors[slot, b] = 1.0 if mean_loss < 1e-4 else min(self.focus_cap, max(1.0, loss / mean_loss))
        return factors

    def observe_elite(self, episode):
        if not self.elite_focus or any(episode.get(k) for k in ("error", "truncated", "synth", "rdeck")):
            return
        if not (episode.get("practice") and episode.get("kind") == 0):
            return
        eid = int(episode.get("encounter", -1))
        if eid in self.elite_fights:
            self.elite_fights[eid].append(int(bool(episode.get("won"))))

    def elite_focus_weights(self) -> dict:
        out = {}
        for act, lst in ACT_ELITES.items():
            rows = [self.elite_fights[eid] for eid, _ in lst]
            if not self.elite_focus or min(map(len, rows)) < self.elite_focus_min:
                out[act] = [1.0, 1.0, 1.0]
                continue
            losses = [1.0 - (sum(r) / len(r)) for r in rows]
            mean_loss = sum(losses) / len(losses)
            if mean_loss < 1e-4:
                out[act] = [1.0, 1.0, 1.0]
            else:
                out[act] = [round(min(self.elite_focus_cap, max(1.0, l / mean_loss)), 3) for l in losses]
        return out

    def view(self) -> dict:
        """{(kind, act): (ids int64[], weights float32[])} for every kind/act with live snapshots."""
        out = {}
        for act in (1, 2, 3, 4):
            boss_live = [rid for rid in self.fifo[("boss", act)] if 1 not in self.recs[rid]["off"]]
            for kind in KINDS:
                if kind == 1 and self.boss_ready[act]:
                    ids = boss_live    # never fall back to (weaker) early-act states once pre-boss ones exist
                else:
                    ids = [rid for rid in self.fifo[("gen", act)] if kind not in self.recs[rid]["off"]]
                if ids:
                    out[(kind, act)] = (np.asarray(ids, dtype=np.int64),
                                        np.asarray([self._weight(self.recs[i], kind) for i in ids], dtype=np.float32))
            if act == 3 and self.focus and (1, act) in out:
                factors = self.focus_weights()
                ids, weights = out[1, act]
                for n, rid in enumerate(ids):
                    rec = self.recs[rid]
                    if rec["asc"] == 20:
                        weights[n] *= max((factors.get(pair, 1.) for pair in
                                           rec.get("boss_order", {}).items()), default=1.)
            # kind 4 "rest of the run": every live snapshot of the act (general + pre-boss pool), uniform weights.
            # Not filtered by learnability (a good act-2 deck may clear the run only 10-15% of the time; 4 straight
            # losses must not mark it hopeless) and its results are never recorded (workers skip kind 4).
            ids = list(self.fifo[("gen", act)]) + list(self.fifo[("boss", act)])
            if ids:
                out[(4, act)] = (np.asarray(ids, dtype=np.int64), np.ones(len(ids), dtype=np.float32))
        return out

    def records_after(self, last_id: int) -> list:
        """Replay data of live records with id > last_id (what a worker has not been sent yet)."""
        return [(rid, r["seed"], r["asc"], r["actions"], r.get("ext")) for rid, r in self.recs.items() if rid > last_id]

    def stats(self) -> dict:
        d = {}
        if self.focus:
            factors = self.focus_weights()
            for (slot, b), rows in self.fights.items():
                prefix = f"practice/a20_{ACT3_BOSSES[b]}_{slot+1}"
                d[prefix + "_n"] = len(rows)
                if rows:
                    d[prefix + "_win"] = sum(rows) / len(rows)
                d[prefix + "_weight"] = factors.get((slot, b), 1.)
        if self.elite_focus:
            efw = self.elite_focus_weights()
            for act, lst in ACT_ELITES.items():
                ws = efw.get(act, [1.0, 1.0, 1.0])
                for idx, (eid, name) in enumerate(lst):
                    rows = self.elite_fights[eid]
                    prefix = f"practice/elite_{name}"
                    d[prefix + "_n"] = len(rows)
                    if rows:
                        d[prefix + "_win"] = sum(rows) / len(rows)
                    d[prefix + "_weight"] = ws[idx]
        for (p, a), q in self.fifo.items():
            d[f"bank/{p}_act{a}"] = len(q)
        for (v, k), c in self.pruned.items():
            d[f"bank/pruned_{v}_k{k}"] = c
        return d

    # ---------------- disk persistence ----------------
    def state_dict(self) -> dict:
        return {
            "version": 1,
            "boss_fights": {k: list(v) for k, v in self.fights.items()},
            "elite_fights": {k: list(v) for k, v in self.elite_fights.items()},
            "character": _character(),
            "next_id": int(self.next_id),
            "boss_ready": {int(a): bool(v) for a, v in self.boss_ready.items()},
            "pruned": dict(self.pruned),
            "added": dict(self.added),
            "fifo": {k: list(q) for k, q in self.fifo.items()},
            "recs": {
                int(rid): {
                    "id": int(r["id"]), "pool": r["pool"], "act": int(r["act"]), "floor": int(r["floor"]),
                    "seed": int(r["seed"]), "asc": int(r["asc"]),
                    "actions": np.asarray(r["actions"], dtype=np.uint8).copy(),
                    "stats": {int(k): list(v) for k, v in r["stats"].items()},
                    "boss_order": dict(r.get("boss_order", {})),
                    "off": sorted(int(k) for k in r["off"]),
                    "ext": _ext(r.get("ext")),
                }
                for rid, r in self.recs.items()
            },
        }

    def load_state_dict(self, sd: dict, verify_env=None) -> tuple[bool, str]:
        if not isinstance(sd, dict) or "recs" not in sd or "fifo" not in sd:
            return False, "invalid format"
        if sd.get("character", "ironclad") != _character():   # files without the field are Ironclad banks
            return False, f"bank is for {sd.get('character', 'ironclad')}, this run is {_character()}"
        recs_in = sd["recs"]
        if verify_env is not None and recs_in:
            # replay a small sample to ensure the saved bank matches the active simulator binary
            keys = sorted(recs_in.keys())
            step = max(1, len(keys) // 8)
            sample = [recs_in[k] for k in keys[::step][:8]]
            ok = 0
            for r in sample:
                good = replay_record(verify_env, r["seed"], r["asc"], r["actions"], r.get("ext")) is not None
                if good:
                    inf = verify_env.info()
                    if int(inf["act"]) == int(r["act"]) and int(inf["floor"]) == int(r["floor"]):
                        ok += 1
            if ok < max(1, int(round(0.75 * len(sample)))):
                return False, f"simulator mismatch ({ok}/{len(sample)} sample replays matched)"
        self.recs = {}
        self.fifo = {(p, a): collections.deque() for p in ("gen", "boss") for a in (1, 2, 3, 4)}
        for (p, a), ids in sd["fifo"].items():
            if (p, a) not in self.fifo:
                continue
            lim = self.size[p]
            kept = [int(rid) for rid in ids if int(rid) in recs_in][-lim:]
            self.fifo[(p, a)] = collections.deque(kept)
            for rid in kept:
                r = recs_in[rid]
                self.recs[rid] = {
                    "id": rid, "pool": p, "act": int(a), "floor": int(r["floor"]),
                    "seed": int(r["seed"]), "asc": int(r["asc"]),
                    "actions": np.asarray(r["actions"], dtype=np.uint8),
                    "stats": {int(k): list(v) for k, v in (r.get("stats") or {}).items()},
                    "boss_order": dict(r.get("boss_order", {})),
                    "off": set(int(k) for k in (r.get("off") or ())),
                    "ext": _ext(r.get("ext")),
                }
        for key, rows in self.fights.items():
            rows.clear()
            rows.extend(sd.get("boss_fights", {}).get(key, ()))
        for key, rows in self.elite_fights.items():
            rows.clear()
            rows.extend((sd.get("elite_fights") or {}).get(key, ()))
        br = sd.get("boss_ready") or {}
        self.boss_ready = {a: bool(br.get(a, len(self.fifo[("boss", a)]) >= self.boss_min)) for a in (1, 2, 3, 4)}
        self.next_id = max(int(sd.get("next_id", 0)), (max(self.recs) + 1) if self.recs else 0)
        self.pruned = collections.Counter(sd.get("pruned") or {})
        self.added = collections.Counter(sd.get("added") or {})
        self.version += 1
        g = sum(len(self.fifo[("gen", a)]) for a in (1, 2, 3, 4))
        b = sum(len(self.fifo[("boss", a)]) for a in (1, 2, 3, 4))
        return True, f"loaded gen={g} boss={b} (act2 boss={len(self.fifo[('boss', 2)])}, act3 gen={len(self.fifo[('gen', 3)])})"

    @staticmethod
    def write_state(sd: dict, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(sd, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    def load_file(self, path: str, verify_env=None) -> tuple[bool, str]:
        if not os.path.exists(path):
            return False, "not found"
        try:
            with open(path, "rb") as f:
                sd = pickle.load(f)
        except Exception as ex:
            return False, f"read error: {ex}"
        return self.load_state_dict(sd, verify_env=verify_env)
