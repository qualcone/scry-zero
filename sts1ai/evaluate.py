"""Fixed-seed evaluation: win rate, average floor, act reached, death causes. Optional MCTS baseline.

python -m sts1ai.evaluate [--ckpt checkpoints/a20_main/best.pt] [--games 500] [--greedy] [--mcts 0]
Eval seeds are 1..games; training seeds are >= 1e9, so they never overlap.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import time

import numpy as np
import torch

import sts1ai.env as E
from sts1ai.checkpoint import CheckpointManager
from sts1ai.model import build_model
from sts1ai.surgery import load_net
from sts1ai.workers import BATTLE_SCREEN
from sts1ai.matchkeep import make_torch_scorer, resolve_match_keep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def encounter_names():
    # same enum in both simulator trees; the cloud packages only ship sts_lightspeed_sts1ai,
    # and a standalone checkout has no simulator source at all -> return [] so death causes fall back to numeric ids
    for path in (os.path.join(ROOT, "sts_lightspeed", "include", "constants", "MonsterEncounters.h"),
                 os.path.join(ROOT, "sts_lightspeed_sts1ai", "include", "constants", "MonsterEncounters.h")):
        if not os.path.exists(path):
            continue
        s = open(path, encoding="utf-8", errors="ignore").read()
        body = re.search(r"enum class MonsterEncounter\b[^{]*\{(.*?)\};", s, re.S).group(1)
        body = re.sub(r"//.*", "", body)
        return [x.split("=")[0].strip() for x in body.split(",") if x.strip()]
    return []


def find_ckpt(arg):
    if arg:
        return arg
    d = os.path.join(ROOT, "checkpoints")
    runs = sorted((os.path.join(d, r) for r in os.listdir(d)), key=os.path.getmtime, reverse=True) if os.path.isdir(d) else []
    for r in runs:
        for name in ("best.pt",):
            if os.path.exists(os.path.join(r, name)):
                return os.path.join(r, name)
        m = CheckpointManager(r).latest()
        if m:
            return m
    raise SystemExit("no checkpoint found")


@torch.no_grad()
def run_policy(net, dev, games, asc, batch, greedy):
    import sts_env
    _mk_scorer = make_torch_scorer(net, dev, E.LAYOUT["rw_card"], E.LAYOUT["rw_skip"])
    envs = [sts_env.Env() for _ in range(min(batch, games))]
    for _e in envs:
        if hasattr(_e, "external_match_keep"):
            _e.external_match_keep = True
    next_seed = 1
    active = {}
    results = []

    def start(i):
        nonlocal next_seed
        if next_seed > games:
            return False
        envs[i].reset(next_seed, asc)
        active[i] = next_seed
        next_seed += 1
        return True

    for i in range(len(envs)):
        start(i)
    while active:
        ids = list(active.keys())
        obs = np.stack([envs[i].obs() for i in ids])
        cards = [envs[i].cards() for i in ids]
        tok = np.stack([c[0] for c in cards]); tokf = np.stack([c[1] for c in cards])
        mask = np.stack([envs[i].mask() for i in ids]).astype(bool)
        o = torch.from_numpy(obs).to(dev)
        logits, _ = net(o, torch.from_numpy(tok).to(dev), torch.from_numpy(tokf).to(dev),
                        torch.from_numpy(mask).to(dev), o[:, BATTLE_SCREEN] > 0.5)
        acts = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        for i, a in zip(ids, acts.tolist()):
            e = envs[i]
            e.step(int(a))
            if hasattr(e, 'in_match_keep') and e.in_match_keep():
                resolve_match_keep(e, _mk_scorer)
            if e.done():
                info = e.info()
                results.append(dict(seed=active[i], won=e.won(), floor=info["floor"], act=info["act"],
                                    encounter=info["encounter"], error=info["error"]))
                del active[i]
                start(i)
    return results


def summarize(name, res, enc_names):
    wr = np.mean([r["won"] for r in res]) * 100
    fl = np.mean([r["floor"] for r in res])
    print(f"\n== {name}: {len(res)} games  win {wr:.1f}%  avg floor {fl:.2f}")
    acts = collections.Counter(r["act"] for r in res)
    print("   act reached:", {k: f"{v/len(res)*100:.1f}%" for k, v in sorted(acts.items())})
    deaths = collections.Counter(enc_names[r["encounter"]] if 0 <= r["encounter"] < len(enc_names) else str(r["encounter"])
                                 for r in res if not r["won"])
    if deaths:
        print("   top death causes:", ", ".join(f"{k} {v}" for k, v in deaths.most_common(10)))
    errs = sum(r.get("error", False) for r in res)
    if errs:
        print(f"   simulator errors: {errs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--asc", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    ap.add_argument("--raw", action="store_true", help="use raw weights instead of EMA")
    ap.add_argument("--mcts", type=int, default=0, help="also run the built-in MCTS agent with this many simulations")
    a = ap.parse_args()
    enc = encounter_names()

    path = find_ckpt(a.ckpt)
    st = CheckpointManager.load(path, "cpu")
    import sts1ai
    sts1ai.set_character(st.get("character") or st["config"]["env"].get("character", "ironclad"))
    sts1ai.set_multi_pick(bool(st["config"]["env"].get("multi_pick", False)))
    sts1ai.set_lethal_hints(bool(st["config"]["env"].get("lethal_hints", False)))
    sts1ai.set_rest_block(float(st["config"]["env"].get("rest_block_frac", 1.0)))
    sts1ai.set_potion_swap(bool(st["config"]["env"].get("potion_swap", False)))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(st["config"].get("model")).to(dev).eval()
    import sts_env
    load_net(net, st["model"] if a.raw else st["ema"], st.get("obs_layout"), [tuple(x) for x in sts_env.obs_layout()])
    print(f"checkpoint: {path}  (update {st['update']}, {st['global_step']/1e6:.1f}M steps)")
    t = time.time()
    res = run_policy(net, dev, a.games, a.asc, a.batch, a.greedy)
    summarize(f"policy ({'greedy' if a.greedy else 'sampled'}, {'raw' if a.raw else 'EMA'})", res, enc)
    print(f"   time {time.time()-t:.0f}s")

    if a.mcts:
        import sts_env
        t = time.time()
        mres = []
        for s in range(1, a.games + 1):
            r = sts_env.mcts_playout(s, a.asc, a.mcts)
            mres.append(dict(won=r["won"], floor=r["floor"], act=0, encounter=-1))
        wr = np.mean([r["won"] for r in mres]) * 100
        print(f"\n== MCTS({a.mcts}): win {wr:.1f}%  avg floor {np.mean([r['floor'] for r in mres]):.2f}  time {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
