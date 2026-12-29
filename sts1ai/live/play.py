"""Let the policy play the real game through the relay (sts1ai/live/relay.py must be running inside the game).

    .venv\\Scripts\\python.exe -m sts1ai.live.play --ckpt <checkpoint.pt> --asc 17 --games 1
    --resume         take over the run currently in the game instead of starting one
    --max_floor 17   stop on the map once this floor is reached

The game should run in English (the bridge reads Neow / some event texts) with fast mode on.
Each run writes runs/live/live-<seed>.jsonl (bridge log) and runs/live/policy-<seed>.jsonl (top actions per decision).
"""
import argparse
import json
import os
import secrets
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("STS1AI_LIB", os.path.join(ROOT, "build_live").replace("\\", "/"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sts1ai  # noqa: E402
from sts1ai.checkpoint import CheckpointManager  # noqa: E402
from sts1ai.model import build_model  # noqa: E402
from sts1ai.surgery import load_net  # noqa: E402
from sts1ai.workers import BATTLE_SCREEN  # noqa: E402
from sts1ai.live.agent_settings import DEFAULT_K_AT, clamp_k_at, get_k_at  # noqa: E402
from sts1ai.live.kplan import PlanFollower, plan_run  # noqa: E402


def load_policy(path, device):
    st = CheckpointManager.load(path, "cpu")
    env_cfg = st["config"]["env"]
    sts1ai.set_character(st.get("character") or env_cfg.get("character", "ironclad"))
    sts1ai.set_multi_pick(bool(env_cfg.get("multi_pick", False)))
    sts1ai.set_lethal_hints(bool(env_cfg.get("lethal_hints", False)))
    sts1ai.set_rest_block(float(env_cfg.get("rest_block_frac", 1.0)))
    sts1ai.set_potion_swap(bool(env_cfg.get("potion_swap", False)))
    import sts_env
    net = build_model(st["config"].get("model")).to(device).eval()
    load_net(net, st["ema"], st.get("obs_layout"), [tuple(x) for x in sts_env.obs_layout()])
    return net, st


class Policy:
    def __init__(self, net, device, log_path, greedy=True, pause=0.0, pause_screens=(), plan=None):
        self.net, self.dev, self.greedy = net, device, greedy
        self.pause, self.pause_screens = pause, set(pause_screens)
        self.log = open(log_path, "a", encoding="utf-8", buffering=1)
        self.set_plan(plan)

    def _on_plan_event(self, ev):
        try:
            self.log.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def set_plan(self, plan):
        self.follower = PlanFollower(plan, on_event=self._on_plan_event)

    @torch.no_grad()
    def __call__(self, env, ctx):
        mask_arr = env.mask().astype(bool)
        try:
            planned = self.follower.pick(env, mask_arr)
            if planned is not None:
                a = int(planned)
                self.log.write(json.dumps({**ctx, "action": a,
                                           "plan": [self.follower.plan.chosen, self.follower.pos - 1]}) + "\n")
                if self.pause > 0 and ctx.get("screen") in self.pause_screens:
                    time.sleep(self.pause)
                return a
            obs = env.obs()[None]
            tok, tokf = env.cards()[:2]
            mask = mask_arr[None]
            o = torch.from_numpy(obs).to(self.dev)
            logits, value = self.net(o, torch.from_numpy(tok[None]).to(self.dev), torch.from_numpy(tokf[None]).to(self.dev),
                                     torch.from_numpy(mask).to(self.dev), o[:, BATTLE_SCREEN] > 0.5)
            lg = logits[0].float().masked_fill(~torch.from_numpy(mask[0]).to(self.dev), -1e9)
            p = torch.softmax(lg, -1)
            a = int(lg.argmax()) if self.greedy else int(torch.distributions.Categorical(probs=p).sample())
            top = torch.topk(p, min(3, int(mask.sum()))).indices.tolist()
            entry = {**ctx, "action": a, "top": [[i, round(float(p[i]), 3)] for i in top],
                     "value": round(float(value.reshape(-1)[0]), 3)}
            if self.follower.plan is not None:
                entry["plan_aborted"] = self.follower.abort_reason
            self.log.write(json.dumps(entry) + "\n")
        except Exception as e:
            legal = np.flatnonzero(mask_arr)
            a = int(legal[0]) if len(legal) else 80
            self.log.write(json.dumps({**ctx, "action": a, "fallback_err": str(e)}) + "\n")
            print(f"[warn] fallback action {a} due to obs error: {e}", flush=True)
        if self.pause > 0 and ctx.get("screen") in self.pause_screens:
            time.sleep(self.pause)   # let a human see the choice on screen before the pick is sent
        return a

    @torch.no_grad()
    def score_match_cards(self, env, n_cards: int) -> list[float]:
        """Live draft_head scoring for Match and Keep! revealed cards: logit(card_k) - logit(SKIP)."""
        import sts_env
        obs = env.obs()[None]
        tok, tokf = env.cards()[:2]
        mask = env.mask().astype(bool)[None]
        o = torch.from_numpy(obs).to(self.dev)
        logits, _ = self.net(o, torch.from_numpy(tok[None]).to(self.dev), torch.from_numpy(tokf[None]).to(self.dev),
                             torch.from_numpy(mask).to(self.dev), torch.zeros((1,), dtype=torch.bool, device=self.dev))
        lg = logits[0].float()
        L = sts_env.ACTION_LAYOUT
        skip_l = float(lg[L["rw_skip"]].item())
        return [float(lg[L["rw_card"] + k].item()) - skip_l for k in range(int(n_cards))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--asc", type=int, default=17)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", default="", help="seed text as the game shows it (default: random)")
    ap.add_argument("--port", default="8765")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_floor", type=int, default=0)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds to wait before picking on --pause_screens")
    ap.add_argument("--pause_screens", default="CARD_REWARD,GRID,BOSS_REWARD",
                    help="game screens (comma list) where the pick waits --pause seconds")
    ap.add_argument("--multi_pick", type=int, default=-1, help="Gambling Chip / Purity / Elixir: 1 one-at-a-time, 0 always pick none, -1 auto from checkpoint")
    ap.add_argument("--k_at", type=int, default=-1,
                    help="k@N: 1 greedy + (N-1) sampled same-seed rollouts, replay a winning route (-1 = shared settings, default 8)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    net, st = load_policy(a.ckpt, dev)
    import sts_env
    assert sts_env.HAS_LIVE, "sts_env was built without the live bridge: run scripts\\build_live.bat"
    char_name = (st.get("character") or st["config"]["env"].get("character", "ironclad")).upper()
    multi_pick = bool(st["config"]["env"].get("multi_pick", False)) if a.multi_pick < 0 else bool(a.multi_pick)
    k_at = clamp_k_at(a.k_at) if a.k_at > 0 else get_k_at(DEFAULT_K_AT)
    print(f"policy {a.ckpt} ({st['global_step'] / 1e6:.1f}M steps) on {dev}", flush=True)
    out = os.path.join(ROOT, "runs", "live")
    os.makedirs(out, exist_ok=True)
    for g in range(a.games):
        seed = sts_env.seed_from_text(a.seed.upper()) if a.seed else secrets.randbits(63)
        text = sts_env.seed_text(seed)
        env = sts_env.Env()
        env.multi_pick = multi_pick
        resume_now = a.resume and g == 0
        plan = None
        if (not resume_now) and k_at > 1:
            print(f"k@{k_at} 推演中：同种子 {text}，1 路贪心 + {k_at - 1} 路采样...", flush=True)
            plan = plan_run(net, dev, seed, a.asc, k=k_at, multi_pick=multi_pick, verbose=True)
            print(f"  k@{k_at} {'采用路线 #' + str(plan.chosen) if plan.has_route else '没有通关路线（按在线策略打）'}", flush=True)
        pol = Policy(net, dev, os.path.join(out, f"policy-{text}.jsonl"), greedy=not a.sample, pause=a.pause,
                     pause_screens=[x for x in a.pause_screens.split(",") if x], plan=plan)
        t = time.time()
        res = sts_env.live_run(a.port, env, pol, seed, a.asc, char_name, os.path.join(out, f"live-{text}.jsonl"),
                               resume_now, a.max_floor)
        print(f"game {g + 1}: {text} A{a.asc} -> {res['status']} victory={res['victory']} floor {res['floor']} "
              f"decisions {res['decisions']} fallbacks {res['fallbacks']} {time.time() - t:.0f}s {res['message']}",
              flush=True)
        if res["status"] not in ("finished",):
            break


if __name__ == "__main__":
    sys.exit(main())
