"""Optimizers: fused Adam, or Muon (hidden 2-D weights) + fused Adam (everything else).

Muon (Keller Jordan 2024): SGD-momentum whose update is orthogonalised with a Newton-Schulz iteration.
Update scale follows Moonlight (Liu et al. 2025): 0.2 * sqrt(max(rows, cols)), which makes the update RMS
match AdamW's, so Muon's lr lives on the same scale as Adam's.

Muon is used only for hidden matrices (Transformer attention / feed-forward, trunk and head hidden layers).
Embeddings, the wide input layers (obs MLP first layer, monster / card-feature projections), output heads,
biases and norms stay on Adam (the standard Muon recipe).
"""
from __future__ import annotations

import torch

# names (prefix match on the module path) that never use Muon
MUON_EXCLUDE = ("obs_mlp.0.", "mon_proj.0.", "tokf.", "attr_proj.", "upg_proj.", "sel_task_proj.", "cand_h.", "cand_card.", "cand_fx_ext.", "cand_unlock.", "map_mlp.", "draft_mlp.", "draft_card_proj.", "draft_rel.", "draft_boss.", "draft_ext.", "neow_mlp.", "neow_boss.", "shop_mlp.", "shop_card_proj.", "shop_rel.", "shop_pot.", "shop_owned_rel.", "shop_h.", "event_id.", "event_rel.", "event_pot.", "event_owned_rel.", "event_h.", "event_mlp.", "base_head.", "pot_tgt.",
                "v_combat.2.", "v_macro.2.", "aux.2.",
                "u_gx.", "u_attr.", "u_pot.", "u_cand.", "u_map.", "u_neow.", "u_orel.", "u_opot.", "act_mlp.3.")   # v3: feature inputs + scorer output   # output layers (HL-Gauss value bins, aux) stay on Adam


@torch.no_grad()
def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalise a matrix or a batch [k, m, n] of same-shaped matrices (each normalised on its own)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X.div_(X.norm(dim=(-2, -1), keepdim=True).add_(1e-7))
    if X.dim() == 3:
        for _ in range(steps):
            A = torch.bmm(X, X.mT)
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, B, X, beta=a)
    else:
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if tr:
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Same-shaped matrices are stacked and orthogonalised together (one batched matmul chain per
    shape instead of one per matrix): ~25 matrices -> ~6 shape groups, far fewer tiny kernels."""

    def __init__(self, params, lr=6e-4, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))
        self._group_cache = None
        # per-parameter update multipliers {id(param): scale} (ppo.block_boost: grown blocks learn faster)
        self.p_scale: dict = {}

    def _scaled(self, p_list, us):
        if self.p_scale:
            sc = [self.p_scale.get(id(p), 1.0) for p in p_list]
            if any(x != 1.0 for x in sc):
                return [u * x if x != 1.0 else u for u, x in zip(us, sc)]
        return us

    def _build_cache(self):
        cache = []
        for g_ in self.param_groups:
            ps = list(g_["params"])
            by_shape: dict = {}
            for idx, p in enumerate(ps):
                by_shape.setdefault(tuple(p.shape), []).append(idx)
            s_groups = [(shape, idxs, [ps[i] for i in idxs], 0.2 * max(shape) ** 0.5)
                        for shape, idxs in by_shape.items()]
            cache.append((ps, s_groups))
        self._group_cache = cache

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        if self._group_cache is None or len(self._group_cache) != len(self.param_groups):
            self._build_cache()
        for g_, (all_ps, s_groups) in zip(self.param_groups, self._group_cache):
            lr, mom = g_["lr"], g_["momentum"]
            if all(p.grad is not None for p in all_ps):
                ps = all_ps
                use_cached = True
            else:
                ps = [p for p in all_ps if p.grad is not None]
                if not ps:
                    continue
                use_cached = False
            for p in ps:
                if "buf" not in self.state[p]:
                    self.state[p]["buf"] = torch.zeros_like(p.grad)
            grads = [p.grad for p in ps]
            bufs = [self.state[p]["buf"] for p in ps]
            torch._foreach_mul_(bufs, mom)
            torch._foreach_add_(bufs, grads)
            upd = torch._foreach_add(grads, bufs, alpha=mom) if g_["nesterov"] else bufs
            if g_["weight_decay"]:
                torch._foreach_mul_(ps, 1 - lr * g_["weight_decay"])
            ns_steps = g_["ns_steps"]
            if use_cached:
                for _, idxs, p_list, rms in s_groups:
                    o = newton_schulz5(torch.stack([upd[i] for i in idxs]), ns_steps)
                    torch._foreach_add_(p_list, self._scaled(p_list, list(o.unbind(0))), alpha=-lr * rms)
            else:
                groups: dict = {}
                for p, u in zip(ps, upd):
                    groups.setdefault(tuple(p.shape), []).append((p, u))
                for shape, items in groups.items():
                    o = newton_schulz5(torch.stack([u for _, u in items]), ns_steps)
                    scale = -lr * 0.2 * max(shape) ** 0.5
                    pl = [p for p, _ in items]
                    torch._foreach_add_(pl, self._scaled(pl, list(o.unbind(0))), alpha=scale)
        return loss


def is_muon_param(name: str, p: torch.Tensor) -> bool:
    if p.ndim != 2 or "emb" in name or "mon_slot" in name:
        return False
    if any(name.startswith(x) for x in MUON_EXCLUDE) or ".attn_gate." in name or ".attn_head_gate." in name:   # gated attention -> Adam
        return False
    return min(p.shape) >= 32 and max(p.shape) <= 4096


def build_optimizers(net: torch.nn.Module, pc: dict, dev: torch.device):
    """Returns a list of optimizers. Every param group carries 'base_lr' (lr before warm-up / KL scaling)."""
    fused = dev.type == "cuda"
    kind = str(pc.get("optimizer", "adam")).lower()
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    # loop block params (model.loop_n): always their own Adam, appended last so the other optimizers keep
    # their parameter order (their saved state still loads when only the loop block is new)
    loop = [p for n, p in named if n.startswith("loop_")]
    named = [(n, p) for n, p in named if not n.startswith("loop_")]
    warp = [p for n, p in named if n.startswith("time_warp.")]
    named = [(n, p) for n, p in named if not n.startswith("time_warp.")]
    dmgf = [p for n, p in named if n.startswith(("next_dmg_head.", "cand_dmg_head."))]
    named = [(n, p) for n, p in named if not n.startswith(("next_dmg_head.", "cand_dmg_head."))]
    stext = [p for n, p in named if n.startswith(("next_div_head.", "cand_stance_ext."))]
    named = [(n, p) for n, p in named if not n.startswith(("next_div_head.", "cand_stance_ext."))]
    thrh = [p for n, p in named if n.startswith(("next_threat_head.", "cand_threat_head."))]
    named = [(n, p) for n, p in named if not n.startswith(("next_threat_head.", "cand_threat_head."))]
    tehh = [p for n, p in named if n.startswith("te_haste_head.")]
    named = [(n, p) for n, p in named if not n.startswith("te_haste_head.")]
    cext = [p for n, p in named if n.startswith("cand_combat_ext.")]
    named = [(n, p) for n, p in named if not n.startswith("cand_combat_ext.")]
    cpot = [p for n, p in named if n.startswith("cand_potion.")]
    named = [(n, p) for n, p in named if not n.startswith("cand_potion.")]
    hgate = [p for n, p in named if ".attn_head_gate." in n]
    named = [(n, p) for n, p in named if ".attn_head_gate." not in n]
    gblks = tuple(getattr(net, "grown_blocks", ()))
    gprefs = tuple(f"blocks.{i}." for i in gblks)
    grown = [(n, p) for n, p in named if gprefs and n.startswith(gprefs)]
    named = [(n, p) for n, p in named if not (gprefs and n.startswith(gprefs))]
    mod_tags = (".ln2_global.", ".ff_global.", ".ln2_monster.", ".ff_monster.")
    mod_ffn = [(n, p) for n, p in named if any(t in n for t in mod_tags)]
    named = [(n, p) for n, p in named if not any(t in n for t in mod_tags)]
    blora = [p for n, p in named if n.startswith("boss_lora_")]
    named = [(n, p) for n, p in named if not n.startswith("boss_lora_")]
    cmbh = [p for n, p in named if n.startswith(("combo_active_head.", "cand_combo."))]
    named = [(n, p) for n, p in named if not n.startswith(("combo_active_head.", "cand_combo."))]
    if kind == "muon":
        mu = [p for n, p in named if is_muon_param(n, p)]
        ad = [p for n, p in named if not is_muon_param(n, p)]
        opts = [torch.optim.Adam(ad, lr=pc["lr"], eps=1e-5, fused=fused),
                Muon(mu, lr=pc.get("muon_lr", 2 * pc["lr"]), momentum=pc.get("muon_momentum", 0.95))]
    else:
        opts = [torch.optim.Adam([p for _, p in named], lr=pc["lr"], eps=1e-5, fused=fused)]
    if loop:
        opts.append(torch.optim.Adam(loop, lr=pc.get("loop_lr", pc["lr"]), eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["loop"] = True
    if warp:
        opts.append(torch.optim.Adam(warp, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["time_warp"] = True
    if dmgf:
        opts.append(torch.optim.Adam(dmgf, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["dmg_features"] = True
    if stext:
        opts.append(torch.optim.Adam(stext, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["stance_ext"] = True
    if thrh:
        opts.append(torch.optim.Adam(thrh, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["threat_head"] = True
    if tehh:
        opts.append(torch.optim.Adam(tehh, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["te_haste"] = True
    if cext:
        opts.append(torch.optim.Adam(cext, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["combat_ext"] = True
    if cpot:
        opts.append(torch.optim.Adam(cpot, lr=pc["lr"], eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["cand_potion"] = True
    if grown:
        glr = float(pc.get("grown_lr_mult", 1.0))
        if kind == "muon":
            gmu = [p for n, p in grown if is_muon_param(n, p)]
            gad = [p for n, p in grown if not is_muon_param(n, p)]
            opts.append(torch.optim.Adam(gad, lr=pc["lr"] * glr, eps=1e-5, fused=fused))
            opts[-1].param_groups[0]["grown"] = True
            opts.append(Muon(gmu, lr=pc.get("muon_lr", 2 * pc["lr"]) * glr, momentum=pc.get("muon_momentum", 0.95)))
            opts[-1].param_groups[0]["grown"] = True
        else:
            opts.append(torch.optim.Adam([p for _, p in grown], lr=pc["lr"] * glr, eps=1e-5, fused=fused))
            opts[-1].param_groups[0]["grown"] = True
    if mod_ffn:
        if kind == "muon":
            mmu = [p for n, p in mod_ffn if is_muon_param(n, p)]
            mad = [p for n, p in mod_ffn if not is_muon_param(n, p)]
            opts.append(torch.optim.Adam(mad, lr=pc["lr"], eps=1e-5, fused=fused))
            opts[-1].param_groups[0]["last_mod_ffn"] = True
            opts.append(Muon(mmu, lr=pc.get("muon_lr", 2 * pc["lr"]), momentum=pc.get("muon_momentum", 0.95)))
            opts[-1].param_groups[0]["last_mod_ffn"] = True
        else:
            opts.append(torch.optim.Adam([p for _, p in mod_ffn], lr=pc["lr"], eps=1e-5, fused=fused))
            opts[-1].param_groups[0]["last_mod_ffn"] = True
    if blora:
        opts.append(torch.optim.Adam(blora, lr=pc.get("boss_lora_lr", pc["lr"] * pc.get("boss_lora_lr_mult", 1.0)), eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["boss_lora"] = True
    if cmbh:
        opts.append(torch.optim.Adam(cmbh, lr=pc["lr"] * pc.get("combo_head_lr_mult", 1.0), eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["combo_head"] = True
    if hgate:
        opts.append(torch.optim.Adam(hgate, lr=pc["lr"] * pc.get("attn_head_gate_lr_mult", 2.0), eps=1e-5, fused=fused))
        opts[-1].param_groups[0]["attn_head_gate"] = True
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


def muon_summary(net: torch.nn.Module) -> str:
    n_mu = sum(p.numel() for n, p in net.named_parameters() if is_muon_param(n, p) and not n.startswith("loop_"))
    n_all = sum(p.numel() for p in net.parameters())
    return f"Muon {n_mu/1e6:.2f}M / Adam {(n_all-n_mu)/1e6:.2f}M params"
