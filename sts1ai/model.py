"""Policy/value network (AlphaDefect-style, scaled down for an RTX 4060).

Inputs per decision:
  obs  [B, OBS]          flat float features (screen, run stats, relics, potions, map, monsters, ...)
  tok  [B, L, 3] int     card tokens: (card id*2+upgraded, group, slot); token 0 = padding
  tokf [B, L, 4] float   per-card features
  mask [B, A] bool       legal actions

Network:
  global token  = MLP(obs)
  card tokens   = id_emb + group_emb + slot_emb + Linear(tokf)
  [global, cards] -> Transformer encoder (pre-LN) -> ctx
  logits[a]     = base_head(ctx_global)[a] + pointer term for actions that refer to a card
                  (play hand card h on target t, select card k, take reward card, buy shop card)
  value         = separate heads for combat / out-of-combat decisions (AlphaDefect DR #67)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import sts1ai.env as E

L = E.LAYOUT
G = None  # filled below


def _groups():
    import sts_env
    return dict(sts_env.CARD_GROUPS)


G = _groups()
MAX_SLOT = 128


def build_action_links():
    """For every action index: (group, slot, kind, sub) the action points to, or group=-1.
    kind: 0 play card (sub = target), 1 select, 2 reward card, 3 shop card."""
    A = E.NUM_ACTIONS
    group = torch.full((A,), -1, dtype=torch.long)
    slot = torch.zeros(A, dtype=torch.long)
    kind = torch.zeros(A, dtype=torch.long)
    sub = torch.zeros(A, dtype=torch.long)
    for h in range(10):
        for t in range(5):
            a = L["card"] + h * 5 + t
            group[a], slot[a], kind[a], sub[a] = G["hand"], h, 0, t
    for k in range(L["n_select"]):
        a = L["select"] + k
        group[a], slot[a], kind[a] = G["select"], k, 1
    for r in range(5):
        for x in range(4):
            a = L["rw_card"] + r * 4 + x
            group[a], slot[a], kind[a] = G["reward"], r * 4 + x, 2
    for i in range(7):
        a = L["shop_card"] + i
        group[a], slot[a], kind[a] = G["shop"], i, 3
    return group, slot, kind, sub


class DualBossLoRA(nn.Module):
    """Two mutually exclusive zero-init LoRA adapters: Time Eater (m_te) and all other Bosses (m_ob).
    Exact 0 output & 0 gradient on all non-matching samples; branchless & torch.compile friendly."""
    def __init__(self, in_dim: int, out_dim: int, rank: int = 16):
        super().__init__()
        self.te_a = nn.Linear(in_dim, rank, bias=False)
        self.te_b = nn.Linear(rank, out_dim, bias=False)
        self.boss_a = nn.Linear(in_dim, rank, bias=False)
        self.boss_b = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.te_b.weight)
        nn.init.zeros_(self.boss_b.weight)

    def forward(self, x, m_te, m_ob):
        vs = (x.shape[0],) + (1,) * (x.ndim - 1)
        mt = m_te.to(x.dtype).view(vs)
        mo = m_ob.to(x.dtype).view(vs)
        return mt * self.te_b(self.te_a(x)) + mo * self.boss_b(self.boss_a(x))


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.attn_gate = None      # PolicyNetV2(attn_gate=True) sets an nn.Linear(d, d) here (zero-init)
        self.attn_head_gate = None # PolicyNetV2(attn_head_gate=True) sets pre-W_O nn.Linear(d, heads) (zero-init)
        # Optional modality-specific FFN (enabled on the final block by last_block_modality_ffn=True):
        # self.ln2 / self.ff remain the card branch; global (slot 0) and monster (slots 1..5) get dedicated clones.
        self.ln2_global = None
        self.ff_global = None
        self.ln2_monster = None
        self.ff_monster = None

    def enable_modality_ffn(self):
        d = self.ln2.normalized_shape[0]
        ff = self.ff[0].out_features
        self.ln2_global = nn.LayerNorm(d)
        self.ff_global = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln2_monster = nn.LayerNorm(d)
        self.ff_monster = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def attn_step(self, x, pad):
        h = self.ln1(x)
        B, L, D = h.shape
        nh = self.attn.num_heads
        hd = D // nh
        q, k, v = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias).chunk(3, dim=-1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
        if self.attn_head_gate is not None:
            # Pre-W_O headwise G1 gate (Qwen NeurIPS 2025): 2*sigmoid(W h + b) in (0, 2); W=b=0 -> exact 1.0 (KL=0)
            a = a * (2.0 * torch.sigmoid(self.attn_head_gate(h)).transpose(1, 2).unsqueeze(-1))
        a = F.linear(a.transpose(1, 2).contiguous().view(B, L, D), self.attn.out_proj.weight, self.attn.out_proj.bias)
        if self.attn_gate is not None:
            # gated attention output (2026-12-07): each token scales each channel of what it read, 2*sigmoid(W h + b)
            # in (0, 2); W = b = 0 gives exactly 1 -> bit-identical on load. Applied after out_proj (nn.MultiheadAttention
            # fuses it) so the old weights stay untouched.
            a = a * (2.0 * torch.sigmoid(self.attn_gate(h)))
        return x + a

    def ff_step(self, x):
        if self.ff_global is None:
            return x + self.ff(self.ln2(x))
        dg = self.ff_global(self.ln2_global(x[:, :1]))
        dm = self.ff_monster(self.ln2_monster(x[:, 1:6]))
        dc = self.ff(self.ln2(x[:, 6:]))
        return x + torch.cat([dg, dm, dc], dim=1)

    def forward(self, x, pad):
        return self.ff_step(self.attn_step(x, pad))


class PolicyNet(nn.Module):
    def __init__(self, d=192, layers=3, heads=4, ff=512, obs_hidden=512):
        super().__init__()
        self.d = d
        self.obs_mlp = nn.Sequential(
            nn.Linear(E.OBS_SIZE, obs_hidden), nn.GELU(),
            nn.Linear(obs_hidden, obs_hidden), nn.GELU(),
            nn.Linear(obs_hidden, d),
        )
        self.card_emb = nn.Embedding(E.CARD_VOCAB, d, padding_idx=0)
        self.group_emb = nn.Embedding(E.N_GROUPS, d)
        self.slot_emb = nn.Embedding(MAX_SLOT, d)
        self.tokf = nn.Linear(E.TOKEN_FLT, d)
        # content prior: static card attributes (type, rarity, cost, keywords, damage, block, ...)
        import sts_env
        attr = torch.from_numpy(sts_env.card_attributes()).float()
        self.register_buffer("card_attr", attr, persistent=False)
        self.attr_proj = nn.Linear(attr.shape[1], d)
        nn.init.zeros_(self.attr_proj.weight)
        nn.init.zeros_(self.attr_proj.bias)
        widths = [ff] * layers if isinstance(ff, int) else list(ff)
        if len(widths) != layers or any(type(w) is not int or w <= 0 for w in widths):
            raise ValueError("ff must be a positive integer or one positive width per layer")
        self.blocks = nn.ModuleList([Block(d, heads, width) for width in widths])
        self.ln_f = nn.LayerNorm(d)

        self.trunk = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
        self.base_head = nn.Linear(512, E.NUM_ACTIONS)
        # pointer heads: card ctx (+ global) -> score per (kind, sub)
        self.ptr = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 4 * 5))
        self.v_combat = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))
        self.v_macro = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))

        g, s, k, sub = build_action_links()
        self.register_buffer("a_group", g, persistent=False)
        self.register_buffer("a_slot", s, persistent=False)
        self.register_buffer("a_ptr_idx", k * 5 + sub, persistent=False)
        nn.init.zeros_(self.ptr[-1].weight)
        nn.init.zeros_(self.ptr[-1].bias)
        nn.init.zeros_(self.base_head.bias)
        self.base_head.weight.data.mul_(0.01)

    def forward(self, obs, tok, tokf, mask, in_battle, max_len: int | None = None, return_extra: bool = False):
        B = obs.shape[0]
        # trim padded tail of the token sequence for speed (caller can pass max_len to avoid GPU->CPU sync)
        valid = tok[..., 0] > 0
        if max_len is None:
            Lmax = int(valid.sum(1).max().item()) if valid.any() else 1
        else:
            Lmax = int(max_len)
        Lmax = max(Lmax, 1)
        tok, tokf, valid = tok[:, :Lmax], tokf[:, :Lmax], valid[:, :Lmax]
        ids = tok[..., 0].long()
        grp = tok[..., 1].long()
        slt = tok[..., 2].long().clamp(max=MAX_SLOT - 1)
        if not torch.is_autocast_enabled(obs.device.type):
            obs, tokf = obs.float(), tokf.float()

        gtok = self.obs_mlp(obs).unsqueeze(1)                               # [B,1,d]
        attr_tbl = self.attr_proj(self.card_attr)                           # [V,d]
        ctok = (self.card_emb(ids) + self.group_emb(grp) + self.slot_emb(slt) + self.tokf(tokf)
                + attr_tbl[ids])
        x = torch.cat([gtok, ctok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=obs.device), ~valid], 1)
        for blk in self.blocks:
            x = blk(x, pad)
        x = self.ln_f(x)
        gctx = x[:, 0]
        cctx = x[:, 1:]
        cmean = (cctx * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        h = self.trunk(torch.cat([gctx, cmean], -1))

        logits = self.base_head(h)

        # pointer term: locate, for each (group, slot), the token index
        with torch.no_grad():
            key = torch.where(valid, grp * MAX_SLOT + slt, -1)              # [B,L]
            lut = torch.full((B, E.N_GROUPS * MAX_SLOT), -1, dtype=torch.long, device=obs.device)
            pos = torch.arange(Lmax, device=obs.device).expand(B, Lmax)
            # draw-pile tokens share slot 0 -> scatter keeps one; irrelevant (no action points at draw pile)
            lut.scatter_(1, key.clamp(min=0), torch.where(valid, pos, -1))
            linked = self.a_group >= 0
            akey = self.a_group.clamp(min=0) * MAX_SLOT + self.a_slot       # [A]
            tpos = lut[:, akey]                                             # [B,A]
            has = (tpos >= 0) & linked.unsqueeze(0)
        ptr_all = self.ptr(torch.cat([cctx, gctx.unsqueeze(1).expand(-1, Lmax, -1)], -1))  # [B,L,20]
        gathered = torch.gather(ptr_all, 1, tpos.clamp(min=0).unsqueeze(-1).expand(-1, -1, 20))  # [B,A,20]
        bonus = torch.gather(gathered, 2, self.a_ptr_idx.view(1, -1, 1).expand(B, -1, 1)).squeeze(-1)
        logits = logits + torch.where(has, bonus, torch.zeros_like(bonus))

        logits = logits.float().masked_fill(~mask, -1e9)
        vc = self.v_combat(h).squeeze(-1).float()
        vm = self.v_macro(h).squeeze(-1).float()
        value = torch.where(in_battle, vc, vm)
        return (logits, value, {}) if return_extra else (logits, value)


class PolicyNetV2(PolicyNet):
    """v2 (a20_v4): monsters are entity tokens, card plays are scored against their target.

    tokens = [global, monster x5, cards...] -> Transformer
    - each monster's 712 observation features (id, intent, next-move distribution, hp, statuses, ...)
      become one token, so cards and monsters attend to each other directly
    - card play (hand h -> target t): + MLP([ctx(card h), ctx(monster t)])
    - potion p -> target t: + Linear(ctx(monster t))[p]
    All new output layers start at zero, so a fresh v2 net scores like its v1-style parts alone.
    """

    def __init__(self, d=256, layers=4, heads=4, ff=1024, obs_hidden=512, mon_hidden=256,
                 value_bins=0, v_min=-2.0, v_max=8.0, aux_heads=0, obs_drop=(), upgrade_delta=False,
                 select_task_emb=False, select_neg_head=False, trunk_hidden=512, obs_skip=False, obs_skip_ptr=False,
                 rest_head=False, widen_init="zero", mon_halfdead=True, cand_card_ctx=False,
                 cand_fx_ext=False, pair_untgt_mmean=False, map_head=False, draft_head=False, draft_relics=False,
                 loop_n=0, loop_init="copy_last", loop_inject=True, loop_scope="all", attn_gate=False,
                 cand_unlock=False, neow_head=False, neow_replace=False, draft_replace=False, symmetric_rewards=False, gold_first=False, rw_card_ptr_scale=1.0, time_warp=False, dmg_features=False, stance_ext=False, threat_head=False, te_haste=False, combat_ext=False, cand_potion_ctx=False, depth_grow=None, grown_blocks=(), cand_width=64, cand_h_width=16, last_block_modality_ffn=False, boss_lora_rank=0, boss_lora_shared=False, boss_lora_disabled=False, combo_head=False, attn_head_gate=False, shop_head=False, event_head=False):
        if cand_width not in (64, 128):
            raise ValueError("cand_width must be 64 or 128")
        if cand_h_width not in (16, 32):
            raise ValueError("cand_h_width must be 16 or 32")
        self.depth_grow = depth_grow
        self.grown_blocks = tuple(int(x) for x in (grown_blocks or ()))
        self.symmetric_rewards = symmetric_rewards
        self.gold_first = bool(gold_first)
        self.rw_card_ptr_scale = float(rw_card_ptr_scale)
        super().__init__(d=d, layers=layers, heads=heads, ff=ff, obs_hidden=obs_hidden)
        # attn_gate (2026-12-07): input-dependent elementwise gate on every stack block's attention output (Gated
        # Attention, Qiu et al. 2025): lets a token decide how much of what it attended to it keeps (e.g. the 1-2
        # synergy cards out of a 35-card deck). Zero-init -> exactly 1 at load; Adam (optim.py), never Muon.
        self.attn_gate = bool(attn_gate)
        if self.attn_gate:
            for blk in self.blocks:
                blk.attn_gate = nn.Linear(d, d)
                nn.init.zeros_(blk.attn_gate.weight); nn.init.zeros_(blk.attn_gate.bias)
        self.attn_head_gate = bool(attn_head_gate)
        if self.attn_head_gate:
            for blk in self.blocks:
                blk.attn_head_gate = nn.Linear(d, heads)
                nn.init.zeros_(blk.attn_head_gate.weight); nn.init.zeros_(blk.attn_head_gate.bias)
        self.last_block_modality_ffn = bool(last_block_modality_ffn)
        if self.last_block_modality_ffn:
            self.blocks[-1].enable_modality_ffn()
        # loop block (2026-12-07, looped / recurrent-depth transformer upcycled onto a trained net): one extra
        # block applied loop_n times after the stack, weights shared across passes. Each pass r feeds the block
        # x + loop_emb[r] (+ loop_inj(x0) from pass 2: input injection, Retrofitted Recurrence) and writes its two
        # branches back through per-pass scalar gates (UpLoop): x += g[r,0] * attn, x += g[r,1] * ff. Gates and
        # loop_emb / loop_inj start at 0 -> the net is bit-identical at load; the block itself starts as a copy of
        # the last trained block (loop_init copy_last, done by checkpoint surgery). Loop params use their own
        # Adam (optim.py, ppo.loop_lr), never Muon.
        self.loop_n = int(loop_n)
        self.loop_init = str(loop_init)
        self.loop_inject = bool(loop_inject)
        # loop_scope (2026-12-07): "all" = every decision; "macro" = only out-of-combat decisions (card rewards, shop,
        # removes, boss relics, events, map). Combat samples skip the block entirely (= the net without a loop), so
        # the many combat samples no longer push the shared gates back to 0 (loop_1704M: gates collapsed, KL 2e-4),
        # and the cost is only paid on the few macro samples where deck building may need multi-hop attention.
        self.loop_scope = str(loop_scope)
        assert self.loop_scope in ("all", "macro"), loop_scope
        if self.loop_n > 0:
            self.loop_blk = Block(d, heads, self.blocks[-1].ff[0].out_features)
            self.loop_gate = nn.Parameter(torch.zeros(self.loop_n, 2))
            self.loop_emb = nn.Parameter(torch.zeros(self.loop_n, d))
            if self.loop_inject and self.loop_n > 1:
                self.loop_inj = nn.Linear(d, d, bias=False)
                nn.init.zeros_(self.loop_inj.weight)
        # how checkpoint surgery fills widened hidden layers: "zero" (new neurons random in, zero out) or
        # "net2net" (new neurons copy an old neuron's in-weights + small noise, the pair splits its out-weights)
        self.widen_init = str(widen_init)
        # trunk width (2026-12-06): the trunk output h feeds base_head, both value heads, aux and cand_h
        Th = self.trunk_hidden = int(trunk_hidden)
        if Th != 512:
            self.base_head = nn.Linear(Th, E.NUM_ACTIONS)
            nn.init.zeros_(self.base_head.bias)
            self.base_head.weight.data.mul_(0.01)
            self.v_combat = nn.Sequential(nn.Linear(Th, 256), nn.GELU(), nn.Linear(256, 1))
            self.v_macro = nn.Sequential(nn.Linear(Th, 256), nn.GELU(), nn.Linear(256, 1))
        # upgrade delta (2026-12-05): every not-yet-upgraded card token also gets what its upgrade changes
        # (attribute row of id*2+1 minus row id*2: cost, exhaust, damage, block, hits, ...), so campfire smith vs
        # rest, Armaments and card rewards can weigh the upgrade. Upgraded / unupgradable rows are 0. Zero-init
        # projection: an older checkpoint gives bit-identical outputs, can be added mid-run.
        self.upgrade_delta = bool(upgrade_delta)
        if self.upgrade_delta:
            a_ = self.card_attr
            assert a_.shape[0] % 2 == 0
            delta = torch.zeros_like(a_)
            delta[0::2] = a_[1::2] - a_[0::2]
            self.register_buffer("upg_delta", delta, persistent=False)
            self.upg_proj = nn.Linear(a_.shape[1], d)
            nn.init.zeros_(self.upg_proj.weight)
            nn.init.zeros_(self.upg_proj.bias)
        # slim global MLP (v6): observation blocks that already have their own branch (monsters -> monster
        # tokens, action_effects -> candidate head) are left out of obs_mlp instead of being read twice
        # (monsters alone were 3560 of 9341 inputs, i.e. most of the 4.8M-weight first layer)
        import sts_env as _se
        self.obs_drop = tuple(obs_drop or ())
        if self.obs_drop:
            from sts1ai.surgery import slim_layout
            full = [tuple(x) for x in _se.obs_layout()]
            keep = [i for n, st, ln in full if n not in self.obs_drop for i in range(st, st + ln)]
            self.register_buffer("obs_keep", torch.tensor(keep, dtype=torch.long), persistent=False)
            self.obs_in_layout = slim_layout(full, self.obs_drop)
            self.obs_mlp[0] = nn.Linear(len(keep), self.obs_mlp[0].out_features)
        # HL-Gauss distributional value (Farebrother et al. 2024 "Stop Regressing"): each value head outputs
        # logits over value_bins fixed bins in [v_min, v_max]; value = expectation; trained with cross-entropy
        # against a Gaussian-smeared target. value_bins = 0 keeps the scalar heads.
        self.value_bins = int(value_bins)
        if self.value_bins > 0:
            self.v_combat = nn.Sequential(nn.Linear(Th, 256), nn.GELU(), nn.Linear(256, self.value_bins))
            self.v_macro = nn.Sequential(nn.Linear(Th, 256), nn.GELU(), nn.Linear(256, self.value_bins))
            edges = torch.linspace(float(v_min), float(v_max), self.value_bins + 1)
            self.register_buffer("v_edges", edges, persistent=False)
            self.register_buffer("v_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)
            self.v_sigma = 0.75 * float(edges[1] - edges[0])
            # start as a broad bump around 0 (a uniform start would predict the range midpoint, +3, everywhere);
            # -c^2/8 keeps the far bins reachable (logit -6 at +7, not -24: no cross-entropy spike when an
            # unusually good run shows up early)
            c = (edges[:-1] + edges[1:]) / 2
            for head in (self.v_combat, self.v_macro):
                head[-1].weight.data.mul_(0.01)
                head[-1].bias.data.copy_(-(c ** 2) / 8.0)
        # auxiliary heads (spirenet): predict the remaining sums of the aux reward channels (win, floors, hp)
        self.aux_heads = int(aux_heads)
        if self.aux_heads > 0:
            self.aux = nn.Sequential(nn.Linear(Th, 128), nn.GELU(), nn.Linear(128, self.aux_heads))
        import sts_env
        lay = {n: (st, ln) for n, st, ln in sts_env.obs_layout()}
        self.mon_start, mon_len = lay["monsters"]
        self.mon_stride = mon_len // 5
        # per-monster feature layout (sts_env.cpp writeBattle): has, targetable, id[66], move0[197], move1[197],
        # hp/maxHp/ratio/block, attacking/dmg/hits/total, halfDead, escapeNext, statuses[42], next-move[197], known
        assert self.mon_stride == 712, self.mon_stride
        # Time Eater is a solo encounter. Read only the public monster slot.
        self.time_warp = None
        if time_warp:
            self.time_warp = nn.Linear(13, cand_width + 1, bias=False)
            nn.init.zeros_(self.time_warp.weight)
        self.mon_halfdead_off = 2 + 66 + 2 * 197 + 8
        # half-dead monsters (Darkling waiting to revive, Awakened One between forms) take part in attention
        # (they are on screen with an intent) but are never targets. False = the old behaviour (masked out).
        self.mon_halfdead = bool(mon_halfdead)
        self.mon_proj = nn.Sequential(nn.Linear(self.mon_stride, mon_hidden), nn.GELU(), nn.Linear(mon_hidden, d))
        self.mon_slot = nn.Embedding(5, d)
        self.trunk = nn.Sequential(nn.Linear(3 * d, Th), nn.GELU(), nn.Linear(Th, Th), nn.GELU())
        # obs bypass (2026-12-06): the global observation reaches the Transformer only as one d-wide token
        # (gtok, 256), so everything macro (map, relics, economy, events) is squeezed through 256 dims. These
        # zero-init projections feed obs_mlp's last hidden layer (obs_hidden wide, before the squeeze) straight
        # into the trunk's first layer (obs_skip) and into the pointer hidden layer (obs_skip_ptr). gtok's path
        # is untouched, so a checkpoint loads bit-identically; the input is already non-zero, so the
        # projections get a full gradient from the first step.
        self.use_obs_skip, self.use_obs_skip_ptr = bool(obs_skip), bool(obs_skip_ptr)
        oh = self.obs_mlp[2].out_features
        if self.use_obs_skip:
            self.obs_skip = nn.Linear(oh, Th, bias=False)
            nn.init.zeros_(self.obs_skip.weight)
        if self.use_obs_skip_ptr:
            self.obs_skip_ptr = nn.Linear(oh, self.ptr[0].out_features, bias=False)
            nn.init.zeros_(self.obs_skip_ptr.weight)
        self.pair = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 1))
        self.pot_tgt = nn.Linear(2 * d, 5)
        for m in (self.pair[-1], self.pot_tgt):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.hand_key = G["hand"] * MAX_SLOT
        # select-task conditioning (2026-12-06):
        # - select_task_emb: per-task vector added directly into ptr_h (zero-init, 0 outside select screens -> bit-identical mid-run)
        # - select_neg_head: route negative selects (remove/transform/exhaust/gamble/recycle/discard/scry) to ptr's
        #   unused channel 6 (kind=1, sub=1) so positive and negative select tasks do not fight over channel 5
        self.select_task_emb = bool(select_task_emb)
        self.select_neg_head = bool(select_neg_head)
        self.cs_start = lay["card_select"][0]
        if "watcher" in lay:
            self.bt_sel_start, self.bt_sel_len = lay["watcher"][0] + 14, 28
            bt_neg = (5, 6, 9, 15, 21, 25)      # EXHAUST_ONE, EXHAUST_MANY, GAMBLE, RECYCLE, DISCARD, SCRY
        else:
            self.bt_sel_start, self.bt_sel_len = lay["battle"][0] + 1, 20
            bt_neg = (5, 6, 9, 15)              # EXHAUST_ONE, EXHAUST_MANY, GAMBLE, RECYCLE
        if self.select_task_emb:
            self.sel_task_proj = nn.Linear(9 + self.bt_sel_len, self.ptr[0].out_features, bias=False)
            nn.init.zeros_(self.sel_task_proj.weight)
        if self.select_neg_head:
            neg_idx = [self.cs_start + i for i in (1, 2, 4)] + [self.bt_sel_start + i for i in bt_neg]
            self.register_buffer("neg_obs_idx", torch.tensor(neg_idx, dtype=torch.long), persistent=False)
            self.register_buffer("a_is_select", self.a_group == G["select"], persistent=False)
        # candidate-action head (AlphaDefect candidate_features): each card/potion action is scored directly
        # from its own simulated consequences (previews + action_effects) instead of only through the
        # 9341-wide global MLP. Zero-initialised output -> loading an older checkpoint changes nothing.
        self.inc_start = lay["incoming"][0]
        self.pv_start, pv_len = lay["previews"]
        self.fx_start, fx_len = lay["action_effects"]
        self.n_cand = (pv_len - 3) // 2                      # 75 = card plays (50) + potion uses (25)
        self.n_fx_ext = fx_len // self.n_cand - 4            # 0 on older .pyd, 5 on extended action_effects
        assert fx_len == (4 + self.n_fx_ext) * self.n_cand and self.n_fx_ext >= 0 and L["card"] == 0 and L["potion"] == 50
        self.end_idx = L["end_turn"]
        n_feat, n_ctx, n_h = 10, 3, int(cand_h_width)
        # Watcher: stance features per action (stance_cand, 4 each) and the global stance plan (stance_global, 7)
        self.st_cand = lay.get("stance_cand")
        self.st_glob = lay.get("stance_global")
        if self.st_cand is not None:
            assert self.st_cand[1] == 4 * self.n_cand and self.st_glob[1] == 7
            n_feat += 4; n_ctx += 7
        self.orb_cand = lay.get("orb_cand")
        self.orb_glob = lay.get("orb_global")
        if self.orb_cand is not None:
            assert self.orb_cand[1] == 4 * self.n_cand and self.orb_glob[1] == 7
            n_feat += 4; n_ctx += 7
        self.cand_h = nn.Linear(Th, n_h)
        self.cand = nn.Sequential(nn.Linear(n_feat + n_ctx + n_h, cand_width), nn.GELU(), nn.Linear(cand_width, 1))
        self.cand_end = nn.Linear(n_ctx + n_h, 1)            # end turn scored from the same context
        for m in (self.cand[-1], self.cand_end):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # card context for the candidate head (2026-12-07): the candidate head saw only an action's simulated
        # numbers, so a 0-cost setup card (Rage, Double Tap...) looked like a blank card next to an attack that
        # deals damage now. Each hand card's Transformer context is projected into the head's hidden layer
        # (before the GELU) for its 5 play actions. Zero-init (Adam, not Muon) -> old checkpoints unchanged.
        self.cand_card_ctx = bool(cand_card_ctx)
        if self.cand_card_ctx:
            self.cand_card = nn.Linear(d, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_card.weight)
        # potion identity for the candidate head: actions 50..74 had zero card context, so scaling/utility potions
        # (Cultist, Strength, Dexterity, Duplication, Ancient, Ghost...) had no direct identity signal in cand.
        self.pot_seg = lay.get("potions")
        self.cand_potion_ctx = bool(cand_potion_ctx) and self.pot_seg is not None
        self.n_pot = (self.pot_seg[1] - 1) // 5 if self.pot_seg is not None else 0
        self.cand_potion = None
        if self.cand_potion_ctx:
            self.cand_potion = nn.Linear(self.n_pot, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_potion.weight)
        # extended action_effects projection (2026-12-07): is_victory, energy_delta, draw_delta, debuff_delta,
        # buff_delta -> added into cand's hidden layer before GELU (zero-init, Adam, not Muon -> bit-identical load)
        self.cand_fx_ext_on = bool(cand_fx_ext) and self.n_fx_ext > 0
        if self.cand_fx_ext_on:
            self.cand_fx_ext = nn.Linear(self.n_fx_ext, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_fx_ext.weight)
        self.next_dmg_seg = lay.get("next_turn_dmg")
        self.act_dmg_seg = lay.get("action_dmg_delta")
        self.dmg_features_on = bool(dmg_features) and self.next_dmg_seg is not None and self.act_dmg_seg is not None
        self.next_dmg_head = None
        self.cand_dmg_head = None
        if self.dmg_features_on:
            self.next_dmg_head = nn.Linear(3, self.cand[0].out_features + 1, bias=False)
            nn.init.zeros_(self.next_dmg_head.weight)
            self.cand_dmg_head = nn.Linear(2, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_dmg_head.weight)
        self.next_div_seg = lay.get("next_divinity")
        self.act_st_ext_seg = lay.get("action_stance_ext")
        self.stance_ext_on = bool(stance_ext) and self.next_div_seg is not None and self.act_st_ext_seg is not None
        self.next_div_head = None
        self.cand_stance_ext = None
        if self.stance_ext_on:
            self.next_div_head = nn.Linear(1, self.cand[0].out_features + 1, bias=False)
            nn.init.zeros_(self.next_div_head.weight)
            self.cand_stance_ext = nn.Linear(2, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_stance_ext.weight)
        self.next_thr_seg = lay.get("next_threat")
        self.act_thr_seg = lay.get("action_threat_delta")
        self.threat_head_on = bool(threat_head) and self.next_thr_seg is not None and self.act_thr_seg is not None
        self.next_threat_head = None
        self.cand_threat_head = None
        if self.threat_head_on:
            self.next_threat_head = nn.Linear(4, self.cand[0].out_features + 1, bias=False)
            nn.init.zeros_(self.next_threat_head.weight)
            self.cand_threat_head = nn.Linear(2, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_threat_head.weight)
        self.te_haste_seg = lay.get("te_haste")
        self.te_haste_on = bool(te_haste) and self.te_haste_seg is not None
        self.te_haste_head = None
        if self.te_haste_on:
            self.te_haste_head = nn.Linear(4, self.cand[0].out_features + 1, bias=False)
            nn.init.zeros_(self.te_haste_head.weight)
        self.act_cext_seg = lay.get("action_combat_ext")
        self.combat_ext_on = bool(combat_ext) and self.act_cext_seg is not None
        self.cand_combat_ext = None
        if self.combat_ext_on:
            self.cand_combat_ext = nn.Linear(3, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_combat_ext.weight)
        self.act_combo_seg = lay.get("action_combo")
        self.combo_head_on = bool(combo_head) and self.act_combo_seg is not None
        self.combo_active_head = None
        self.cand_combo = None
        if self.combo_head_on:
            assert self.act_combo_seg[1] == 1 + 4 * self.n_cand
            self.combo_active_head = nn.Linear(1, self.cand[0].out_features + 1, bias=False)
            nn.init.zeros_(self.combo_active_head.weight)
            self.cand_combo = nn.Linear(4, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_combo.weight)
        # energy unlock (2026-12-07): Offering / Bloodletting were kept in hand at end of turn ~25-30% of the time,
        # ~60% of those with 0 energy left and another hand card blocked only by energy (tmp/offering_diag.py).
        # The energy gain is in cand_fx_ext, but not what it buys. Per action: how many hand cards that are
        # unplayable now only for lack of energy it makes affordable, their total cost, and the energy after it.
        # Zero-init (Adam, not Muon) -> old checkpoints unchanged.
        self.cand_unlock_on = bool(cand_unlock) and self.n_fx_ext > 0
        if self.cand_unlock_on:
            # battle block: in-battle flag, select task one-hot (20), pickCount, room one-hot (10), energy / 3
            self.bt_energy = lay["battle"][0] + 1 + 20 + 1 + 10
            self.cand_unlock = nn.Linear(3, self.cand[0].out_features, bias=False)
            nn.init.zeros_(self.cand_unlock.weight)
        # untargeted cards in pair head (2026-12-07): untargeted cards play at slot t=0; previously pair masked
        # t=0 by mon_alive[0] and fed only mctx[0], zeroing untargeted cards whenever monster 0 died. Using mmean
        # fixes the discontinuity and gives AoE/Power/Skill cards the full encounter context (KL ~0.003 at load).
        self.boss_lora_rank = int(boss_lora_rank)
        self.boss_lora_shared = bool(boss_lora_shared)
        self.boss_lora_disabled = bool(boss_lora_disabled)
        self.bt_boss_room = lay["battle"][0] + 1 + 20 + 1 + 6   # Room::BOSS = 6 in battle room one-hot
        if self.boss_lora_rank > 0:
            r = self.boss_lora_rank
            self.boss_lora_b4g = DualBossLoRA(d, d, r)
            self.boss_lora_b4m = DualBossLoRA(d, d, r)
            self.boss_lora_b4c = DualBossLoRA(d, d, r)
            self.boss_lora_trunk = DualBossLoRA(Th, Th, r)
            self.boss_lora_cand = DualBossLoRA(n_feat + n_ctx + n_h, cand_width, r)
        self.pair_untgt_mmean = bool(pair_untgt_mmean)
        # campfire head (2026-12-06): on the rest-room screen, a small MLP over exact hp arithmetic (missing hp,
        # what a rest would heal, how much of it is wasted), act / floor / pre-boss flag and a 16-dim projection
        # of the trunk state adds a bonus to the 6 campfire options. The game's option index is the option type
        # (0 rest, 1 smith, 2 recall, 3 lift, 4 toke, 5 dig), so choice slot k always means the same option.
        # Zero-init output -> bit-identical on load; 0 outside the rest room.
        self.rest_head = bool(rest_head)
        if self.rest_head:
            self.rest_screen = lay["screen"][0] + 7            # ScreenState::REST_ROOM in the screen one-hot
            self.run_start = lay["run"][0]                     # hp/100, maxhp/100, hp frac, gold, floor/55, act x4
            self.rest_h = nn.Linear(Th, 16)
            self.rest_mlp = nn.Sequential(nn.Linear(11 + 16, 64), nn.GELU(), nn.Linear(64, 6))
            nn.init.zeros_(self.rest_mlp[-1].weight); nn.init.zeros_(self.rest_mlp[-1].bias)
        # map head (2026-12-07): the map pick (choice slot x = column of the next row) was scored only from the
        # global trunk state, so a column's own route info (1365-dim route summary squeezed through the 256-dim
        # macro token) and its interaction with gold were hard to use: shops were picked at the same rate with
        # <100 or 300+ gold although a forced shop is worth +1.4..+3.3 floors with >=100 gold (tmp/shop_cf.py).
        # Per next-row column: room one-hot, burning-elite flag, route summary (min/max shops, rests, events,
        # elites, monsters, treasures below it, rest-before-elite), gold x shop products; shared: run block
        # (hp, gold, floor, act, ascension, keys) + 16-dim trunk projection -> MLP -> bonus on choice slot x.
        # All public map info. Zero-init output -> bit-identical on load; 0 off the map screen.
        self.map_head = bool(map_head)
        if self.map_head:
            self.map_screen = lay["screen"][0] + 5             # ScreenState::MAP_SCREEN in the screen one-hot
            self.map_start, map_len = lay["map"]
            assert map_len == 9 + 105 * 10 + 105 * 3 + 105 + 105, "map block layout changed"
            self.route_start, route_len = lay["route_summary"]
            assert route_len == 105 * 13
            self.run_start = lay["run"][0]
            self.map_h = nn.Linear(Th, 16)
            self.map_mlp = nn.Sequential(nn.Linear(10 + 1 + 13 + 4 + 13 + 16, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.map_mlp[-1].weight); nn.init.zeros_(self.map_mlp[-1].bias)
        # draft head (2026-12-07): on the REWARDS screen, scores every card-reward option (slots 0..19) AND SKIP
        # through the same nonlinear MLP on the same scale (previously rw_card used ptr while rw_skip relied only
        # on linear base_head(h)). Inputs per option: projected Transformer card ctx (or learnable skip emb),
        # static card_attr + upg_delta, exact same-card copy count in deck, is_skip; shared: explicit deck stats
        # (size, type counts, cost histogram, upgrade frac, offered count), run block (hp/gold/floor/act/asc/keys),
        # and 16-dim trunk projection. Active ONLY when card rewards are legal and no free gold/relic is pending
        # (so SKIP bonus can never nudge skipping free gold/relics). Zero-init output -> bit-identical on load.
        self.draft_head = bool(draft_head)
        if self.draft_head:
            self.rw_screen = lay["screen"][0] + 2              # ScreenState::REWARDS in the screen one-hot
            self.rw_key = G["reward"] * MAX_SLOT
            self.run_start = lay["run"][0]
            a_dim = self.card_attr.shape[1]
            u_dim = a_dim if self.upgrade_delta else 0
            self.draft_card_proj = nn.Linear(d, 32)
            self.draft_skip_emb = nn.Parameter(torch.randn(1, 1, 32) * 0.02)
            self.draft_h = nn.Linear(Th, 16)
            in_dim = 32 + a_dim + u_dim + 2 + 1 + 14 + 13 + 16
            self.draft_mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.draft_mlp[-1].weight); nn.init.zeros_(self.draft_mlp[-1].bias)
        # draft_relics (2026-12-07): every owned relic (multi-hot -> 16-dim learned relic embedding sum), the act boss
        # (one-hot -> 8) and floors left to the act boss, fed straight into the draft head (relics such as Snecko Eye,
        # Runic Pyramid, Dead Branch, Velvet Choker change card values; before, relics only reached it through the
        # 16-dim trunk projection). Added to the draft MLP's hidden pre-activation through a zero-init projection, so
        # the outputs are unchanged on load and it can be switched on mid-run (draft_mlp keeps its shape).
        self.draft_relics = bool(draft_relics) and self.draft_head
        # draft_replace (2026-12-08, for a fresh run): on pure card-reward screens rw_card 0..19 and rw_skip are scored
        # ONLY by the draft head (base + pointer terms dropped there). In v9 the pointer head's static per-card prior
        # decided every pick (Bloodletting -4.2, Offering +3.5) while the draft head stayed near 0 (its inputs were
        # frozen by Adam eps): with replace the context-aware head is the only voice on that screen.
        self.draft_replace = bool(draft_replace) and self.draft_head
        if self.draft_relics:
            self.relic_start, self.n_relics = lay["relics"][0], lay["relics"][1]
            self.n_boss = lay["run"][1] - 13 - 5                 # run block: 13 stats, boss one-hot, deck size, 4 types
            self.draft_rel = nn.Linear(self.n_relics, 16, bias=False)
            self.draft_boss = nn.Linear(self.n_boss, 8, bias=False)
            # + relic count / 20: the embedding is a SUM (each relic adds its own effect whatever else is owned; a
            # mean would dilute Snecko Eye among 20 relics, a LayerNorm would erase presence), so the count goes in
            # as its own scalar to let the net separate 'how many' from 'which' (act 1: 1-3 relics, act 3: 15-20)
            self.draft_ext = nn.Linear(16 + 8 + 2, 64, bias=False)
            nn.init.zeros_(self.draft_ext.weight)
        self._init_neow(lay, Th, neow_head, neow_replace)
        self._init_shop(lay, Th, d, shop_head)
        self._init_event(lay, Th, event_head)

    def _init_neow(self, lay, Th, neow_head, neow_replace):
        # Neow head (2026-12-08): the 4 Neow options sat on generic choice slots 0..3 scored by base_head from the
        # trunk state; their (reward, drawback) one-hots are 108 of ~5.5k flat inputs and Neow is 1 step a run, so
        # the ironclad net took +max hp / Neow's Lament nearly always (never remove 2 / transform 2 / boss swap),
        # and on the watcher one trunk direction ran away (choice logits +-2e7, always option 4).
        # Per option: reward one-hot 20 + drawback one-hot 7 + slot one-hot 4; shared: run block (hp, gold, asc...),
        # act-1 boss (-> 8), elite / monster cells in map rows 0..7 (Lament = 3 one-hp fights: worth more with early
        # elites), and a 16-dim projection of the LayerNormed trunk state (LN: the watcher trunk output is ~8e5 on
        # Neow). Shared MLP -> bonus on choice slots 0..3. Zero-init output -> bit-identical on load.
        # neow_replace: on the Neow screen the 4 slots get ONLY this head (base/pointer terms dropped, no gradient
        # into them) -> unlocks the runaway watcher Neow pick (starts uniform). Not lossless; ironclad keeps additive.
        self.neow_head = bool(neow_head)
        self.neow_replace = bool(neow_replace) and self.neow_head
        if not self.neow_head:
            return
        self.neow_start, nl = lay["neow"]
        assert nl == 4 * 27, "neow block layout changed"
        ms, map_len = lay["map"]
        self.neow_rooms = ms + 9                               # 15x7x10 room one-hots
        self.run_start = lay["run"][0]
        self.n_boss = lay["run"][1] - 13 - 5
        self.neow_boss = nn.Linear(self.n_boss, 8, bias=False)
        self.neow_h = nn.Linear(Th, 16)
        self.neow_mlp = nn.Sequential(nn.Linear(27 + 4 + 13 + 8 + 16 + 16, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.neow_mlp[-1].weight); nn.init.zeros_(self.neow_mlp[-1].bias)

    def neow_logits(self, obs, h):
        """([B, 4] bonus on choice slots 0..3, [B] bool Neow-screen rows)."""
        o = obs.float()
        B = o.shape[0]
        nw = o[:, self.neow_start:self.neow_start + 108].view(B, 4, 27)
        on = nw.sum((1, 2)) > 0.5
        r = o[:, self.run_start:self.run_start + 13]
        boss = self.neow_boss(o[:, self.run_start + 13:self.run_start + 13 + self.n_boss])
        rooms = o[:, self.neow_rooms:self.neow_rooms + 1050].view(B, 15, 7, 10)[:, :8]   # rows 0..7 (floors 1..8)
        early = torch.cat([rooms[..., 3].sum(-1), rooms[..., 4].sum(-1)], -1) / 3.0     # elites, monsters per row
        hn = self.neow_h(F.layer_norm(h.float(), (h.shape[-1],)).to(h.dtype)).float()
        glob = torch.cat([r, boss, early, hn], -1).unsqueeze(1).expand(B, 4, -1)
        slot = torch.eye(4, device=o.device).unsqueeze(0).expand(B, 4, 4)
        x = torch.cat([nw, slot, glob], -1)
        return self.neow_mlp(x.to(h.dtype)).squeeze(-1).float() * on.float().unsqueeze(1), on

    def rest_logits(self, obs, h):
        """[B, 6] campfire-option bonus (0 off the rest-room screen)."""
        o = obs.float()
        r = o[:, self.run_start:self.run_start + 9]
        hp, mhp, floor = r[:, 0] * 100, (r[:, 1] * 100).clamp(min=1), r[:, 4] * 55
        miss = (mhp - hp).clamp(min=0) / mhp
        heal = torch.minimum(miss, torch.full_like(miss, 0.3))
        waste = 1 - heal / 0.3
        pre_boss = ((floor.round() % 17) == 15).float()      # campfire right before an act boss (15/32/49)
        f = torch.stack([r[:, 2], miss, heal / 0.3, waste, hp / 100, mhp / 100, r[:, 4], pre_boss], -1)
        x = torch.cat([f, r[:, 5:8], self.rest_h(h).float()], -1)  # acts 1-3 (act 4 has no campfire choice)
        on = (o[:, self.rest_screen] > 0.5).float().unsqueeze(1)
        return self.rest_mlp(x.to(h.dtype)).float() * on

    def map_logits(self, obs, h):
        """[B, 7] bonus on map choice slots 0..6 (next-row columns); 0 off the map screen / on the boss row."""
        o = obs.float()
        B = o.shape[0]
        ar = torch.arange(B, device=o.device)
        ms = self.map_start
        ny_f = (o[:, ms + 8] * 16).round()                    # (curMapNodeY + 1): the row the pick moves into
        on = ((o[:, self.map_screen] > 0.5) & (ny_f >= 0) & (ny_f <= 14)).float()
        ny = ny_f.clamp(0, 14).long()
        rooms = o[:, ms + 9:ms + 9 + 1050].view(B, 15, 7, 10)[ar, ny]                 # [B,7,10]
        burn = o[:, ms + 1479:ms + 1584].view(B, 15, 7)[ar, ny].unsqueeze(-1)        # [B,7,1]
        route = o[:, self.route_start:self.route_start + 1365].view(B, 15, 7, 13)[ar, ny]  # [B,7,13]
        r = o[:, self.run_start:self.run_start + 13]          # hp, maxhp, hp frac, gold/300, floor, act x4, asc, keys x3
        g = r[:, 3:4].unsqueeze(1)                            # [B,1,1]
        prod = torch.cat([g * rooms[..., 0:1], g * route[..., 0:1], g * route[..., 1:2],
                          r[:, 2:3].unsqueeze(1) * (rooms[..., 3:4] + burn)], -1)      # gold x shop, hp x elite
        glob = torch.cat([r, self.map_h(h).float()], -1).unsqueeze(1).expand(B, 7, 29)
        x = torch.cat([rooms, burn, route, prod, glob], -1)
        return self.map_mlp(x.to(h.dtype)).squeeze(-1).float() * on.unsqueeze(1)

    def _init_shop(self, lay, Th, d, shop_head):
        # Shop head: scores all 15 shop actions (7 cards, 3 relics, 3 potions, remove, leave) through one shared
        # nonlinear MLP on a common price/gold/context scale, bypassing the 256-dim global bottleneck for
        # offer_relics (546) and offer_potions (234). Zero-init output -> bit-identical on load.
        self.shop_head = bool(shop_head)
        if not self.shop_head:
            return
        self.shop_screen = lay["screen"][0] + 8            # ScreenState::SHOP_ROOM
        self.shop_key = G["shop"] * MAX_SLOT
        self.run_start = lay["run"][0]
        self.relic_start, self.n_relics = lay["relics"][0], lay["relics"][1]
        self.pot_start = lay["potions"][0]
        self.offer_rel_start = lay["offer_relics"][0]      # 3 * (181 + 1) = 546
        self.offer_pot_start = lay["offer_potions"][0]     # 5 * (44 + 1) + 9 = 234
        self.n_potions = (lay["potions"][1] - 1) // 5      # 44
        a_dim = self.card_attr.shape[1]
        self.shop_card_proj = nn.Linear(d, 32)
        self.shop_rel = nn.Linear(self.n_relics, 32, bias=False)
        self.shop_pot = nn.Linear(self.n_potions, 32, bias=False)
        self.shop_remove_emb = nn.Parameter(torch.randn(1, 1, 32) * 0.02)
        self.shop_leave_emb = nn.Parameter(torch.randn(1, 1, 32) * 0.02)
        self.shop_owned_rel = nn.Linear(self.n_relics, 16, bias=False)
        self.shop_h = nn.Linear(Th, 16)
        # per-opt: ctx(32) + attr(A) + cop(2) + econ(4) + cat_oh(5)
        # shared : deck(13) + run(13) + owned_rel(16) + rel_cnt(1) + pot_info(2) + h(16) = 61
        in_dim = 32 + a_dim + 2 + 4 + 5 + 61
        self.shop_mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.shop_mlp[-1].weight)
        nn.init.zeros_(self.shop_mlp[-1].bias)

    def shop_logits(self, obs, h, ids, grp, valid, cctx, tokf, lut, idx):
        """Sparse bonus [b, 15] on shop_card[0..6], shop_relic[0..2], shop_potion[0..2], remove, leave."""
        b = int(idx.shape[0])
        dev = obs.device
        o = obs.index_select(0, idx).float()
        h_s = h.index_select(0, idx)
        ids_s = ids.index_select(0, idx)
        grp_s = grp.index_select(0, idx)
        valid_s = valid.index_select(0, idx)
        cctx_s = cctx.index_select(0, idx)
        tokf_s = tokf.index_select(0, idx).float()
        lut_s = lut.index_select(0, idx)

        # 7 shop card tokens
        sc_pos = lut_s[:, self.shop_key:self.shop_key + 7]                               # [b,7]
        sc_has = sc_pos >= 0
        sc_pos_c = sc_pos.clamp(min=0)
        sc_ctx = torch.gather(cctx_s, 1, sc_pos_c.unsqueeze(-1).expand(-1, -1, cctx_s.shape[-1]))
        sc_ctx_p = self.shop_card_proj(sc_ctx).float() * sc_has.unsqueeze(-1).float()    # [b,7,32]
        sc_price = torch.gather(tokf_s[..., 1], 1, sc_pos_c).unsqueeze(-1) * sc_has.unsqueeze(-1).float()  # [b,7,1]
        sc_ids = torch.where(sc_has, torch.gather(ids_s, 1, sc_pos_c), torch.zeros_like(sc_pos_c))
        a_dim = self.card_attr.shape[1]
        sc_attr = self.card_attr[sc_ids].float() * sc_has.unsqueeze(-1).float()          # [b,7,A]

        # Deck composition + duplicate count for shop cards
        deck_m = valid_s & (grp_s == G["deck"])
        deck_mf = deck_m.float()
        deck_sz = deck_mf.sum(1, keepdim=True)
        deck_cid = ids_s >> 1
        sc_cid = sc_ids >> 1
        same_cid = (sc_cid.unsqueeze(2) == deck_cid.unsqueeze(1)) & deck_m.unsqueeze(1) & sc_has.unsqueeze(2)
        n_cop = same_cid.sum(-1).float()
        sc_cop = torch.stack([(n_cop / 4.0).clamp(max=2.0), (n_cop > 0).float()], -1)    # [b,7,2]

        # 3 offered relics
        r_stride = self.n_relics + 1
        rel_blk = o[:, self.offer_rel_start:self.offer_rel_start + 3 * r_stride].reshape(b, 3, r_stride)
        rel_oh = rel_blk[:, :, :self.n_relics]
        rel_price = rel_blk[:, :, self.n_relics:self.n_relics + 1]                       # [b,3,1]
        rel_ctx = self.shop_rel(rel_oh.to(h_s.dtype)).float()                            # [b,3,32]

        # 3 offered potions + removeCost
        p_stride = self.n_potions + 1
        pot_blk = o[:, self.offer_pot_start:self.offer_pot_start + 3 * p_stride].reshape(b, 3, p_stride)
        pot_oh = pot_blk[:, :, :self.n_potions]
        pot_price = pot_blk[:, :, self.n_potions:self.n_potions + 1]                     # [b,3,1]
        pot_ctx = self.shop_pot(pot_oh.to(h_s.dtype)).float()                            # [b,3,32]
        rem_price = o[:, self.offer_pot_start + 5 * p_stride + 5:self.offer_pot_start + 5 * p_stride + 6].unsqueeze(1)  # [b,1,1]
        leave_price = torch.zeros(b, 1, 1, device=dev)

        opt_ctx = torch.cat([sc_ctx_p, rel_ctx, pot_ctx,
                             self.shop_remove_emb.float().expand(b, 1, -1),
                             self.shop_leave_emb.float().expand(b, 1, -1)], 1)           # [b,15,32]
        opt_attr = torch.cat([sc_attr, torch.zeros(b, 8, a_dim, device=dev)], 1)         # [b,15,A]
        opt_cop = torch.cat([sc_cop, torch.zeros(b, 8, 2, device=dev)], 1)               # [b,15,2]
        prices = torch.cat([sc_price, rel_price, pot_price, rem_price, leave_price], 1)  # [b,15,1]

        r = o[:, self.run_start:self.run_start + 13]
        gold_200 = (r[:, 3:4] * 1.5).unsqueeze(1)                                        # [b,1,1], same /200 scale
        rem_gold = (gold_200 - prices).clamp(-2.0, 3.0)
        price_frac = (prices / gold_200.clamp(min=0.05)).clamp(max=2.0)
        afford = (gold_200 >= prices - 1e-4).float()
        econ = torch.cat([prices, rem_gold, price_frac, afford], -1)                     # [b,15,4]

        cat_idx = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4], device=dev)
        cat_oh = F.one_hot(cat_idx, 5).float().unsqueeze(0).expand(b, -1, -1)            # [b,15,5]

        # Shared deck + run + owned relics + potion belt + trunk
        d_attr = self.card_attr[ids_s].float()
        type_cnt = (d_attr[..., :6] * deck_mf.unsqueeze(-1)).sum(1) / 15.0
        raw_cost = (d_attr[..., 18] * 3.0).round()
        is_x = d_attr[..., 19] > 0.5
        playable_c = deck_m & (~is_x) & (d_attr[..., :3].sum(-1) > 0.5)
        cost_hist = torch.stack([
            (playable_c & (raw_cost == 0)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 1)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 2)).float().sum(1) / 15.0,
            (playable_c & (raw_cost >= 3)).float().sum(1) / 15.0,
            (deck_m & is_x).float().sum(1) / 5.0,
        ], -1)
        upg_frac = ((ids_s & 1).float() * deck_mf).sum(1, keepdim=True) / deck_sz.clamp(min=1.0)
        deck_f = torch.cat([deck_sz / 30.0, type_cnt, cost_hist, upg_frac], -1)          # [b,13]

        owned_rel = o[:, self.relic_start:self.relic_start + self.n_relics]
        owned_rel_emb = self.shop_owned_rel(owned_rel.to(h_s.dtype)).float()             # [b,16]
        rel_cnt = (owned_rel.sum(1, keepdim=True) / 20.0).clamp(max=2.0)                 # [b,1]
        pot_cap = o[:, self.pot_start:self.pot_start + 1]                                # [b,1] (cap/5)
        pot_slots = o[:, self.pot_start + 1:self.pot_start + 1 + 5 * self.n_potions].reshape(b, 5, self.n_potions)
        empty_pot = (pot_slots[:, :, 0] > 0.5).float().sum(1, keepdim=True) / 5.0        # [b,1]

        shared = torch.cat([deck_f, r, owned_rel_emb, rel_cnt, pot_cap, empty_pot,
                            self.shop_h(h_s).float()], -1).unsqueeze(1).expand(b, 15, -1)  # [b,15,61]
        x = torch.cat([opt_ctx, opt_attr, opt_cop, econ, cat_oh, shared], -1)
        return self.shop_mlp(x.to(h_s.dtype)).squeeze(-1).float()                        # [b,15]

    def _init_event(self, lay, Th, event_head):
        # Event head: scores non-Neow EVENT_SCREEN choices directly from event one-hot + event_numbers
        # (hp/gold costs, N'loth relics, We Meet Again potion) + deck/run/relic/potion/trunk context,
        # bypassing the 256-dim global bottleneck. Zero-init output -> bit-identical on load.
        self.event_head = bool(event_head)
        if not self.event_head:
            return
        self.event_screen = lay["screen"][0] + 1           # ScreenState::EVENT_SCREEN
        self.event_start, self.event_dim = lay["event"]    # 58 (57 events + eventData)
        self.evnum_start, self.evnum_dim = lay["event_numbers"]  # 417 (11 scalars + 2*181 relics + 44 pots)
        self.run_start = lay["run"][0]
        self.relic_start, self.n_relics = lay["relics"][0], lay["relics"][1]
        self.pot_start = lay["potions"][0]
        self.n_potions = (lay["potions"][1] - 1) // 5
        self.event_n_choice = E.LAYOUT["n_choice"]
        self.event_id = nn.Linear(self.event_dim, 32)
        self.event_rel = nn.Linear(self.n_relics, 16, bias=False)
        self.event_pot = nn.Linear(self.n_potions, 8, bias=False)
        self.event_owned_rel = nn.Linear(self.n_relics, 16, bias=False)
        self.event_h = nn.Linear(Th, 16)
        in_dim = 32 + 11 + 4 + 32 + 8 + 13 + 13 + 16 + 1 + 2 + 16
        self.event_mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, self.event_n_choice))
        nn.init.zeros_(self.event_mlp[-1].weight)
        nn.init.zeros_(self.event_mlp[-1].bias)

    def event_logits(self, obs, h, ids, grp, valid, idx):
        """Sparse bonus [b, n_choice] on choice slots for non-Neow EVENT_SCREEN rows."""
        o = obs.index_select(0, idx).float()
        h_s = h.index_select(0, idx)
        ids_s = ids.index_select(0, idx)
        grp_s = grp.index_select(0, idx)
        valid_s = valid.index_select(0, idx)

        ev = o[:, self.event_start:self.event_start + self.event_dim]
        ev_emb = self.event_id(ev.to(h_s.dtype)).float()

        en = o[:, self.evnum_start:self.evnum_start + self.evnum_dim]
        nums = en[:, :11]
        r0 = en[:, 11:11 + self.n_relics]
        r1 = en[:, 11 + self.n_relics:11 + 2 * self.n_relics]
        pot = en[:, 11 + 2 * self.n_relics:11 + 2 * self.n_relics + self.n_potions]
        r0_e = self.event_rel(r0.to(h_s.dtype)).float()
        r1_e = self.event_rel(r1.to(h_s.dtype)).float()
        pot_e = self.event_pot(pot.to(h_s.dtype)).float()

        r = o[:, self.run_start:self.run_start + 13]
        hp_50 = (r[:, 0:1] * 2.0).clamp(min=0.05)
        gold_100 = (r[:, 3:4] * 3.0).clamp(min=0.05)
        ratios = torch.cat([
            (nums[:, 0:3] / hp_50).clamp(-3.0, 3.0),
            (nums[:, 9:10] / gold_100).clamp(-3.0, 3.0),
        ], -1)

        deck_m = valid_s & (grp_s == G["deck"])
        deck_mf = deck_m.float()
        deck_sz = deck_mf.sum(1, keepdim=True)
        d_attr = self.card_attr[ids_s].float()
        type_cnt = (d_attr[..., :6] * deck_mf.unsqueeze(-1)).sum(1) / 15.0
        raw_cost = (d_attr[..., 18] * 3.0).round()
        is_x = d_attr[..., 19] > 0.5
        playable_c = deck_m & (~is_x) & (d_attr[..., :3].sum(-1) > 0.5)
        cost_hist = torch.stack([
            (playable_c & (raw_cost == 0)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 1)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 2)).float().sum(1) / 15.0,
            (playable_c & (raw_cost >= 3)).float().sum(1) / 15.0,
            (deck_m & is_x).float().sum(1) / 5.0,
        ], -1)
        upg_frac = ((ids_s & 1).float() * deck_mf).sum(1, keepdim=True) / deck_sz.clamp(min=1.0)
        deck_f = torch.cat([deck_sz / 30.0, type_cnt, cost_hist, upg_frac], -1)

        owned_rel = o[:, self.relic_start:self.relic_start + self.n_relics]
        owned_rel_e = self.event_owned_rel(owned_rel.to(h_s.dtype)).float()
        rel_cnt = (owned_rel.sum(1, keepdim=True) / 20.0).clamp(max=2.0)
        pot_cap = o[:, self.pot_start:self.pot_start + 1]
        pot_slots = o[:, self.pot_start + 1:self.pot_start + 1 + 5 * self.n_potions].reshape(o.shape[0], 5, self.n_potions)
        pot_empty = (pot_cap * 5.0 - pot_slots.sum(-1).clamp(max=1.0).sum(-1, keepdim=True)).clamp(min=0.0) / 5.0
        pot_info = torch.cat([pot_cap, pot_empty], -1)

        hn = self.event_h(F.layer_norm(h_s.float(), (h_s.shape[-1],)).to(h_s.dtype)).float()
        x = torch.cat([ev_emb, nums, ratios, r0_e, r1_e, pot_e, r, deck_f, owned_rel_e, rel_cnt, pot_info, hn], -1)
        return self.event_mlp(x.to(h_s.dtype)).float()

    def draft_logits(self, obs, h, ids, grp, valid, cctx, lut, idx):
        """Sparse bonus [b, 21] on rw_card[0..19] and rw_skip (index 20) for precomputed pure card-reward rows `idx`."""
        b = int(idx.shape[0])
        dev = obs.device
        o = obs.index_select(0, idx).float()
        h_s = h.index_select(0, idx)
        ids_s = ids.index_select(0, idx)
        grp_s = grp.index_select(0, idx)
        valid_s = valid.index_select(0, idx)
        cctx_s = cctx.index_select(0, idx)
        lut_s = lut.index_select(0, idx)

        # Look up the 20 reward-card token positions
        rw_pos = lut_s[:, self.rw_key:self.rw_key + 20]                                  # [b,20]
        rw_has = rw_pos >= 0                                                             # [b,20]
        rw_pos_c = rw_pos.clamp(min=0)
        rw_ctx = torch.gather(cctx_s, 1, rw_pos_c.unsqueeze(-1).expand(-1, -1, cctx_s.shape[-1]))  # [b,20,d]
        rw_ctx_p = self.draft_card_proj(rw_ctx).float() * rw_has.unsqueeze(-1).float()   # [b,20,32]
        skip_ctx = self.draft_skip_emb.float().expand(b, 1, -1)                          # [b,1,32]
        opt_ctx = torch.cat([rw_ctx_p, skip_ctx], 1)                                     # [b,21,32]

        rw_ids = torch.where(rw_has, torch.gather(ids_s, 1, rw_pos_c), torch.zeros_like(rw_pos_c))  # [b,20]
        a_dim = self.card_attr.shape[1]
        rw_attr = self.card_attr[rw_ids].float() * rw_has.unsqueeze(-1).float()          # [b,20,A]
        opt_attr = torch.cat([rw_attr, torch.zeros(b, 1, a_dim, device=dev)], 1)         # [b,21,A]
        if self.upgrade_delta:
            rw_upg = self.upg_delta[rw_ids].float() * rw_has.unsqueeze(-1).float()
            opt_upg = torch.cat([rw_upg, torch.zeros(b, 1, a_dim, device=dev)], 1)       # [b,21,A]

        # Explicit deck composition computed directly from G_DECK tokens + static card_attr
        deck_m = valid_s & (grp_s == G["deck"])                                          # [b,Lmax]
        deck_mf = deck_m.float()
        deck_sz = deck_mf.sum(1, keepdim=True)                                           # [b,1]
        deck_cid = ids_s >> 1                                                            # [b,Lmax]
        rw_cid = rw_ids >> 1                                                             # [b,20]
        same_cid = (rw_cid.unsqueeze(2) == deck_cid.unsqueeze(1)) & deck_m.unsqueeze(1) & rw_has.unsqueeze(2)
        n_cop = same_cid.sum(-1).float()                                                 # [b,20]
        cop_feat = torch.stack([(n_cop / 4.0).clamp(max=2.0), (n_cop > 0).float()], -1)  # [b,20,2]
        opt_cop = torch.cat([cop_feat, torch.zeros(b, 1, 2, device=dev)], 1)             # [b,21,2]
        is_skip = torch.cat([torch.zeros(b, 20, 1, device=dev), torch.ones(b, 1, 1, device=dev)], 1)  # [b,21,1]

        d_attr = self.card_attr[ids_s].float()                                           # [b,Lmax,A]
        type_cnt = (d_attr[..., :6] * deck_mf.unsqueeze(-1)).sum(1) / 15.0               # [b,6]
        raw_cost = (d_attr[..., 18] * 3.0).round()
        is_x = d_attr[..., 19] > 0.5
        playable_c = deck_m & (~is_x) & (d_attr[..., :3].sum(-1) > 0.5)
        cost_hist = torch.stack([
            (playable_c & (raw_cost == 0)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 1)).float().sum(1) / 15.0,
            (playable_c & (raw_cost == 2)).float().sum(1) / 15.0,
            (playable_c & (raw_cost >= 3)).float().sum(1) / 15.0,
            (deck_m & is_x).float().sum(1) / 5.0,
        ], -1)                                                                           # [b,5]
        upg_frac = ((ids_s & 1).float() * deck_mf).sum(1, keepdim=True) / deck_sz.clamp(min=1.0)
        n_off = rw_has.float().sum(1, keepdim=True) / 4.0
        deck_f = torch.cat([deck_sz / 30.0, type_cnt, cost_hist, upg_frac, n_off], -1)   # [b,14]

        r = o[:, self.run_start:self.run_start + 13]                                     # [b,13]
        shared = torch.cat([deck_f, r, self.draft_h(h_s).float()], -1).unsqueeze(1).expand(b, 21, -1)  # [b,21,43]

        parts = [opt_ctx, opt_attr] + ([opt_upg] if self.upgrade_delta else []) + [opt_cop, is_skip, shared]
        x = torch.cat(parts, -1)
        if self.draft_relics:
            rel = o[:, self.relic_start:self.relic_start + self.n_relics]                # [b,181] multi-hot
            boss = o[:, self.run_start + 13:self.run_start + 13 + self.n_boss]           # [b,n_boss] one-hot
            fl = r[:, 4] * 55.0
            act = r[:, 5:9].argmax(1).float() + 1.0
            to_boss = ((17.0 * act - 1.0).clamp(max=55.0) - fl).clamp(min=0.0) / 17.0   # boss floors 16/33/50(/55)
            ext = torch.cat([self.draft_rel(rel.to(h_s.dtype)).float(), self.draft_boss(boss.to(h_s.dtype)).float(),
                             to_boss.unsqueeze(1), (rel.sum(1, keepdim=True) / 20.0).clamp(max=2.0)], -1)
            hid = self.draft_mlp[0](x.to(h_s.dtype)) + self.draft_ext(ext.to(h_s.dtype)).unsqueeze(1)
            out = self.draft_mlp[2](self.draft_mlp[1](hid)).squeeze(-1).float()        # [b,21]
        else:
            out = self.draft_mlp(x.to(h_s.dtype)).squeeze(-1).float()                    # [b,21]
        opt_on = torch.cat([rw_has.float(), torch.ones(b, 1, device=dev)], 1)
        return out * opt_on

    def loop_forward(self, x, pad):
        """Gated passes of the shared loop block (see __init__). With all gates 0 this returns x unchanged."""
        blk, x0 = self.loop_blk, x
        for r in range(self.loop_n):
            u = x + self.loop_emb[r].to(x.dtype)
            if r > 0 and self.loop_inject:
                u = u + self.loop_inj(x0)
            h = blk.ln1(u)
            a = blk.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]
            f = blk.ff(blk.ln2(u + a))           # the block's own stream, as in Block.forward
            g = self.loop_gate[r].to(a.dtype)
            x = x + g[0] * a + g[1] * f
        return x

    def boss_masks(self, obs, in_battle):
        is_boss = in_battle & (obs[:, self.bt_boss_room] > 0.5)
        if self.boss_lora_shared:
            return torch.zeros_like(is_boss, dtype=torch.float32), is_boss.float()
        mon0 = obs[:, self.mon_start:self.mon_start + self.mon_stride]
        is_te = is_boss & (mon0[:, 2 + 62] > 0.5) & (mon0[:, 1] > 0.5)
        is_ob = is_boss & (~is_te)
        return is_te.float(), is_ob.float()

    def warp_features(self, obs):
        mon = obs[:, self.mon_start:self.mon_start + self.mon_stride]
        # MonsterId::TIME_EATER=62, MonsterStatus::TIME_WARP=30 (stored /5).
        active = mon[:, 2 + 62:2 + 63] * mon[:, 1:2]
        count = (mon[:, 2 + 66 + 2 * 197 + 10 + 30] * 5).round().long().clamp(0, 11)
        # Fixed shape, no device-to-host range check from one_hot.
        hot = (count[:, None] == torch.arange(12, device=obs.device)).float()
        return torch.cat((hot, (12 - count[:, None]).float() / 12), 1) * active

    def candidate_logits(self, obs, h, mask, hctx=None, hand=None, boss_m=None):
        """[B, n_cand] bonus for card/potion actions and [B] bonus for end turn."""
        B, K = obs.shape[0], self.n_cand
        o = obs.float()
        unblocked = o[:, self.inc_start + 1] * 40                                   # incoming - block (hp)
        pv = o[:, self.pv_start:self.pv_start + 3 + 2 * K]
        end_loss, end_death, end_hp = pv[:, 0] * 30, pv[:, 1], pv[:, 2] * 100
        a_hp = pv[:, 3::2] * 100                                                    # [B,K] hp after action + end turn
        a_surv = pv[:, 4::2]                                                        # [B,K]
        fx = o[:, self.fx_start:self.fx_start + 4 * K].view(B, K, 4)                # hp, block, enemy dmg, kills
        blk = fx[..., 1] * 20
        unb = unblocked.clamp(min=0).unsqueeze(1)
        on = ((end_hp > 0) | (end_death > 0)).float().unsqueeze(1) * mask[:, :K].float()  # previews computed & legal
        feat = torch.stack([
            (a_hp - end_hp.unsqueeze(1)) / 20,                 # hp saved vs ending the turn now
            a_surv - (1 - end_death).unsqueeze(1),             # survival gained (life-saving play)
            torch.minimum(blk.clamp(min=0), unb) / 20,         # effective block (absorbs real damage)
            (blk - unb).clamp(min=0) / 20,                     # over-block (wasted)
            fx[..., 0], fx[..., 1], fx[..., 2], fx[..., 3],    # immediate hp / block / enemy dmg / kills
            a_surv, a_hp / 100,
        ], -1)                                                                      # [B,K,10]
        ctx = torch.stack([unblocked.clamp(-40, 120) / 40, end_loss / 30, end_death], -1)  # [B,3]
        if self.st_cand is not None:   # Watcher: ends/enters/leaves Wrath, P(exit card next turn)
            st = o[:, self.st_cand[0]:self.st_cand[0] + 4 * K].view(B, K, 4)
            feat = torch.cat([feat, st], -1)
            ctx = torch.cat([ctx, o[:, self.st_glob[0]:self.st_glob[0] + 7]], -1)
        if self.orb_cand is not None:   # Defect: delta eot frost/lightning, filled orbs, focus, orb summary
            ob = o[:, self.orb_cand[0]:self.orb_cand[0] + 4 * K].view(B, K, 4)
            feat = torch.cat([feat, ob], -1)
            ctx = torch.cat([ctx, o[:, self.orb_glob[0]:self.orb_glob[0] + 7]], -1)
        feat = feat * on.unsqueeze(-1)
        ctx = torch.cat([ctx, self.cand_h(h).float()], -1)
        x = torch.cat([feat.to(ctx.dtype), ctx.unsqueeze(1).expand(-1, K, -1)], -1)
        warp = self.time_warp(self.warp_features(o)) if self.time_warp is not None else None
        ndmg = self.next_dmg_head(o[:, self.next_dmg_seg[0]:self.next_dmg_seg[0] + 3]) if self.next_dmg_head is not None else None
        ndiv = self.next_div_head(o[:, self.next_div_seg[0]:self.next_div_seg[0] + 1]) if self.next_div_head is not None else None
        nthr = self.next_threat_head(o[:, self.next_thr_seg[0]:self.next_thr_seg[0] + 4]) if self.next_threat_head is not None else None
        teh = self.te_haste_head(o[:, self.te_haste_seg[0]:self.te_haste_seg[0] + 4]) if self.te_haste_head is not None else None
        cact = self.combo_active_head(o[:, self.act_combo_seg[0]:self.act_combo_seg[0] + 1]) if self.combo_active_head is not None else None
        if warp is not None or ndmg is not None or ndiv is not None or nthr is not None or teh is not None or cact is not None or self.cand_combat_ext is not None or self.cand_potion is not None or (self.cand_card_ctx and hctx is not None) or self.cand_fx_ext_on or (self.cand_unlock_on and hand is not None) or (self.boss_lora_rank > 0 and boss_m is not None):
            pre = self.cand[0](x)                                                       # [B,K,W]
            if self.cand_card_ctx and hctx is not None:
                cc = self.cand_card(hctx).to(pre.dtype).repeat_interleave(5, dim=1)     # [B,50,W]: action h*5+t
                pre = pre + F.pad(cc, (0, 0, 0, K - cc.shape[1]))                       # potions: no card
            if self.cand_potion is not None:
                pot_oh = o[:, self.pot_seg[0] + 1:self.pot_seg[0] + 1 + 5 * self.n_pot].view(B, 5, self.n_pot)
                cp = self.cand_potion(pot_oh.to(pre.dtype)).repeat_interleave(5, dim=1) # [B,25,W]: action 50+p*5+t
                pre = pre + F.pad(cp, (0, 0, 50, K - 75))
            if self.cand_fx_ext_on:
                fx_ext = o[:, self.fx_start + 4 * K:self.fx_start + (4 + self.n_fx_ext) * K].view(B, K, self.n_fx_ext)
                pre = pre + self.cand_fx_ext((fx_ext * on.unsqueeze(-1)).to(pre.dtype))
            if self.cand_unlock_on and hand is not None:
                hcost, hplay, hpres = hand                                              # [B,10] each
                energy = (o[:, self.bt_energy] * 3).round()                             # [B]
                gain = (o[:, self.fx_start + 4 * K:self.fx_start + (4 + self.n_fx_ext) * K]
                        .view(B, K, self.n_fx_ext)[..., 1] * 3).round()                  # energy delta (ext[1])
                starved = hpres & ~hplay & (hcost > 0) & (hcost > energy.unsqueeze(1))  # blocked only by energy
                budget = energy.unsqueeze(1) + gain                                     # [B,K]
                can = (starved.unsqueeze(1) & (hcost.unsqueeze(1) <= budget.unsqueeze(-1))).float()   # [B,K,10]
                uf = torch.stack([can.sum(-1) / 3, (can * hcost.unsqueeze(1)).sum(-1) / 5,
                                  budget.clamp(0, 6) / 3], -1) * on.unsqueeze(-1)
                pre = pre + self.cand_unlock(uf.to(pre.dtype))
            if warp is not None:
                pre = pre + warp[:, None, :-1].to(pre.dtype)
            if ndmg is not None:
                pre = pre + ndmg[:, None, :-1].to(pre.dtype)
                ad = o[:, self.act_dmg_seg[0]:self.act_dmg_seg[0] + 2 * K].view(B, K, 2)
                pre = pre + self.cand_dmg_head((ad * on.unsqueeze(-1)).to(pre.dtype))
            if ndiv is not None:
                pre = pre + ndiv[:, None, :-1].to(pre.dtype)
                ase = o[:, self.act_st_ext_seg[0]:self.act_st_ext_seg[0] + 2 * K].view(B, K, 2)
                pre = pre + self.cand_stance_ext((ase * on.unsqueeze(-1)).to(pre.dtype))
            if nthr is not None:
                pre = pre + nthr[:, None, :-1].to(pre.dtype)
                ath = o[:, self.act_thr_seg[0]:self.act_thr_seg[0] + 2 * K].view(B, K, 2)
                pre = pre + self.cand_threat_head((ath * on.unsqueeze(-1)).to(pre.dtype))
            if teh is not None:
                pre = pre + teh[:, None, :-1].to(pre.dtype)
            if self.cand_combat_ext is not None:
                ace = o[:, self.act_cext_seg[0]:self.act_cext_seg[0] + 3 * K].view(B, K, 3)
                pre = pre + self.cand_combat_ext((ace * on.unsqueeze(-1)).to(pre.dtype))
            if cact is not None:
                pre = pre + cact[:, None, :-1].to(pre.dtype)
                acmb = o[:, self.act_combo_seg[0] + 1:self.act_combo_seg[0] + 1 + 4 * K].view(B, K, 4)
                pre = pre + self.cand_combo((acmb * on.unsqueeze(-1)).to(pre.dtype))
            if self.boss_lora_rank > 0 and boss_m is not None:
                pre = pre + self.boss_lora_cand(x.to(pre.dtype), boss_m[0], boss_m[1])
            bonus = self.cand[2](self.cand[1](pre)).squeeze(-1) * on
        else:
            bonus = self.cand(x).squeeze(-1) * on                                       # [B,K]
        end_on = ((end_hp > 0) | (end_death > 0)).float()
        end_bonus = self.cand_end(ctx).squeeze(-1) * end_on
        if warp is not None:
            end_bonus = end_bonus + warp[:, -1] * mask[:, self.end_idx]
        if ndmg is not None:
            end_bonus = end_bonus + ndmg[:, -1] * mask[:, self.end_idx]
        if ndiv is not None:
            end_bonus = end_bonus + ndiv[:, -1] * mask[:, self.end_idx]
        if nthr is not None:
            end_bonus = end_bonus + nthr[:, -1] * mask[:, self.end_idx]
        if teh is not None:
            end_bonus = end_bonus + teh[:, -1] * mask[:, self.end_idx]
        if cact is not None:
            end_bonus = end_bonus + cact[:, -1] * mask[:, self.end_idx]
        return bonus, end_bonus

    def hl_target(self, y):
        """[B] returns -> [B, bins] HL-Gauss target distribution."""
        y = y.float().clamp(float(self.v_edges[0]), float(self.v_edges[-1]))
        cdf = torch.special.erf((self.v_edges.unsqueeze(0) - y.unsqueeze(1)) / (self.v_sigma * 2 ** 0.5))
        p = cdf[:, 1:] - cdf[:, :-1]
        return p / p.sum(-1, keepdim=True).clamp(min=1e-8)

    def _blocks_core(self, x, pad):
        for blk in self.blocks:
            x = blk(x, pad)
        return self.ln_f(x)

    def _blocks_run(self, x, pad):
        return self._blocks_core(x, pad)

    def _blocks_pre_mod_core(self, x, pad):
        for blk in self.blocks[:-1]:
            x = blk(x, pad)
        return self.blocks[-1].attn_step(x, pad)

    def _blocks_pre_mod_run(self, x, pad):
        return self._blocks_pre_mod_core(x, pad)

    def _last_mod_ffn_core(self, xg, xm, xc):
        b = self.blocks[-1]
        g = self.ln_f(xg + b.ff_global(b.ln2_global(xg)))
        m = self.ln_f(xm + b.ff_monster(b.ln2_monster(xm)))
        c = self.ln_f(xc + b.ff(b.ln2(xc)))
        return g, m, c

    def _last_mod_ffn_run(self, xg, xm, xc):
        return self._last_mod_ffn_core(xg, xm, xc)

    def forward(self, obs, tok, tokf, mask, in_battle, max_len: int | None = None, return_extra: bool = False, max_valid: int | None = None, value_only: bool = False, pre_idx=None):
        B = obs.shape[0]
        dev = obs.device
        valid = tok[..., 0] > 0
        if max_len is None:
            Lmax = max(int(valid.sum(1).max().item()) if valid.any() else 1, 1)
        else:
            Lmax = max(int(max_len), 1)
        # pre_idx: optional host-precomputed ``(d_idx, s_idx, e_idx)`` long row-index tensors (or None) for the sparse
        # draft/shop/event heads. Computing them on the host removes three device-side ``torch.nonzero`` calls
        # (each forces a cudaStreamSynchronize to learn its output length) from the hot rollout loop.
        # Passing None keeps the original device path for callers outside the rollout (evaluate, export, ...).
        d_idx = s_idx = e_idx = None
        if not value_only:
            if pre_idx is not None:
                d_idx, s_idx, e_idx = pre_idx
                if not self.draft_head:
                    d_idx = None
                if not self.shop_head:
                    s_idx = None
                if not self.event_head:
                    e_idx = None
            if pre_idx is None and self.draft_head:
                r0 = L["rw_card"]
                on_b = ((obs[:, self.rw_screen] > 0.5)
                        & mask[:, r0:r0 + 20].any(1)
                        & (~mask[:, L["rw_gold"]])
                        & (~mask[:, L["rw_relic"]:L["rw_skip"]].any(1)))
                di = torch.nonzero(on_b, as_tuple=True)[0]
                if di.numel() > 0:
                    d_idx = di
            if pre_idx is None and self.shop_head:
                si = torch.nonzero(obs[:, self.shop_screen] > 0.5, as_tuple=True)[0]
                if si.numel() > 0:
                    s_idx = si
            if pre_idx is None and self.event_head:
                ei = torch.nonzero((obs[:, self.event_screen] > 0.5) & (obs[:, self.event_start + 5] < 0.5), as_tuple=True)[0]
                if ei.numel() > 0:
                    e_idx = ei
        tok, tokf, valid = tok[:, :Lmax], tokf[:, :Lmax], valid[:, :Lmax]
        ids = tok[..., 0].long()
        grp = tok[..., 1].long()
        slt = tok[..., 2].long().clamp(max=MAX_SLOT - 1)
        if not torch.is_autocast_enabled(dev.type):
            obs, tokf = obs.float(), tokf.float()   # under autocast the half buffers go straight to bf16

        x_in = obs.index_select(1, self.obs_keep) if self.obs_drop else obs
        if self.use_obs_skip or self.use_obs_skip_ptr:
            obs_h = self.obs_mlp[:4](x_in)                                                # [B,obs_hidden]
            gtok = self.obs_mlp[4](obs_h).unsqueeze(1)                                    # [B,1,d]
        else:
            gtok = self.obs_mlp(x_in).unsqueeze(1)                                        # [B,1,d]
        mon = obs[:, self.mon_start:self.mon_start + 5 * self.mon_stride].view(B, 5, self.mon_stride)
        mon_alive = mon[..., 1] > 0.5                                                     # targetable
        mon_present = mon_alive | (mon[..., self.mon_halfdead_off] > 0.5) if self.mon_halfdead else mon_alive
        mtok = self.mon_proj(mon) + self.mon_slot.weight.unsqueeze(0)                     # [B,5,d]
        attr_tbl = self.attr_proj(self.card_attr)                                         # [V,d]
        if self.upgrade_delta:
            attr_tbl = attr_tbl + self.upg_proj(self.upg_delta)
        with torch.no_grad():
            key = torch.where(valid, grp * MAX_SLOT + slt, -1)
            lut = torch.full((B, E.N_GROUPS * MAX_SLOT), -1, dtype=torch.long, device=dev)
            pos = torch.arange(Lmax, device=dev).expand(B, Lmax)
            lut.scatter_(1, key.clamp(min=0), torch.where(valid, pos, -1))
        if self.symmetric_rewards:
            # Five reward groups of up to four cards, packed from slot zero.
            # Pool over offered cards, including temporarily banned actions.
            # Keep real slot IDs for the pointer and the environment.
            start = G["reward"] * MAX_SLOT
            offered = lut[:, start:start + 20].reshape(B, 5, 4).ge(0)
            widths = offered.sum(-1).clamp_min(1)
            table = self.slot_emb.weight
            groups = table[:20].reshape(5, 4, -1)
            prefix = groups.cumsum(1) / torch.arange(1, 5, device=dev, dtype=table.dtype)[None, :, None]
            slots = slt.clamp_max(19) // 4
            shared_ids = MAX_SLOT + slots * 4 + widths.gather(1, slots) - 1
            lookup = torch.where(grp == G["reward"], shared_ids, slt)
            slot_ctx = F.embedding(lookup, torch.cat((table, prefix.flatten(0, 1)), dim=0))
        else:
            slot_ctx = self.slot_emb(slt)
        ctok = (self.card_emb(ids) + self.group_emb(grp) + slot_ctx + self.tokf(tokf)
                + attr_tbl[ids])
        x = torch.cat([gtok, mtok, ctok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), ~mon_present, ~valid], 1)
        if self.loop_n == 0:
            if self.last_block_modality_ffn and getattr(self, "_mod_split_compiled", False):
                if getattr(self, "_compact_blocks", False):
                    S_full = x.shape[1]
                    S_c = int(max_valid) if max_valid is not None else int((~pad).sum(1).max().item())
                    if S_c + 2 < S_full:
                        perm = torch.argsort(pad.to(torch.int8), dim=1, stable=True)[:, :S_c]
                        p_idx = perm.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                        x_c = self._blocks_pre_mod_run(x.gather(1, p_idx), pad.gather(1, perm))
                        x = x_c.new_zeros(B, S_full, x_c.shape[-1]).scatter_(1, p_idx, x_c)
                    else:
                        x = self._blocks_pre_mod_run(x, pad)
                else:
                    x = self._blocks_pre_mod_run(x, pad)
                xg, xm, xc = torch.split(x, [1, 5, Lmax], 1)
                gctx, mctx, cctx = self._last_mod_ffn_run(xg, xm, xc)
            else:
                if getattr(self, "_compact_blocks", False):
                    S_full = x.shape[1]
                    S_c = int(max_valid) if max_valid is not None else int((~pad).sum(1).max().item())
                    if S_c + 2 < S_full:
                        perm = torch.argsort(pad.to(torch.int8), dim=1, stable=True)[:, :S_c]
                        p_idx = perm.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                        if self.last_block_modality_ffn:
                            x_c = self._blocks_pre_mod_run(x.gather(1, p_idx), pad.gather(1, perm))
                            x = x_c.new_zeros(B, S_full, x_c.shape[-1]).scatter_(1, p_idx, x_c)
                            xg, xm, xc = torch.split(x, [1, 5, Lmax], 1)
                            gctx, mctx, cctx = self._last_mod_ffn_run(xg, xm, xc)
                        else:
                            x_c = self._blocks_run(x.gather(1, p_idx), pad.gather(1, perm))
                            x = x_c.new_zeros(B, S_full, x_c.shape[-1]).scatter_(1, p_idx, x_c)
                            gctx, mctx, cctx = torch.split(x, [1, 5, Lmax], 1)
                    else:
                        x = self._blocks_run(x, pad)
                        gctx, mctx, cctx = torch.split(x, [1, 5, Lmax], 1)
                else:
                    x = self._blocks_run(x, pad)
                    gctx, mctx, cctx = torch.split(x, [1, 5, Lmax], 1)
        else:
            for blk in self.blocks:
                x = blk(x, pad)
            if self.loop_scope == "macro":
                idx = torch.nonzero(~in_battle, as_tuple=True)[0]
                if idx.numel() > 0:
                    x = x.index_copy(0, idx, self.loop_forward(x.index_select(0, idx), pad.index_select(0, idx)))
            else:
                x = self.loop_forward(x, pad)
            x = self.ln_f(x)
            gctx, mctx, cctx = torch.split(x, [1, 5, Lmax], 1)   # split: one cat in backward, not 3 zero buffers
        boss_m = self.boss_masks(obs, in_battle) if (self.boss_lora_rank > 0 and not self.boss_lora_disabled) else None
        if boss_m is not None:
            gctx = gctx + self.boss_lora_b4g(gctx, boss_m[0], boss_m[1])
            mctx = mctx + self.boss_lora_b4m(mctx, boss_m[0], boss_m[1])
            cctx = cctx + self.boss_lora_b4c(cctx, boss_m[0], boss_m[1])
        gctx = gctx.squeeze(1)
        cmean = (cctx * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        mal = mon_present.unsqueeze(-1).float()
        mmean = (mctx * mal).sum(1) / mal.sum(1).clamp(min=1)
        t_in = torch.cat([gctx, cmean, mmean], -1)
        if self.use_obs_skip:
            h = self.trunk[3](self.trunk[2](self.trunk[1](self.trunk[0](t_in) + self.obs_skip(obs_h))))
        else:
            h = self.trunk(t_in)
        if boss_m is not None:
            h = h + self.boss_lora_trunk(h, boss_m[0], boss_m[1])
        if value_only:
            extra = {}
            if self.value_bins > 0:
                vl = torch.where(in_battle.unsqueeze(-1), self.v_combat(h).float(), self.v_macro(h).float())
                value = torch.softmax(vl, -1) @ self.v_centers
                extra["v_logits"] = vl
            else:
                vc = self.v_combat(h).squeeze(-1).float()
                vm = self.v_macro(h).squeeze(-1).float()
                value = torch.where(in_battle, vc, vm)
            if not return_extra:
                return None, value
            if self.aux_heads > 0:
                extra["aux"] = self.aux(h).float()
            return None, value, extra
        logits = self.base_head(h)
        if self.symmetric_rewards:
            r = L["rw_card"]
            base = logits[:, r:r + 20].reshape(B, 5, 4)
            avg = (base.float() * offered).sum(-1) / widths
            tied = torch.where(offered, avg.to(base.dtype).unsqueeze(-1), base)
            logits = torch.cat((logits[:, :r], tied.flatten(1), logits[:, r + 20:]), dim=1)

        # card pointer (as in v1)
        with torch.no_grad():
            akey = self.a_group.clamp(min=0) * MAX_SLOT + self.a_slot
            tpos = lut[:, akey]
            has = (tpos >= 0) & (self.a_group >= 0).unsqueeze(0)
            if self.select_neg_head:
                is_neg = (obs.index_select(1, self.neg_obs_idx) > 0.5).any(dim=1)          # [B]
                ptr_idx = self.a_ptr_idx.unsqueeze(0) + (is_neg.unsqueeze(1) & self.a_is_select.unsqueeze(0)).long()
            else:
                ptr_idx = self.a_ptr_idx.unsqueeze(0)
            flat = tpos.clamp(min=0) * 20 + ptr_idx                                       # [B,A]
            hpos = lut[:, self.hand_key:self.hand_key + 10]                               # [B,10]
            hpos_c = hpos.clamp(min=0).unsqueeze(-1)
            pair_ok = (hpos >= 0).unsqueeze(-1) & mon_alive.unsqueeze(1)
        # Linear on a concatenation [a, b] == W_a a + W_b b (+ bias): the heads below apply the two weight
        # halves separately and broadcast, instead of materialising the big concatenated inputs
        # ([B,L,2d] for the pointer, [B,10,5,2d] for card x target). Same weights, same outputs.
        d = gctx.shape[-1]
        w1, b1 = self.ptr[0].weight, self.ptr[0].bias
        ptr_h = F.linear(cctx, w1[:, :d]) + F.linear(gctx, w1[:, d:], b1).unsqueeze(1)      # [B,L,256]
        if self.select_task_emb:
            sel_oh = torch.cat([obs[:, self.cs_start:self.cs_start + 9],
                                obs[:, self.bt_sel_start:self.bt_sel_start + self.bt_sel_len]], -1)
            ptr_h = ptr_h + self.sel_task_proj(sel_oh).unsqueeze(1)
        if self.use_obs_skip_ptr:
            ptr_h = ptr_h + self.obs_skip_ptr(obs_h).unsqueeze(1)
        ptr_all = self.ptr[2](self.ptr[1](ptr_h))                                         # [B,L,20]
        # one flat gather of exactly the (token, kind/sub) entry each action needs
        bonus = torch.gather(ptr_all.reshape(B, Lmax * 20), 1, flat)
        bonus = torch.where(has, bonus, torch.zeros_like(bonus))
        if self.rw_card_ptr_scale != 1.0:
            _r0 = L["rw_card"]
            bonus = torch.cat([bonus[:, :_r0], bonus[:, _r0:_r0 + 20] * self.rw_card_ptr_scale, bonus[:, _r0 + 20:]], dim=1)

        # target-aware card plays: score(hand h, monster t) from both contexts
        hctx = torch.gather(cctx, 1, hpos_c.expand(-1, -1, d))
        w2, b2 = self.pair[0].weight, self.pair[0].bias
        pair_h = F.linear(hctx, w2[:, :d]).unsqueeze(2) + F.linear(mctx, w2[:, d:], b2).unsqueeze(1)  # [B,10,5,256]
        pair = self.pair[2](self.pair[1](pair_h)).squeeze(-1)                            # [B,10,5]
        pair = torch.where(pair_ok, pair, torch.zeros_like(pair))
        if self.pair_untgt_mmean:
            h_ids = torch.gather(ids, 1, hpos.clamp(min=0))
            un_tgt = (hpos >= 0) & (self.card_attr[h_ids, 25] < 0.5) & mon_present.any(1, keepdim=True)
            pair_u_h = F.linear(hctx, w2[:, :d]) + F.linear(mmean, w2[:, d:], b2).unsqueeze(1)
            pair_u = self.pair[2](self.pair[1](pair_u_h)).squeeze(-1)
            pair = torch.cat([torch.where(un_tgt, pair_u, pair[:, :, 0]).unsqueeze(-1), pair[:, :, 1:]], -1)
        # potion p on monster t
        w3, b3 = self.pot_tgt.weight, self.pot_tgt.bias
        pot = F.linear(mctx, w3[:, :d]) + F.linear(gctx, w3[:, d:], b3).unsqueeze(1)       # [B,5(t),5(p)]
        pot = torch.where(mon_alive.unsqueeze(-1), pot, torch.zeros_like(pot)).transpose(1, 2)  # [B,p,t]
        if L["card"] == 0 and L["potion"] == 50:
            extra = torch.cat([pair.reshape(B, 50), pot.reshape(B, 25),
                               bonus.new_zeros(B, bonus.shape[1] - 75)], 1).to(bonus.dtype)
        else:
            extra = torch.zeros_like(bonus)
            extra[:, L["card"]:L["card"] + 50] = pair.reshape(B, 50)
            extra[:, L["potion"]:L["potion"] + 25] = pot.reshape(B, 25)

        hand = None
        if self.cand_unlock_on:
            hf = torch.gather(tokf, 1, hpos_c.expand(-1, -1, tokf.shape[-1])).float()     # [B,10,F]
            hand = ((hf[..., 0] * 3).round(), hf[..., 2] > 0.5, hpos >= 0)              # cost this turn, playable, present
        cb, eb = self.candidate_logits(obs, h, mask, hctx if self.cand_card_ctx else None, hand, boss_m)
        K = self.n_cand
        logits = (logits + bonus + extra).float()
        if self.rest_head:
            c0 = L["choice"]
            logits = logits + F.pad(self.rest_logits(obs, h), (c0, logits.shape[1] - c0 - 6))
        if self.map_head:
            c0 = L["choice"]
            logits = logits + F.pad(self.map_logits(obs, h), (c0, logits.shape[1] - c0 - 7))
        if self.neow_head:
            c0 = L["choice"]
            nv, n_on = self.neow_logits(obs, h)
            if self.neow_replace:
                logits = torch.cat([logits[:, :c0], torch.where(n_on.unsqueeze(1), nv, logits[:, c0:c0 + 4]),
                                    logits[:, c0 + 4:]], 1)
            else:
                logits = logits + F.pad(nv, (c0, logits.shape[1] - c0 - 4))
        if d_idx is not None:
            d_val = self.draft_logits(obs, h, ids, grp, valid, cctx, lut, d_idx)
            r0, rs = L["rw_card"], L["rw_skip"]
            row_d = (F.pad(d_val[:, :20], (r0, logits.shape[1] - r0 - 20))
                     + F.pad(d_val[:, 20:21], (rs, logits.shape[1] - rs - 1)))
            if self.draft_replace:
                cols = torch.cat([torch.arange(r0, r0 + 20, device=dev), torch.tensor([rs], device=dev)])
                logits = logits.index_put((d_idx.unsqueeze(1), cols.unsqueeze(0)), d_val.to(logits.dtype))
            else:
                logits = logits.index_add(0, d_idx, row_d)
        if s_idx is not None:
            s_val = self.shop_logits(obs, h, ids, grp, valid, cctx, tokf, lut, s_idx)
            sc0 = L["shop_card"]
            row_s = F.pad(s_val, (sc0, logits.shape[1] - sc0 - 15))
            logits = logits.index_add(0, s_idx, row_s)
        if e_idx is not None:
            e_val = self.event_logits(obs, h, ids, grp, valid, e_idx)
            c0 = L["choice"]
            row_e = F.pad(e_val, (c0, logits.shape[1] - c0 - self.event_n_choice))
            logits = logits.index_add(0, e_idx, row_e)
        eff_mask = mask
        if self.gold_first and hasattr(self, "rw_screen"):
            # Branchless: the old `if _blk.any()` read a device scalar back to the host (one more sync per step).
            # Always clone the [B, NUM_ACTIONS] bool mask (a few dozen KB) and clear the blocked card slice
            # row-wise; identical result when no row is blocked.
            _r0, _rg = L["rw_card"], L["rw_gold"]
            _blk = (obs[:, self.rw_screen] > 0.5) & mask[:, _rg] & mask[:, _r0:_r0 + 20].any(1)
            eff_mask = mask.clone()
            eff_mask[:, _r0:_r0 + 20] &= ~_blk.unsqueeze(1)
        logits = torch.cat([logits[:, :K] + cb, logits[:, K:self.end_idx], (logits[:, self.end_idx] + eb).unsqueeze(1),
                            logits[:, self.end_idx + 1:]], 1).masked_fill(~eff_mask, -1e9)
        extra = {}
        if self.value_bins > 0:
            vl = torch.where(in_battle.unsqueeze(-1), self.v_combat(h).float(), self.v_macro(h).float())
            value = torch.softmax(vl, -1) @ self.v_centers
            extra["v_logits"] = vl
        else:
            vc = self.v_combat(h).squeeze(-1).float()
            vm = self.v_macro(h).squeeze(-1).float()
            value = torch.where(in_battle, vc, vm)
        if not return_extra:
            return logits, value
        if self.aux_heads > 0:
            extra["aux"] = self.aux(h).float()
        return logits, value, extra


def widen_groups(net):
    """Hidden spaces of PolicyNetV2 that can be widened: (producer Linear, [consumer Linears]), in forward order."""
    names = {n for n, m in net.named_modules() if isinstance(m, nn.Linear)}
    heads = ["base_head", "v_combat.0", "v_macro.0", "aux.0", "cand_h", "rest_h", "map_h", "draft_h", "shop_h", "event_h"]
    g = [("obs_mlp.0", ["obs_mlp.2"]),
         ("obs_mlp.2", ["obs_mlp.4", "obs_skip", "obs_skip_ptr"]),
         ("trunk.0", ["trunk.2"]),
         ("trunk.2", heads)]
    return [(p, [c for c in cs if c in names]) for p, cs in g if p in names]


def build_model(model_cfg: dict | None):
    """model config -> network. 'arch': 'v1' (default, PolicyNet), 'v2' (PolicyNetV2) or 'v3' (PolicyNetV3)."""
    cfg = dict(model_cfg or {})
    arch = cfg.pop("arch", "v1")
    if arch == "v3":   # unified action scorer (sts1ai/model_v3.py)
        from sts1ai.model_v3 import PolicyNetV3
        return PolicyNetV3(**cfg)
    return PolicyNetV2(**cfg) if arch == "v2" else PolicyNet(**cfg)
