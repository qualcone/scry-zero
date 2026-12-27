"""PolicyNetV3 (arch v3, 2026-12-08): one unified action scorer instead of base head + pointer head + special heads.

Encoder = PolicyNetV2's (global obs token, 5 monster tokens, card tokens -> Transformer -> trunk h; value / aux heads
unchanged). Decision: every action a (0..NUM_ACTIONS-1) becomes a candidate whose hidden vector is the SUM of
  - act_emb[a]                                   which action slot it is
  - u_h(h) + u_gx(global extras)                 the state (trunk) + explicit globals: preview context, screen, campfire
                                                 hp arithmetic, deck stats, run block, select task, act boss, relics
  - u_tok(card token it points at)               hand card / select card / reward card / shop card: Transformer
                                                 context + static attributes + upgrade delta + copies in deck
  - u_mon(target monster ctx)                    card plays (untargeted cards: monster mean) and potion targets
  - u_pot(potion in that slot)                   potion use / discard
  - u_cand(simulated consequences)               card / potion plays: previews + action_effects (+ energy unlock,
                                                 + Watcher stance features)
  - u_map(column of the next map row)            map choices: room, burning elite, route summary, gold x shop
  - u_neow(option reward / drawback)             Neow choices
  - u_orel / u_opot (offered relic / potion)     reward / shop / boss relics, reward / shop potions
and ONE shared MLP turns it into the logit. No per-screen heads that can fight or be starved; a new decision type only
needs features. From scratch only (no surgery path from v2). Output layer zero-init -> uniform over legal actions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import sts1ai.env as E
from sts1ai.model import PolicyNetV2, G, MAX_SLOT

L = E.LAYOUT
N_POT = 44

_V2_HEAD_KW = ("rest_head", "map_head", "draft_head", "draft_relics", "draft_replace", "neow_head", "neow_replace",
               "cand_card_ctx", "cand_fx_ext", "cand_unlock", "select_task_emb", "select_neg_head", "obs_skip",
               "obs_skip_ptr", "pair_untgt_mmean", "loop_n", "loop_init", "loop_inject", "loop_scope")


class PolicyNetV3(PolicyNetV2):
    def __init__(self, act_hidden=256, act_hidden2=256, **kw):
        kw = {k: v for k, v in kw.items() if k not in _V2_HEAD_KW}
        super().__init__(**kw)
        for n in ("base_head", "ptr", "pair", "pot_tgt", "cand", "cand_end", "cand_h"):
            if hasattr(self, n):
                delattr(self, n)
        import sts_env
        lay = {n: (s, l) for n, s, l in sts_env.obs_layout()}
        H, d, Th, A = int(act_hidden), self.d, self.trunk_hidden, E.NUM_ACTIONS
        assert L["card"] == 0 and L["potion"] == 50 and L["potion_discard"] == 75 and L["end_turn"] == 80
        assert L["select"] == 81 and L["multi_select"] == 177 and L["choice"] == 178 and L["rw_gold"] == 188
        assert L["rw_card"] == 189 and L["rw_relic"] == 209 and L["rw_key"] == 212 and L["rw_potion"] == 213
        assert L["rw_skip"] == 218 and L["shop_card"] == 219 and L["shop_relic"] == 226 and L["shop_potion"] == 229
        assert L["shop_remove"] == 232 and L["shop_leave"] == 233 and A == 234
        self.screen_start, self.n_screen = lay["screen"]
        self.run_start = lay["run"][0]
        self.n_boss = lay["run"][1] - 13 - 5
        self.relic_start, self.n_relics = lay["relics"]
        self.pot_start = lay["potions"][0] + 1               # potion capacity, then 5 x 44 one-hot
        self.orel_start = lay["offer_relics"][0]             # 3 x (relic one-hot + price)
        assert lay["offer_relics"][1] == 3 * (self.n_relics + 1)
        self.opot_start = lay["offer_potions"][0]            # 5 x (potion one-hot + price), then gold/keys/...
        self.neow_start = lay["neow"][0]
        self.map_start = lay["map"][0]
        self.route_start = lay["route_summary"][0]
        self.bt_energy = lay["battle"][0] + 1 + 20 + 1 + 10  # battle block: flag, select task 20, pickCount, room 10, energy/3
        n_ctx = 3 + (7 if self.st_cand is not None else 0)
        n_sel = 9 + self.bt_sel_len
        n_gx = n_ctx + self.n_screen + 8 + 14 + 13 + 2 + n_sel + self.n_boss + self.n_relics
        a_dim = self.card_attr.shape[1]
        n_cf = 10 + (4 if self.st_cand is not None else 0) + self.n_fx_ext + 3
        self.act_emb = nn.Embedding(A, H)
        nn.init.normal_(self.act_emb.weight, std=0.02)
        self.u_h = nn.Linear(Th, H)
        self.u_gx = nn.Linear(n_gx, H, bias=False)
        self.u_tok = nn.Linear(d, H, bias=False)
        self.u_attr = nn.Linear(2 * a_dim + 2, H, bias=False)
        self.u_mon = nn.Linear(d, H, bias=False)
        self.u_pot = nn.Linear(N_POT, H, bias=False)
        self.u_cand = nn.Linear(n_cf, H, bias=False)
        self.u_map = nn.Linear(10 + 1 + 13 + 4, H, bias=False)
        self.u_neow = nn.Linear(27, H, bias=False)
        self.u_orel = nn.Linear(self.n_relics + 1, H, bias=False)
        self.u_opot = nn.Linear(N_POT + 1, H, bias=False)
        self.act_mlp = nn.Sequential(nn.GELU(), nn.Linear(H, int(act_hidden2)), nn.GELU(), nn.Linear(int(act_hidden2), 1))
        nn.init.zeros_(self.act_mlp[-1].weight)
        nn.init.zeros_(self.act_mlp[-1].bias)
        if not self.upgrade_delta:
            self.register_buffer("upg_delta", torch.zeros_like(self.card_attr), persistent=False)

    # ------------------------------------------------------------------ feature builders (all [B, ...] float)
    def _cand_feats(self, o, mask, hand):
        B, K = o.shape[0], self.n_cand
        unblocked = o[:, self.inc_start + 1] * 40
        pv = o[:, self.pv_start:self.pv_start + 3 + 2 * K]
        end_loss, end_death, end_hp = pv[:, 0] * 30, pv[:, 1], pv[:, 2] * 100
        a_hp, a_surv = pv[:, 3::2] * 100, pv[:, 4::2]
        fx = o[:, self.fx_start:self.fx_start + 4 * K].view(B, K, 4)
        blk = fx[..., 1] * 20
        unb = unblocked.clamp(min=0).unsqueeze(1)
        on = ((end_hp > 0) | (end_death > 0)).float().unsqueeze(1) * mask[:, :K].float()
        feat = [((a_hp - end_hp.unsqueeze(1)) / 20).unsqueeze(-1), (a_surv - (1 - end_death).unsqueeze(1)).unsqueeze(-1),
                (torch.minimum(blk.clamp(min=0), unb) / 20).unsqueeze(-1), ((blk - unb).clamp(min=0) / 20).unsqueeze(-1),
                fx, a_surv.unsqueeze(-1), (a_hp / 100).unsqueeze(-1)]
        ctx = [unblocked.clamp(-40, 120).unsqueeze(-1) / 40, end_loss.unsqueeze(-1) / 30, end_death.unsqueeze(-1)]
        if self.st_cand is not None:
            feat.append(o[:, self.st_cand[0]:self.st_cand[0] + 4 * K].view(B, K, 4))
            ctx.append(o[:, self.st_glob[0]:self.st_glob[0] + 7])
        if self.n_fx_ext > 0:
            ext = o[:, self.fx_start + 4 * K:self.fx_start + (4 + self.n_fx_ext) * K].view(B, K, self.n_fx_ext)
            feat.append(ext)
            hcost, hplay, hpres = hand
            energy = (o[:, self.bt_energy] * 3).round()
            budget = energy.unsqueeze(1) + (ext[..., 1] * 3).round()
            starved = hpres & ~hplay & (hcost > 0) & (hcost > energy.unsqueeze(1))
            can = (starved.unsqueeze(1) & (hcost.unsqueeze(1) <= budget.unsqueeze(-1))).float()
            feat.append(torch.stack([can.sum(-1) / 3, (can * hcost.unsqueeze(1)).sum(-1) / 5, budget.clamp(0, 6) / 3], -1))
        else:
            feat.append(torch.zeros(B, K, 3, device=o.device))
        return torch.cat(feat, -1) * on.unsqueeze(-1), torch.cat(ctx, -1)

    def _rest_feats(self, o):
        r = o[:, self.run_start:self.run_start + 9]
        hp, mhp, floor = r[:, 0] * 100, (r[:, 1] * 100).clamp(min=1), r[:, 4] * 55
        miss = (mhp - hp).clamp(min=0) / mhp
        heal = torch.minimum(miss, torch.full_like(miss, 0.3))
        pre_boss = ((floor.round() % 17) == 15).float()
        f = torch.stack([r[:, 2], miss, heal / 0.3, 1 - heal / 0.3, hp / 100, mhp / 100, r[:, 4], pre_boss], -1)
        return f * (o[:, self.screen_start + 7] > 0.5).float().unsqueeze(1)

    def _map_feats(self, o):
        B = o.shape[0]
        ar = torch.arange(B, device=o.device)
        ms = self.map_start
        ny_f = (o[:, ms + 8] * 16).round()
        on = ((o[:, self.screen_start + 5] > 0.5) & (ny_f >= 0) & (ny_f <= 14)).float()
        ny = ny_f.clamp(0, 14).long()
        rooms = o[:, ms + 9:ms + 9 + 1050].view(B, 15, 7, 10)[ar, ny]
        burn = o[:, ms + 1479:ms + 1584].view(B, 15, 7)[ar, ny].unsqueeze(-1)
        route = o[:, self.route_start:self.route_start + 1365].view(B, 15, 7, 13)[ar, ny]
        r = o[:, self.run_start:self.run_start + 13]
        g = r[:, 3:4].unsqueeze(1)
        prod = torch.cat([g * rooms[..., 0:1], g * route[..., 0:1], g * route[..., 1:2],
                          r[:, 2:3].unsqueeze(1) * (rooms[..., 3:4] + burn)], -1)
        return torch.cat([rooms, burn, route, prod], -1) * on.view(B, 1, 1)               # [B,7,28]

    def _deck_feats(self, ids, grp, valid):
        deck_m = valid & (grp == G["deck"])
        deck_mf = deck_m.float()
        deck_sz = deck_mf.sum(1, keepdim=True)
        d_attr = self.card_attr[ids].float()
        type_cnt = (d_attr[..., :6] * deck_mf.unsqueeze(-1)).sum(1) / 15.0
        raw_cost = (d_attr[..., 18] * 3.0).round()
        is_x = d_attr[..., 19] > 0.5
        playable_c = deck_m & (~is_x) & (d_attr[..., :3].sum(-1) > 0.5)
        cost_hist = torch.stack([(playable_c & (raw_cost == 0)).float().sum(1) / 15.0,
                                 (playable_c & (raw_cost == 1)).float().sum(1) / 15.0,
                                 (playable_c & (raw_cost == 2)).float().sum(1) / 15.0,
                                 (playable_c & (raw_cost >= 3)).float().sum(1) / 15.0,
                                 (deck_m & is_x).float().sum(1) / 5.0], -1)
        upg_frac = ((ids & 1).float() * deck_mf).sum(1, keepdim=True) / deck_sz.clamp(min=1.0)
        n_off = (valid & (grp == G["reward"])).float().sum(1, keepdim=True) / 4.0
        cid = ids >> 1
        same = (cid.unsqueeze(2) == cid.unsqueeze(1)) & deck_m.unsqueeze(1)          # [B,L,L]: token i vs deck card j
        n_cop = same.sum(-1).float()
        cop = torch.stack([(n_cop / 4.0).clamp(max=2.0), (n_cop > 0).float()], -1)    # [B,L,2]
        return torch.cat([deck_sz / 30.0, type_cnt, cost_hist, upg_frac, n_off], -1), cop

    # ------------------------------------------------------------------ forward
    def forward(self, obs, tok, tokf, mask, in_battle, max_len: int | None = None, return_extra: bool = False):
        B = obs.shape[0]
        dev = obs.device
        valid = tok[..., 0] > 0
        Lmax = max(int(valid.sum(1).max().item()) if valid.any() else 1, 1) if max_len is None else max(int(max_len), 1)
        tok, tokf, valid = tok[:, :Lmax], tokf[:, :Lmax], valid[:, :Lmax]
        ids = tok[..., 0].long()
        grp = tok[..., 1].long()
        slt = tok[..., 2].long().clamp(max=MAX_SLOT - 1)
        if not torch.is_autocast_enabled(dev.type):
            obs, tokf = obs.float(), tokf.float()
        # ---- encoder (as PolicyNetV2) ----
        x_in = obs.index_select(1, self.obs_keep) if self.obs_drop else obs
        gtok = self.obs_mlp(x_in).unsqueeze(1)
        mon = obs[:, self.mon_start:self.mon_start + 5 * self.mon_stride].view(B, 5, self.mon_stride)
        mon_alive = mon[..., 1] > 0.5
        mon_present = mon_alive | (mon[..., self.mon_halfdead_off] > 0.5) if self.mon_halfdead else mon_alive
        mtok = self.mon_proj(mon) + self.mon_slot.weight.unsqueeze(0)
        attr_tbl = self.attr_proj(self.card_attr)
        if self.upgrade_delta:
            attr_tbl = attr_tbl + self.upg_proj(self.upg_delta)
        ctok = self.card_emb(ids) + self.group_emb(grp) + self.slot_emb(slt) + self.tokf(tokf) + attr_tbl[ids]
        x = torch.cat([gtok, mtok, ctok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), ~mon_present, ~valid], 1)
        for blk in self.blocks:
            x = blk(x, pad)
        x = self.ln_f(x)
        gctx, mctx, cctx = torch.split(x, [1, 5, Lmax], 1)
        gctx = gctx.squeeze(1)
        cmean = (cctx * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        mal = mon_present.unsqueeze(-1).float()
        mmean = (mctx * mal).sum(1) / mal.sum(1).clamp(min=1)
        h = self.trunk(torch.cat([gctx, cmean, mmean], -1))

        # ---- token lookup: which token each action points at ----
        with torch.no_grad():
            key = torch.where(valid, grp * MAX_SLOT + slt, -1)
            lut = torch.full((B, E.N_GROUPS * MAX_SLOT), -1, dtype=torch.long, device=dev)
            pos = torch.arange(Lmax, device=dev).expand(B, Lmax)
            lut.scatter_(1, key.clamp(min=0), torch.where(valid, pos, -1))
            akey = self.a_group.clamp(min=0) * MAX_SLOT + self.a_slot
            tpos = lut[:, akey]                                                       # [B,A]
            has = (tpos >= 0) & (self.a_group >= 0).unsqueeze(0)
            hpos = lut[:, self.hand_key:self.hand_key + 10]
        o = obs.float()
        hf = torch.gather(tokf, 1, hpos.clamp(min=0).unsqueeze(-1).expand(-1, -1, tokf.shape[-1])).float()
        hand = ((hf[..., 0] * 3).round(), hf[..., 2] > 0.5, hpos >= 0)
        cf, cctx3 = self._cand_feats(o, mask, hand)                                   # [B,75,n_cf], [B,n_ctx]
        deck_f, cop = self._deck_feats(ids, grp, valid)
        r = o[:, self.run_start:self.run_start + 13]
        boss = o[:, self.run_start + 13:self.run_start + 13 + self.n_boss]
        rel = o[:, self.relic_start:self.relic_start + self.n_relics]
        fl, act = r[:, 4] * 55.0, r[:, 5:9].argmax(1).float() + 1.0
        to_boss = ((17.0 * act - 1.0).clamp(max=55.0) - fl).clamp(min=0.0) / 17.0
        sel = torch.cat([o[:, self.cs_start:self.cs_start + 9], o[:, self.bt_sel_start:self.bt_sel_start + self.bt_sel_len]], -1)
        gx = torch.cat([cctx3, o[:, self.screen_start:self.screen_start + self.n_screen], self._rest_feats(o), deck_f, r,
                        to_boss.unsqueeze(1), (rel.sum(1, keepdim=True) / 20.0).clamp(max=2.0), sel, boss, rel], -1)
        dt = h.dtype
        glob = (self.u_h(h) + self.u_gx(gx.to(dt))).unsqueeze(1)                     # [B,1,H]

        # tokens: context + static attributes + upgrade delta + copies in deck, gathered per action
        ta = torch.cat([self.card_attr[ids].float(), self.upg_delta[ids].float(), cop], -1)
        tv = self.u_tok(cctx) + self.u_attr(ta.to(dt))                               # [B,L,H]
        Hd = tv.shape[-1]
        tokv = torch.gather(tv, 1, tpos.clamp(min=0).unsqueeze(-1).expand(-1, -1, Hd)) * has.unsqueeze(-1).to(dt)

        # card plays: target monster (untargeted cards: monster mean on target slot 0)
        mv = self.u_mon(mctx) * mon_alive.unsqueeze(-1).to(dt)                         # [B,5,H]
        h_ids = torch.gather(ids, 1, hpos.clamp(min=0))
        untgt = (self.card_attr[h_ids, 25] < 0.5) & (hpos >= 0)                        # [B,10]
        mm = self.u_mon(mmean).unsqueeze(1).unsqueeze(1)                               # [B,1,1,H]
        play = mv.unsqueeze(1).expand(B, 10, 5, Hd)
        t0 = torch.zeros(1, 1, 5, 1, device=dev, dtype=torch.bool)
        t0[0, 0, 0, 0] = True
        play = torch.where(untgt.view(B, 10, 1, 1) & t0, mm.expand(B, 10, 5, Hd), play).reshape(B, 50, Hd)
        potv = self.u_pot(o[:, self.pot_start:self.pot_start + 5 * N_POT].view(B, 5, N_POT).to(dt))   # [B,5,H]
        pot_use = (potv.unsqueeze(2) + mv.unsqueeze(1)).reshape(B, 25, Hd)
        candv = self.u_cand(cf.to(dt))                                                 # [B,75,H]
        mapv = self.u_map(self._map_feats(o).to(dt))                                   # [B,7,H]
        nw = o[:, self.neow_start:self.neow_start + 108].view(B, 4, 27)
        neowv = self.u_neow(nw.to(dt))                                                 # [B,4,H] (0 off Neow)
        orel = self.u_orel(o[:, self.orel_start:self.orel_start + 3 * (self.n_relics + 1)].view(B, 3, -1).to(dt))
        opot = self.u_opot(o[:, self.opot_start:self.opot_start + 5 * (N_POT + 1)].view(B, 5, -1).to(dt))
        boss_scr = (o[:, self.screen_start + 3] > 0.5).to(dt).view(B, 1, 1)
        z = lambda n: tokv.new_zeros(B, n, Hd)
        choice = (F.pad(mapv, (0, 0, 0, 3)) + F.pad(neowv, (0, 0, 0, 6)) + F.pad(orel * boss_scr, (0, 0, 0, 7)))
        spec = torch.cat([play + candv[:, :50], pot_use + candv[:, 50:75], potv, z(1),     # 0..80
                          z(96 + 1), choice, z(1), z(20), orel, z(1), opot, z(1),            # 81..218
                          z(7), orel, opot[:, :3], z(2)], 1)                                 # 219..233
        pre = self.act_emb.weight.to(dt).unsqueeze(0) + glob + tokv + spec                    # [B,A,H]
        logits = self.act_mlp(pre).squeeze(-1).float().masked_fill(~mask, -1e9)

        extra = {}
        if self.value_bins > 0:
            vl = torch.where(in_battle.unsqueeze(-1), self.v_combat(h).float(), self.v_macro(h).float())
            value = torch.softmax(vl, -1) @ self.v_centers
            extra["v_logits"] = vl
        else:
            value = torch.where(in_battle, self.v_combat(h).squeeze(-1).float(), self.v_macro(h).squeeze(-1).float())
        if not return_extra:
            return logits, value
        if self.aux_heads > 0:
            extra["aux"] = self.aux(h).float()
        return logits, value, extra
