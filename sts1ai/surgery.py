"""Output-preserving checkpoint surgery (AlphaDefect: zero-initialised extensions).

When the observation gains new blocks, the first obs layer gets new input columns. Old columns are
copied by block name, new ones start at zero, so a loaded checkpoint behaves exactly as before and
training then learns to use the new inputs. Other shape changes copy the overlapping slice.
"""
from __future__ import annotations

import os
import re

import torch

# output projections of a transformer block (attention out_proj, feed-forward second linear)
_GROWN_OUT = re.compile(r"^blocks\.(\d+)\.(attn\.out_proj|ff\.2)\.(weight|bias)$")
_INTERLEAVE_ZERO = re.compile(r"^blocks\.(\d+)\.(attn\.out_proj|ff\.2|attn_gate)\.(weight|bias)$")


def _obs_column_map(old_layout, new_layout):
    """list of (old_start, new_start, length) for blocks present in both layouts."""
    old = {name: (start, length) for name, start, length in old_layout}
    out = []
    for name, start, length in new_layout:
        if name in old:
            os_, ol = old[name]
            n = min(ol, length)
            if n > 0:
                out.append((os_, start, n))
    return out


def slim_layout(layout, drop):
    """Layout of the obs_mlp input when the blocks in `drop` are left out (starts compacted)."""
    out, pos = [], 0
    for name, start, length in layout:
        if name in drop:
            continue
        out.append((name, pos, length))
        pos += length
    return out


_END_ROWS = {"time_warp.weight", "next_dmg_head.weight", "next_div_head.weight",
             "next_threat_head.weight", "te_haste_head.weight", "combo_active_head.weight"}
_CAND_ROWS = {"cand.0.weight", "cand.0.bias", "cand_card.weight", "cand_potion.weight",
              "cand_fx_ext.weight", "cand_unlock.weight", "cand_dmg_head.weight",
              "cand_stance_ext.weight", "cand_threat_head.weight", "cand_combat_ext.weight",
              "cand_combo.weight"}
_CAND_H_KEYS = {"cand_h.weight", "cand_h.bias", "cand_end.weight"}


def _expand_candidate(name, src, dst):
    # dst has model initialization for parameters, zeros for optimizer moments.
    if name == "cand.2.weight" and src.shape == (1, 64) and dst.shape == (1, 128):
        dst[:, :64] = src
        dst[:, 64:] = 0
    elif name == "cand_end.weight" and src.dim() == 2 and dst.dim() == 2 and src.size(0) == dst.size(0) == 1 and dst.size(1) == src.size(1) + 16:
        c0 = src.size(1)
        dst[:, :c0] = src
        dst[:, c0:] = 0
    elif name in ("cand_h.weight", "cand_h.bias") and src.shape[1:] == dst.shape[1:] and src.size(0) == 16 and dst.size(0) == 32:
        dst[:16] = src
    elif name == "cand.0.weight" and src.dim() == 2 and dst.dim() == 2 and src.size(0) in (64, 128) and dst.size(0) in (64, 128) and dst.size(0) >= src.size(0) and dst.size(1) - src.size(1) in (0, 16):
        r0, c0 = src.size(0), src.size(1)
        dst[:r0, :c0] = src
        if dst.size(1) > c0:
            dst[:r0, c0:] = 0
    elif (name in (_CAND_ROWS - {"cand.0.weight"}) | _END_ROWS and src.shape[1:] == dst.shape[1:]
          and src.size(0) == 64 + (name in _END_ROWS) and dst.size(0) == src.size(0) + 64):
        dst[:64] = src[:64]
        if name in _END_ROWS:
            dst[-1] = src[-1]
    else:
        raise ValueError(f"Unsupported Candidate migration {name}: {src.shape} -> {dst.shape}")
    return dst


def expand_candidate_moments(net, opts, old):
    """Only width changes. Parameters retain their optimizer group and position."""
    for name, p in net.named_parameters():
        for opt in opts:
            if p not in opt.state:
                continue
            state = opt.state[p]
            for key, value in state.items():
                if not torch.is_tensor(value) or key == "step":
                    continue
                if value.shape != old[name].shape:
                    raise ValueError(f"Unexpected optimizer state shape for {name}/{key}")
                if value.shape != p.shape:
                    state[key] = _expand_candidate(name, value, value.new_zeros(p.shape))


def adapt_state(net, state, old_layout=None, new_layout=None, obs_key="obs_mlp.0.weight", break_sym=False):
    """Return (state_dict for net, list of changed keys). break_sym: apply the Net2Net clone symmetry break
    (training resume only, see _break_clone_symmetry; evaluation / live / teacher loads keep the weights as saved)."""
    own = net.state_dict()
    out, changed = {}, []
    resize_cand = (("cand.2.weight" in state and "cand.2.weight" in own
                    and state["cand.2.weight"].shape != own["cand.2.weight"].shape)
                   or ("cand_h.weight" in state and "cand_h.weight" in own
                       and state["cand_h.weight"].shape != own["cand_h.weight"].shape))
    # Interleaved depth growth (e.g. 3 -> 5: [old0, new1, old1, new3, old2], LLaMA-Pro style):
    # Remap old blocks 0/1/2 -> 0/2/4, copy 0 -> 1 and 2 -> 3 with out_proj/ff.2/attn_gate zeroed so
    # the new interleaved blocks start as exact identity maps (bit-identical at step 0) with trained features.
    interleave_new = set()
    if (getattr(net, "depth_grow", None) == "interleave" and hasattr(net, "blocks")
            and len(net.blocks) == 5
            and any(s.startswith("blocks.2.") for s in state)
            and not any(s.startswith("blocks.3.") for s in state)):
        remapped = {}
        old_to_new = {0: 0, 1: 2, 2: 4}
        copy_src = {1: 0, 3: 2}   # new1 <- copy old0, new3 <- copy old2 (adjacent preceding block)
        for k, v in state.items():
            if k.startswith("blocks."):
                parts = k.split(".", 2)
                bi = int(parts[1])
                if bi in old_to_new:
                    remapped[f"blocks.{old_to_new[bi]}.{parts[2]}"] = v
            else:
                remapped[k] = v
        for new_i, src_old in copy_src.items():
            pref_old = f"blocks.{src_old}."
            for k, v in state.items():
                if k.startswith(pref_old):
                    nk = f"blocks.{new_i}.{k[len(pref_old):]}"
                    if nk in own and own[nk].shape == v.shape:
                        remapped[nk] = torch.zeros_like(v) if _INTERLEAVE_ZERO.match(nk) else v.clone()
                        interleave_new.add(nk)
        state = remapped
        changed.append("blocks.0/1/2 -> 0/2/4; blocks.1/3 (new, interleave: copy 0/2, zero out)")
    # Modality-specific FFN on the final block: clone existing ln2 & ff into global/monster branches (bit-identical KL=0)
    mod_cloned = set()
    if getattr(net, "last_block_modality_ffn", False) and hasattr(net, "blocks"):
        li = len(net.blocks) - 1
        pref = f"blocks.{li}."
        if any(k.startswith(f"{pref}ff_global.") for k in own) and not any(k.startswith(f"{pref}ff_global.") for k in state):
            for branch in ("global", "monster"):
                for sub in ("ln2.weight", "ln2.bias", "ff.0.weight", "ff.0.bias", "ff.2.weight", "ff.2.bias"):
                    src_k = pref + sub
                    dst_k = pref + sub.replace("ln2.", f"ln2_{branch}.").replace("ff.", f"ff_{branch}.")
                    if src_k in state and dst_k in own and state[src_k].shape == own[dst_k].shape:
                        out[dst_k] = state[src_k].to(own[dst_k].dtype).clone()
                        mod_cloned.add(dst_k)
            if mod_cloned:
                changed.append(f"last_mod_ffn: cloned {pref}ln2/ff -> global & monster ({len(mod_cloned)} tensors)")
    for k, v in own.items():
        if k in mod_cloned:
            continue
        if k in interleave_new:
            out[k] = state[k].to(v.dtype)
            continue
        if k not in state:
            m = _GROWN_OUT.match(k)
            if m and not any(s.startswith(f"blocks.{m.group(1)}.") for s in state):
                # depth growth: a whole new pre-LN residual block -> zero its two output projections so the
                # block is the identity at load (outputs bit-identical); in_proj / ff.0 keep their random init
                out[k] = torch.zeros_like(v)
                changed.append(f"{k} (new, zeroed: grown block)")
                continue
            out[k] = v
            changed.append(f"{k} (new)")
            continue
        sv = state[k].to(v.dtype)
        if sv.shape == v.shape:
            out[k] = sv
            continue
        if resize_cand and (k in _CAND_ROWS or k in _END_ROWS or k in _CAND_H_KEYS or k == "cand.2.weight"):
            out[k] = _expand_candidate(k, sv, v.clone())
            changed.append(f"cand_width: {k}")
            continue
        changed.append(f"{k} {tuple(sv.shape)}->{tuple(v.shape)}")
        if k == obs_key and old_layout and new_layout:
            drop = getattr(net, "obs_drop", ())
            nl = slim_layout(new_layout, drop) if drop else new_layout
            # the old net may have been slim (same drop list) or read the full observation
            ol = old_layout
            if drop and sv.shape[1] == sum(x[2] for x in slim_layout(old_layout, drop)):
                ol = slim_layout(old_layout, drop)
            # old rows: columns moved by block name, new input columns zero; new rows (a wider first hidden
            # layer = new neurons) keep their random init so they are alive
            w = v.clone()
            r0 = min(sv.shape[0], v.shape[0])
            w[:r0] = 0
            for os_, ns, n in _obs_column_map(ol, nl):
                w[:r0, ns:ns + n] = sv[:r0, os_:os_ + n]
            out[k] = w
            continue
        if v.dim() == 2:
            # widening W[out, in]: old block copied; new input columns of OLD rows zero (old neurons' outputs
            # unchanged); new rows = new neurons keep their random init (alive). Covers entry layers (new rows),
            # middle layers (both) and exit layers / heads (new columns only: zero -> output bit-identical).
            # (Zeroing new rows too would leave a new neuron with zero in- and out-weights: no gradient ever.)
            w = v.clone()
            r0, c0 = min(sv.shape[0], v.shape[0]), min(sv.shape[1], v.shape[1])
            w[:r0, c0:] = 0
            w[:r0, :c0] = sv[:r0, :c0]
            out[k] = w
            continue
        # other ranks: copy the overlapping slice, keep init elsewhere (1-D: new biases / norms of new units)
        w = torch.zeros_like(v) if v.dim() > 1 else v.clone()
        sl = tuple(slice(0, min(a, b)) for a, b in zip(sv.shape, v.shape))
        w[sl] = sv[sl]
        out[k] = w
    if getattr(net, "widen_init", "zero") == "net2net":
        changed += _net2net(net, out, state)
        if break_sym:
            changed += _break_clone_symmetry(net, out)
    loop_init = str(getattr(net, "loop_init", ""))
    if getattr(net, "loop_n", 0) > 0 and loop_init.startswith("from:") \
            and not any(k.startswith("loop_blk.") for k in state):
        # transplant (2026-12-07 loop4): all loop params (block, gates, pass embeddings, injection) from another run's
        # checkpoint (its training weights; same for model and EMA), e.g. a loop run that branched off an older trunk
        src_path = loop_init[len("from:"):]
        src = torch.load(src_path, map_location="cpu", weights_only=False)["model"]
        n = 0
        for k in out:
            if k.startswith("loop_"):
                if k not in src or src[k].shape != out[k].shape:
                    raise ValueError(f"loop_init from: {k} missing or shape mismatch in {src_path}")
                out[k] = src[k].to(out[k].dtype).clone()
                n += 1
        changed.append(f"loop_ <- {os.path.basename(src_path)} ({n} tensors)")
    elif getattr(net, "loop_n", 0) > 0 and loop_init == "copy_last" \
            and not any(k.startswith("loop_blk.") for k in state):
        # upcycle: the new loop block starts as a copy of the last trained block (its gates are 0, so the
        # net is unchanged at load; once a gate opens the block already computes something meaningful)
        src = f"blocks.{len(net.blocks) - 1}."
        for k in out:
            if k.startswith("loop_blk."):
                out[k] = out[src + k[len("loop_blk."):]].clone()
        changed.append(f"loop_blk <- {src[:-1]} (copy)")
    return out, changed


def _net2net(net, out, state, noise=0.01, seed=0):
    """Net2WiderNet (Chen et al. 2016) on top of the zero/random fill above: each new hidden unit j copies the
    in-weights (row + bias) of an old unit g(j), plus small noise to break the symmetry; every consumer's column
    of g(j) is split evenly over the unit and its copies. Without the noise the outputs are unchanged; with it
    they change by O(noise). Deterministic (fixed seed) so model and EMA get the same split."""
    from sts1ai.model import widen_groups
    gen = torch.Generator().manual_seed(seed)
    msgs = []
    for prod, cons in widen_groups(net):
        k = prod + ".weight"
        if k not in state or k not in out:
            continue
        r0, R = state[k].shape[0], out[k].shape[0]
        if R <= r0:
            continue
        n = R - r0
        g = torch.cat([torch.randperm(r0, generator=gen) for _ in range((n + r0 - 1) // r0)])[:n]
        W = out[k]
        cnt = (1 + torch.bincount(g, minlength=r0)).to(W.device, W.dtype)   # copies per old unit, incl. itself
        g = g.to(W.device)
        W[r0:] = W[g]
        std = W[:r0].std(dim=1, keepdim=True)[g]
        W[r0:] += noise * std * torch.randn(W[r0:].shape, generator=gen).to(W.device, W.dtype)
        if prod + ".bias" in out:
            out[prod + ".bias"][r0:] = out[prod + ".bias"][g]
        for c in cons:
            kc = c + ".weight"
            if kc not in out:
                continue
            Wc = out[kc]
            if Wc.shape[1] != R:
                continue
            Wc[:, :r0] = Wc[:, :r0] / cnt
            Wc[:, r0:] = Wc[:, g]
        msgs.append(f"{prod} +{n} units (net2net split, consumers {', '.join(cons)})")
    return msgs


def _break_clone_symmetry(net, out, scale=0.20, seed=12345, prod_thresh=0.95, cons_thresh=0.15):
    """Zero-sum antisymmetric consumer perturbation for Net2WiderNet clone pairs.

    With equal 50/50 consumer splits, cloned neurons receive nearly identical upstream gradients (c^T g)
    and stay twin-locked (cos > 0.999 after 70M+ steps). Adding +delta to the parent column and -delta to
    the clone column preserves the forward pass up to O(scale * |a_old - a_new|) (KL ~ 2.5e-5) while giving
    opposite downstream gradients from step 1. Idempotent: only touches consumers whose twin-column relative
    L2 is still below cons_thresh (a 2nd resume changes nothing). Deterministic (fixed seed) so model and
    EMA get the same perturbation.
    """
    from sts1ai.model import widen_groups
    gen = torch.Generator().manual_seed(seed)
    # Detect all twin-locked groups BEFORE modifying any consumer (so perturbing obs_mlp.2 as consumer of
    # obs_mlp.0 does not hide obs_mlp.2's own twins from obs_mlp.4).
    detected = []
    for prod, cons in widen_groups(net):
        kw = prod + ".weight"
        if kw not in out:
            continue
        W = out[kw].float()
        R = W.shape[0]
        if R < 64 or R % 2 != 0:
            continue
        half = R // 2
        a = W[:half] / W[:half].norm(dim=1, keepdim=True).clamp(min=1e-8)
        b = W[half:] / W[half:].norm(dim=1, keepdim=True).clamp(min=1e-8)
        mx, idx = (b @ a.T).max(dim=1)
        twin_mask = mx > prod_thresh
        n_twins = int(twin_mask.sum().item())
        if n_twins < half // 2:
            continue
        locked_cons = []
        for c in cons:
            kc = c + ".weight"
            if kc not in out or out[kc].shape[1] != R:
                continue
            Wc = out[kc].float()
            co = Wc[:, :half][:, idx]
            cn = Wc[:, half:]
            crel = ((cn - co).norm(dim=0) / co.norm(dim=0).clamp(min=1e-8))[twin_mask].mean().item()
            if crel < cons_thresh:
                locked_cons.append(c)
        if locked_cons:
            detected.append((prod, locked_cons, half, idx, twin_mask, n_twins))
    msgs = []
    for prod, locked_cons, half, idx, twin_mask, n_twins in detected:
        R = half * 2
        for c in locked_cons:
            kc = c + ".weight"
            Wc = out[kc].clone()
            col_std = Wc[:, :half].float().std(dim=0, keepdim=True)
            delta = (scale * col_std[:, idx] * torch.randn((Wc.shape[0], half), generator=gen).to(Wc.device)).to(Wc.dtype)
            delta = delta * twin_mask.to(Wc.device, Wc.dtype).unsqueeze(0)
            Wc[:, half:] -= delta
            Wc[:, :half].scatter_add_(1, idx.to(Wc.device).unsqueeze(0).expand(Wc.shape[0], -1), delta)
            out[kc] = Wc
        msgs.append(f"{prod} symbreak ({n_twins} twins, scale={scale}, consumers {', '.join(locked_cons)})")
    return msgs


def load_net(net, state, old_layout=None, new_layout=None, break_sym=False):
    sd, changed = adapt_state(net, state, old_layout, new_layout, break_sym=break_sym)
    net.load_state_dict(sd)
    return changed
