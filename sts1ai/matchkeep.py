"""Unified live-model Match & Keep! solver (Strategy C + draft_head live scoring + Eruption/Curse ban).

Used identically by:
  - Training workers (via WorkerPool sideband 'mk_probe' -> GPU actor, zero PPO buffer contamination)
  - Evaluation (evaluate.py)
  - Local live real game (live/play.py)
"""
from __future__ import annotations

import numpy as np
import torch


def make_torch_scorer(net, device, rw_card0: int, rw_skip: int):
    """Return scorer(obs, tok, tokf, mask, n_cards) -> list[float] of logit(card_k) - logit(SKIP)."""
    @torch.no_grad()
    def _score(obs_np, tok_np, tokf_np, mask_np, n_cards: int) -> list[float]:
        was_training = net.training
        if was_training:
            net.eval()
        try:
            tk_arr = np.asarray(tok_np, dtype=np.int64)
            tf_arr = np.asarray(tokf_np, dtype=np.float32)
            max_l = max(1, int((tk_arr[:, 0] > 0).sum()))
            nb = (device.type == "cuda")
            o = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)[None]).to(device, non_blocking=nb)
            tk = torch.from_numpy(np.ascontiguousarray(tk_arr[:max_l])[None]).to(device, non_blocking=nb)
            tf = torch.from_numpy(np.ascontiguousarray(tf_arr[:max_l])[None]).to(device, non_blocking=nb)
            mk = torch.from_numpy(np.asarray(mask_np, dtype=bool)[None]).to(device, non_blocking=nb)
            inb = torch.zeros((1,), dtype=torch.bool, device=device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=nb, cache_enabled=False):
                logits, _ = net(o, tk, tf, mk, inb, max_len=max_l)
            idxs = [rw_skip] + [rw_card0 + k for k in range(n_cards)]
            vals = logits[0, idxs].float().cpu().tolist()
            skip_l = vals[0]
            return [vals[1 + k] - skip_l for k in range(n_cards)]
        finally:
            if was_training:
                net.train()
    return _score


def pick_match_keep_pair(state: dict, probe_fn, score_cache: dict[tuple[int, bool], float]) -> tuple[int, int]:
    """Strategy C + live draft_head scoring + 100% Curse/Eruption ban + safe-burn.

    probe_fn(tile_idxs) -> list[float] returns live logit(card) - logit(SKIP) for each revealed tile index.
    """
    tiles = state["tiles"]  # list of (st, cid, is_forbidden, upgraded)
    tries_left = int(state["tries_left"])

    # Score any newly revealed non-forbidden card not yet in score_cache (at most 1-3 cards total per visit!)
    to_query_idxs = []
    to_query_keys = []
    for idx, (st, cid, forb, upg) in enumerate(tiles):
        if st == 1 and not forb:
            key = (int(cid), bool(upg))
            if key not in score_cache and key not in to_query_keys:
                to_query_idxs.append(idx)
                to_query_keys.append(key)
    if to_query_idxs:
        scores = probe_fn(to_query_idxs)
        for key, sc in zip(to_query_keys, scores):
            score_cache[key] = float(sc)

    def card_score(idx: int) -> float:
        st, cid, forb, upg = tiles[idx]
        if st != 1:
            return 0.0
        if forb:
            return -100.0
        return score_cache.get((int(cid), bool(upg)), 0.0)

    # 1. Known WANTED pair (score > 0) -> match highest-score pair immediately
    best_pair = None
    best_pair_sc = 0.0
    n = len(tiles)
    for i in range(n):
        if tiles[i][0] != 1:
            continue
        sc = card_score(i)
        if sc <= best_pair_sc:
            continue
        for j in range(i + 1, n):
            if tiles[j][0] == 1 and tiles[j][1] == tiles[i][1]:
                best_pair_sc = sc
                best_pair = (i, j)
                break
    if best_pair is not None:
        return best_pair

    unseen = [i for i in range(n) if tiles[i][0] == -1]
    seen = [i for i in range(n) if tiles[i][0] == 1]

    # 2. Strategy C: known WANTED single (score > 0) + unseen -> pair (best_wanted, unseen[0]): 0% bad risk!
    best_single = None
    best_single_sc = 0.0
    for i in seen:
        sc = card_score(i)
        if sc > best_single_sc:
            best_single_sc = sc
            best_single = i
    if best_single is not None and unseen:
        return (best_single, unseen[0])

    def find_safe_burn():
        for a in range(len(seen)):
            for b in range(a + 1, len(seen)):
                if tiles[seen[a]][1] != tiles[seen[b]][1]:
                    return (seen[a], seen[b])
        return None

    # Count distinct non-forbidden cards already seen/matched (A20 has 3: Rare/Uncommon/Common).
    # If all 3 have been revealed and none has score > 0 -> model wants NONE of them -> safe-burn immediately!
    seen_non_forb = {tiles[i][1] for i in range(n) if tiles[i][0] != -1 and not tiles[i][2]}

    # 3. Last try with no wanted card, OR all 3 non-forbidden cards already seen & rejected, OR < 2 unseen -> SAFE BURN!
    if tries_left <= 1 or len(seen_non_forb) >= 3 or len(unseen) < 2:
        sb = find_safe_burn()
        if sb is not None:
            return sb

    # 4. Otherwise flip 2 unseen tiles to search for a wanted card
    if len(unseen) >= 2:
        return (unseen[0], unseen[1])
    sb = find_safe_burn()
    if sb is not None:
        return sb
    return (unseen[0], seen[0])


def resolve_match_keep(env, score_fn, debug_log=None) -> list[tuple[int, int]]:
    """Resolve an entire Match & Keep! event on `env` using live `score_fn(obs, tok, tokf, mask, n_cards)`."""
    pairs: list[tuple[int, int]] = []
    score_cache: dict[tuple[int, bool], float] = {}

    def _probe(tile_idxs: list[int]) -> list[float]:
        obs, (tok, tokf), mask = env.match_keep_probe(tile_idxs)
        return score_fn(obs, tok, tokf, mask, len(tile_idxs))

    while env.in_match_keep():
        st = env.match_keep_state()
        i, j = pick_match_keep_pair(st, _probe, score_cache)
        if debug_log is not None:
            debug_log.append((st["tries_left"], (i, j), dict(score_cache), st["tiles"]))
        ok = env.step_match_keep(i, j)
        if not ok:
            break
        pairs.append((i, j))
    return pairs
