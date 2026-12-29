"""Complete episodes for PPO. Only macro actor advantages receive terminal RLOO (with shared-prefix zeroing)."""
from collections import Counter, defaultdict, deque
from types import SimpleNamespace
import numpy as np
import torch


def relative(wins):
    y = np.asarray(wins, np.float32)
    if len(y) < 2 or not np.isin(y, [0, 1]).all():
        raise ValueError("RLOO needs distinct binary outcome lanes")
    return y - (y.sum() - y) / (len(y) - 1)


def shared_prefix_len(parts_list):
    """Count leading macro steps where every lane took the identical (act, n_legal) decision."""
    seqs = []
    for parts in parts_list:
        acts = np.concatenate([p["act"][~p["ib"]] for p in parts])
        nleg = np.concatenate([p["mask"][~p["ib"]].sum(-1) for p in parts])
        seqs.append((acts, nleg))
    min_l = min(len(a) for a, _ in seqs)
    div = 0
    while div < min_l:
        a0, m0 = seqs[0][0][div], seqs[0][1][div]
        if all(a[div] == a0 and m[div] == m0 for a, m in seqs[1:]):
            div += 1
        else:
            break
    return div


def make_lane_credit(parts, c, prefix_zero_macro):
    """Per-step credit array: 0 on shared leading macro prefix, c on macro steps >= prefix_zero_macro."""
    ib = np.concatenate([p["ib"] for p in parts])
    out = np.zeros(len(ib), dtype=np.float32)
    if c == 0.0:
        return out, 0, 0
    m_idx = np.flatnonzero(~ib)
    z = min(prefix_zero_macro, len(m_idx))
    if z < len(m_idx):
        out[m_idx[z:]] = float(c)
    return out, z, len(m_idx) - z


def mix(gae, values, battle, credit, alpha, fatal=None):
    target = gae + values
    adv = gae.copy()
    normal = ~fatal if fatal is not None else np.ones_like(battle, dtype=bool)
    for mask in (battle & normal, (~battle) & normal):
        if mask.sum() > 1:
            a = gae[mask]
            adv[mask] = (a - a.mean()) / (a.std() + 1e-8)
    m_norm = (~battle) & normal
    adv[m_norm] += alpha * credit[m_norm]
    if fatal is not None and fatal.any():
        # Fatal-battle single-fight replays use pure within-group 8-lane RLOO advantage
        # so they never suffer from full-run Critic value scale mismatch (e.g. 5.2 - 9.0 < 0).
        adv[fatal] = credit[fatal]
    return adv, target


class Groups:
    """One collector thread. Tickets have explicit group and lane IDs."""
    def __init__(self, k, age, target):
        if k < 2 or age < 0 or target < 1:
            raise ValueError("invalid episode config")
        self.k, self.age, self.target = k, age, target
        self.active = defaultdict(list)
        self.pending = {}
        self.ready = deque()
        self.steps = 0
        self.stats = Counter()

    def expire(self, u):
        for gid, (start, _) in list(self.pending.items()):
            if u - start > self.age:
                del self.pending[gid]
                self.stats['expired_incomplete'] += 1
        keep = deque()
        for group in self.ready:
            if u - group[0] > self.age:
                self.steps -= group[1]
                self.stats['expired_ready'] += 1
            else:
                keep.append(group)
        self.ready = keep

    def submit(self, meta, parts, start, u):
        invalid = meta['error'] or meta['truncated'] or meta['len'] != sum(len(x['act']) for x in parts)
        if meta['practice']:
            if not invalid and u - start <= self.age:
                self.ready.append((start, meta['len'], [(parts, np.zeros(meta['len'], dtype=np.float32), False)]))
                self.steps += meta['len']
            return
        gid, lane = meta['rloo_ticket']
        if not 0 <= lane < self.k:
            raise ValueError("invalid lane")
        first, lanes = self.pending.setdefault(gid, (start, {}))
        first = min(start, first)
        self.pending[gid] = (first, lanes)
        if lane in lanes:
            raise RuntimeError("duplicate group lane")
        key = (meta['seed'], meta['asc'], meta['dead_seed'], bool(meta.get('fatal_battle', False)))
        lanes[lane] = (key, meta['won'], None if invalid else parts)
        if len(lanes) != self.k:
            return
        del self.pending[gid]
        if len({x[0] for x in lanes.values()}) != 1:
            raise RuntimeError("mixed seed/ascension/source")
        if any(x[2] is None for x in lanes.values()) or u - first > self.age:
            self.stats['invalid_or_stale'] += 1
            return
        assert all(p["_ver"] == first for lane in lanes.values() for p in lane[2])
        self.stats["same_version"] += 1
        ordered = [lanes[i] for i in range(self.k)]
        credit = relative([v[1] for v in ordered])
        has_mix = bool(np.any(credit))
        is_fatal = key[3]
        pref = 0 if is_fatal else (shared_prefix_len([v[2] for v in ordered]) if has_mix else 0)
        eps = []
        for v, c in zip(ordered, credit):
            if is_fatal:
                sz = sum(len(p['act']) for p in v[2])
                carr = np.full(sz, float(c), dtype=np.float32)
            else:
                carr, z_cnt, k_cnt = make_lane_credit(v[2], float(c), pref)
                self.stats['prefix_zeroed_macro'] += z_cnt
                self.stats['prefix_kept_macro'] += k_cnt
            eps.append((v[2], carr, is_fatal))
        count = sum(len(p['act']) for parts, _, _ in eps for p in parts)
        self.ready.append((first, count, eps))
        self.steps += count
        self.stats['groups'] += 1
        self.stats['dead_groups' if key[2] else 'main_groups'] += 1
        self.stats['mixed_groups'] += int(has_mix)

    def ingest(self, b, cols, aux, u):
        self.expire(u)
        with open("/proc/meminfo") as fh:
            avail = next(int(line.split()[1]) for line in fh if line.startswith("MemAvailable:"))
        if avail < 14 * 1024**2:
            raise MemoryError("low host headroom, stopping isolated experiment")
        events = {(m['_t'], m['env']): m for m in b.finished if not m['eval']}
        names = 'obs tok tokf mask act logp_old logp ib boost rew done tok_len'.split()
        if aux:
            names += ['aux_r', 'aux_cut']
        arrays = {}
        for name in names:
            x = getattr(b, name)
            arrays[name] = x.detach().cpu().numpy() if torch.is_tensor(x) else x
        T = b.done.shape[0]
        for j in cols:
            lo = 0
            valid = int((b.versions[:,j] >= 0).sum())
            assert (b.versions[:valid, j] >= 0).all() and (b.versions[valid:, j] == -1).all()
            if self.age == 0:
                assert (b.versions[:valid, j] == u).all()
            for end in [*(np.flatnonzero(b.done[:valid, j]) + 1), valid]:
                if end == lo:
                    continue
                if not self.active[j]:
                    self.active[j] = [int(b.versions[lo, j]), []]
                start, parts = self.active[j]
                assert (b.versions[lo:end, j] == start).all() and u - start in (0, 1)
                parts.append(dict({n: x[lo:end, j].copy() for n, x in arrays.items()}, _ver=start))
                if b.done[end - 1, j]:
                    del self.active[j]
                    meta = events.get((end - 1, j))
                    if meta is not None:
                        self.submit(meta, parts, start, u)
                    else:
                        self.stats['unmatched_cuts'] += 1
                lo = end

    def pop(self, u, device):
        self.expire(u)
        if self.steps < self.target:
            return None
        chunks = []
        credits = []
        fatals = []
        sizes = []
        age = 0
        count = 0
        while count < self.target:
            ver, n, eps = self.ready.popleft()
            age = max(age, u - ver)
            self.steps -= n
            count += n
            for item in eps:
                parts, c = item[0], item[1]
                is_f = bool(item[2]) if len(item) > 2 else False
                chunks.extend(parts)
                sz = sum(len(z['act']) for z in parts)
                sizes.append(sz)
                credits.append(c if isinstance(c, np.ndarray) else np.full(sz, float(c), dtype=np.float32))
                fatals.append(np.full(sz, is_f, dtype=bool))
        out = SimpleNamespace(age=age, sizes=sizes, credit=np.concatenate(credits), fatal=np.concatenate(fatals))
        old = sum(len(c["act"]) for c in chunks if c.pop("_ver") != u)
        print("BATCH", u, "old_fraction", old / count, "steps", count, "counts", dict(self.stats), flush=True)
        spill = count > 200000
        for name in sorted(chunks[0], key=lambda k: k == "obs"):
            if spill and name == "obs":
                import ctypes
                ctypes.CDLL(None).malloc_trim(0)
                print("HOST OBS", count, flush=True)
                x = np.empty((count, *chunks[0][name].shape[1:]), dtype=chunks[0][name].dtype)
                pos = 0
                for c in chunks:
                    part = c.pop(name)
                    x[pos:pos + len(part)] = part
                    pos += len(part)
                    if pos % 32768 < len(part):
                        ctypes.CDLL(None).malloc_trim(0)
                        with open("/proc/meminfo") as fh:
                            avail = next(int(line.split()[1]) for line in fh if line.startswith("MemAvailable:"))
                        if avail < 8 * 1024**2:
                            raise MemoryError("low host headroom during packing")
                out.obs = torch.from_numpy(x)
                continue
            x = np.concatenate([c.pop(name) for c in chunks])
            if name not in ('rew', 'done', 'tok_len', 'aux_r', 'aux_cut'):
                x = torch.from_numpy(x).to(device)
            setattr(out, name, x)
        assert np.array_equal(np.flatnonzero(out.done) + 1, np.cumsum(sizes))
        return out


@torch.no_grad()
def prepare(b, net, amp, pc, compute_advantages, lambda_returns, cut, cut_ch):
    """Refresh V & aux on frozen learner (Mode F: value_only + length-sorted + double-buffered pinned H2D)."""
    dev = b.act.device
    n = len(b.act)
    has_aux = hasattr(b, 'aux_r')
    was = net.training
    net.eval()
    try:
        step = int(pc.get('fresh_v_chunk', 1024))
        use_compact = bool(getattr(net, '_compact_blocks', False))
        if use_compact and not b.obs.is_cuda:
            m = b.obs[:, net.mon_start:net.mon_start + 5 * net.mon_stride].reshape(n, 5, net.mon_stride)
            pres = m[..., 1] > 0.5
            if net.mon_halfdead:
                pres = pres | (m[..., net.mon_halfdead_off] > 0.5)
            lens = b.tok_len.astype(np.int32) + 1 + pres.sum(1).numpy()
            order = np.argsort(lens, kind='stable')
            gpu_ord = torch.from_numpy(order).to(dev)
            cpu_ord = torch.from_numpy(order)
            host = torch.empty((2, step, b.obs.shape[1]), dtype=b.obs.dtype, pin_memory=True)
            copy_stream = torch.cuda.Stream(device=dev)
            ready = [None, None]
            cur_stream = torch.cuda.current_stream(device=dev)
            n_aux = b.aux_r.shape[1] if has_aux else 0
            out_gpu = torch.empty((n, 1 + n_aux), dtype=torch.float32, device=dev)
            for i in range(0, n, step):
                sl = slice(i, min(i + step, n))
                cpu_i = order[sl]
                j = gpu_ord[sl]
                lm = max(1, int(b.tok_len[cpu_i].max()))
                mv = int(lens[cpu_i].max())
                k = (i // step) % 2
                if ready[k] is not None:
                    ready[k].synchronize()
                buf = host[k, :sl.stop - sl.start]
                torch.index_select(b.obs, 0, cpu_ord[sl], out=buf)
                with torch.cuda.stream(copy_stream):
                    x = buf.to(dev, non_blocking=True)
                    ready[k] = copy_stream.record_event()
                cur_stream.wait_event(ready[k])
                x.record_stream(cur_stream)
                with torch.autocast(**amp):
                    _, val, ex = net(x.float(), b.tok[j, :lm].long(), b.tokf[j, :lm].float(),
                                     None, b.ib[j], max_len=lm, max_valid=mv, return_extra=True, value_only=True)
                out_gpu[j, 0] = val.float()
                if has_aux:
                    out_gpu[j, 1:] = ex['aux'].float()
            arr = out_gpu.cpu().numpy()
            v = arr[:, 0]
            aux = arr[:, 1:] if has_aux else None
        else:
            v = np.empty(n, np.float32)
            aux = np.empty_like(b.aux_r) if has_aux else None
            for i in range(0, n, step):
                j = slice(i, i + step)
                lm = max(1, int(b.tok_len[j].max()))
                with torch.autocast(**amp):
                    _, val, ex = net(b.obs[j].to(dev).float(), b.tok[j, :lm].long(), b.tokf[j, :lm].float(),
                                     None, b.ib[j], max_len=lm, return_extra=True, value_only=True)
                v[j] = val.float().cpu().numpy()
                if has_aux:
                    aux[j] = ex['aux'].float().cpu().numpy()
    finally:
        net.train(was)
    ib = b.ib.cpu().numpy()
    N = len(b.sizes)
    col = np.repeat(np.arange(N), b.sizes)
    row = np.arange(n) - np.repeat(np.cumsum(b.sizes) - b.sizes, b.sizes)
    def pad(x):
        p = np.zeros((max(b.sizes), N, *x.shape[1:]), dtype=x.dtype)
        p[row, col] = x
        return p
    done = pad(b.done)
    gae = compute_advantages(pad(b.rew), done, pad(v), pad(ib), np.zeros(N, np.float32),
        pc['gae_lambda'], pc['gae_lambda_combat'], pc.get('gae_lambda_combat_cross'))[row, col]
    fatal = getattr(b, 'fatal', None)
    adv, ret = mix(gae, v, ib, b.credit, float(pc['rloo_alpha_macro']), fatal=fatal)
    b.adv = torch.from_numpy(adv).to(dev)
    b.ret = torch.from_numpy(ret).to(dev)
    b.fatal_t = torch.from_numpy(fatal).to(dev) if fatal is not None else torch.zeros(n, dtype=torch.bool, device=dev)
    b.macro_changed = int(np.count_nonzero(b.credit[~ib]))
    if has_aux:
        lam = [pc.get('aux_lambda', .99)] * 2 + [pc.get('aux_lambda_dmg', .95)]
        y = lambda_returns(pad(b.aux_r), done, pad(aux), np.zeros((N, aux.shape[1]), np.float32),
                           lam, pad(b.aux_cut & cut), cut_ch)[row, col]
        b.aux_target = torch.from_numpy(y).to(dev)
