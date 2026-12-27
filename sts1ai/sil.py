"""Experimental positive-only replay of the original lethal encounter."""
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F


def target_step(target, prev, cur, terminal, won, invalid):
    """None outside target. 0 continues, 1 commits, -1 discards."""
    if not prev["in_battle"] or target != (prev["floor"], prev["encounter"]):
        return None
    if invalid or (terminal and not won):
        return -1
    if won or any(cur[k] > prev[k] for k in ("battles_won", "bosses_won")):
        return 1
    if not cur["in_battle"] or target != (cur["floor"], cur["encounter"]):
        return -1
    return 0


class SILBuffer:
    def __init__(self, capacity=32768, seed=1):
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("SIL capacity must be positive")
        self.rng = np.random.default_rng(seed)
        self.pending = {}
        self.pool = deque()
        self.size = self.wins_committed = self.losses_discarded = 0
        self.steps_trained = self.fresh_budget = 0
        self.low_prob = self.high_conf = self.observed = 0
        self.hp_sum = self.deck_sum = 0

    def ingest(self, buf):
        # Events are (rollout step, global env, seed, status, start HP, deck size).
        events = sorted(buf.sil_events)
        if not events:
            self.pending.clear()
            return
        t, j = np.array([e[:2] for e in events]).T
        idx = tuple(torch.as_tensor(x, device=buf.obs.device) for x in (t,j))
        def fetch(x):
            return x[idx].detach().cpu().numpy()
        arrays = [fetch(x) for x in (buf.obs, buf.tok, buf.tokf, buf.mask, buf.act)]
        lengths = buf.tok_len[t,j].copy()
        lp, top = fetch(buf.logp_old), fetch(buf.sil_top)
        for n,(step,col,seed,status,hp,deck) in enumerate(events):
            item = self.pending.get(col)
            if item is None or item[0] != seed or item[1] != step:
                item = (seed,step,hp,deck,[])
            chunks = item[4]
            chunks.append(n)
            self.pending[col] = (seed,step+1,item[2],item[3],chunks)
            if status:
                del self.pending[col]
                if status < 0:
                    self.losses_discarded += 1
                else:
                    self._commit(seed,item[2],item[3],chunks,arrays,lengths,lp,top)
        for col,(seed,end,hp,deck,chunks) in list(self.pending.items()):
            if end != buf.obs.shape[0]:
                del self.pending[col]
            else:
                self.pending[col] = (seed,0,hp,deck,self._pack(chunks,arrays,lengths,lp,top))

    @staticmethod
    def _pack(chunks, arrays, lengths, lp, top):
        # Copy only this fight. Never retain an entire rollout via a NumPy view.
        prev = [c for c in chunks if not isinstance(c,int)]
        idx = [c for c in chunks if isinstance(c,int)]
        if idx:
            prev.append(tuple(x[idx] for x in (*arrays,lengths,lp,top)))
        return prev

    def _commit(self,seed,hp,deck,chunks,arrays,lengths,lp,top):
        pieces = self._pack(chunks,arrays,lengths,lp,top)
        data = tuple(np.concatenate(x) for x in zip(*pieces))
        n = len(data[0])
        if n > self.capacity:
            return
        while self.size+n > self.capacity:
            self.size -= len(self.pool.popleft()[1][0])
        self.pool.append((seed,data[:6]))
        self.size += n
        self.fresh_budget = min(self.capacity,self.fresh_budget+n)
        self.wins_committed += 1
        self.hp_sum += hp
        self.deck_sum += deck
        self.observed += n
        self.low_prob += int((data[6] < np.log(.05)).sum())
        self.high_conf += int((data[7] >= .90).sum())

    def sample(self,bs,device,max_reuses=2.0):
        if bs <= 0 or self.size < bs or self.fresh_budget*max_reuses < bs:
            return None
        by_seed = {}
        for seed,data in self.pool:
            by_seed.setdefault(seed,[]).append(data)
        # Equal expected probability per seed, then per battle, then per step.
        groups = list(by_seed.values())
        picks = []
        for i in self.rng.integers(len(groups),size=bs):
            group = groups[i]
            fight = group[self.rng.integers(len(group))]
            picks.append((fight,self.rng.integers(len(fight[0]))))
        lm = max(1,max(int(d[5][j]) for d,j in picks))
        def get(k,dtype):
            x = np.stack([d[k][j,:lm] if k in (1,2) else d[k][j] for d,j in picks])
            return torch.as_tensor(x,device=device,dtype=dtype)
        return (get(0,torch.float32),get(1,torch.long),get(2,torch.float32),
                get(3,torch.bool),get(4,torch.long),torch.ones(bs,dtype=torch.bool,device=device),lm)

    def trained(self,bs,reuses):
        self.steps_trained += bs
        self.fresh_budget = max(0.,self.fresh_budget-bs/reuses)


def imitation_loss(net,batch,amp,cap):
    obs,tok,tokf,mask,act,ib,lm = batch
    with torch.autocast(**amp):
        logits,_ = net(obs,tok,tokf,mask,ib,max_len=lm)
    nll = F.cross_entropy(logits.float().masked_fill(~mask,-torch.inf),act,reduction="none")
    weight = cap/nll.detach().clamp_min(cap)
    return (weight*nll).mean(), nll.detach().mean()

