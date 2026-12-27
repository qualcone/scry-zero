"""Complete episodes for PPO. Only macro actor advantages receive terminal RLOO."""
from collections import Counter, defaultdict, deque
from types import SimpleNamespace
import numpy as np
import torch


def relative(wins):
    y = np.asarray(wins, np.float32)
    if len(y)<2 or not np.isin(y, [0,1]).all():
        raise ValueError("RLOO needs distinct binary outcome lanes")
    return y - (y.sum()-y)/(len(y)-1)


def mix(gae, values, battle, credit, alpha):
    target = gae + values
    adv = gae.copy()
    for mask in (battle, ~battle):
        if mask.sum()>1:
            a = gae[mask]
            adv[mask] = (a-a.mean())/(a.std()+1e-8)
    adv[~battle] += alpha*credit[~battle]
    return adv,target


class Groups:
    """One collector thread. Tickets have explicit group and lane IDs."""
    def __init__(self, k, age, target):
        if k<2 or age<0 or target<1:
            raise ValueError("invalid episode config")
        self.k,self.age,self.target = k,age,target
        self.active = defaultdict(list)
        self.pending = {}
        self.ready = deque()
        self.steps = 0
        self.stats = Counter()

    def expire(self,u):
        for gid,(start,_) in list(self.pending.items()):
            if u-start>self.age:
                del self.pending[gid]
                self.stats['expired_incomplete']+=1
        keep = deque()
        for group in self.ready:
            if u-group[0]>self.age:
                self.steps-=group[1]
                self.stats['expired_ready']+=1
            else:
                keep.append(group)
        self.ready=keep

    def submit(self,meta,parts,start,u):
        invalid = meta['error'] or meta['truncated'] or meta['len']!=sum(len(x['act']) for x in parts)
        if meta['practice']:
            if not invalid and u-start<=self.age:
                self.ready.append((start,meta['len'],[(parts,0.)]))
                self.steps+=meta['len']
            return
        gid,lane=meta['rloo_ticket']
        if not 0<=lane<self.k:raise ValueError("invalid lane")
        first,lanes=self.pending.setdefault(gid,(start,{}))
        first=min(start,first)
        self.pending[gid]=(first,lanes)
        if lane in lanes:raise RuntimeError("duplicate group lane")
        key=(meta['seed'],meta['asc'],meta['dead_seed'])
        lanes[lane]=(key,meta['won'],None if invalid else parts)
        if len(lanes)!=self.k:return
        del self.pending[gid]
        if len({x[0] for x in lanes.values()})!=1:raise RuntimeError("mixed seed/ascension/source")
        if any(x[2] is None for x in lanes.values()) or u-first>self.age:
            self.stats['invalid_or_stale']+=1
            return
        credit=relative([v[1] for v in lanes.values()])
        eps=[(v[2],a) for v,a in zip(lanes.values(),credit)]
        count=sum(len(p['act']) for parts,_ in eps for p in parts)
        self.ready.append((first,count,eps))
        self.steps+=count
        self.stats['groups']+=1
        self.stats['dead_groups' if key[2] else 'main_groups']+=1
        self.stats['mixed_groups']+=int(np.any(credit))

    def ingest(self,b,cols,aux,u):
        self.expire(u)
        events={(m['_t'],m['env']):m for m in b.finished if not m['eval']}
        names='obs tok tokf mask act logp_old logp ib boost rew done tok_len'.split()
        if aux:names+=['aux_r','aux_cut']
        arrays={}
        for name in names:
            x=getattr(b,name)
            arrays[name]=x.detach().cpu().numpy() if torch.is_tensor(x) else x
        T=b.done.shape[0]
        for j in cols:
            lo=0
            for end in [*(np.flatnonzero(b.done[:,j])+1),T]:
                if end==lo:continue
                if not self.active[j]:
                    self.active[j]=[b.version,[]]
                start,parts=self.active[j]
                # Each slice owns its data, including on CPU and across buffer reuse.
                parts.append({n:x[lo:end,j].copy() for n,x in arrays.items()})
                if b.done[end-1,j]:
                    del self.active[j]
                    meta=events.get((end-1,j))
                    if meta is not None:self.submit(meta,parts,start,u)
                    else:self.stats['unmatched_cuts']+=1
                lo=end

    def pop(self,u,device):
        self.expire(u)
        if self.steps<self.target:return None
        chunks=[];credits=[];sizes=[];age=0;count=0
        while count<self.target:
            ver,n,eps=self.ready.popleft()
            age=max(age,u-ver)
            self.steps-=n
            count+=n
            for parts,c in eps:
                chunks.extend(parts)
                sizes.append(sum(len(z['act']) for z in parts))
                credits.append(c)
        out=SimpleNamespace(age=age,sizes=sizes,credit=np.repeat(np.asarray(credits,np.float32),sizes))
        for name in chunks[0]:
            x=np.concatenate([c[name] for c in chunks])
            if name not in ('rew','done','tok_len','aux_r','aux_cut'):
                x=torch.from_numpy(x).to(device)
            setattr(out,name,x)
        assert np.array_equal(np.flatnonzero(out.done)+1,np.cumsum(sizes))
        return out


@torch.no_grad()
def prepare(b,net,amp,pc,compute_advantages,lambda_returns,cut,cut_ch):
    """Refresh V once on frozen learner, retain original GAE + V and aux objectives."""
    dev=b.obs.device
    n=len(b.act)
    v=np.empty(n,np.float32)
    aux=np.empty_like(b.aux_r) if hasattr(b,'aux_r') else None
    was=net.training
    net.eval()
    try:
        step=int(pc.get('fresh_v_chunk',1024))
        for i in range(0,n,step):
            j=slice(i,i+step)
            lm=max(1,int(b.tok_len[j].max()))
            with torch.autocast(**amp):
                _,val,ex=net(b.obs[j].float(),b.tok[j,:lm].long(),b.tokf[j,:lm].float(),
                             b.mask[j],b.ib[j],max_len=lm,return_extra=True)
            v[j]=val.float().cpu().numpy()
            if aux is not None:aux[j]=ex['aux'].float().cpu().numpy()
    finally:net.train(was)
    ib=b.ib.cpu().numpy()
    # Right-pad only the scalar targets, never observations. Natural dones cut each chain.
    N=len(b.sizes)
    col=np.repeat(np.arange(N),b.sizes)
    row=np.arange(n)-np.repeat(np.cumsum(b.sizes)-b.sizes,b.sizes)
    def pad(x):
        p=np.zeros((max(b.sizes),N,*x.shape[1:]),dtype=x.dtype)
        p[row,col]=x
        return p
    done=pad(b.done)
    gae=compute_advantages(pad(b.rew),done,pad(v),pad(ib),np.zeros(N,np.float32),
        pc['gae_lambda'],pc['gae_lambda_combat'],pc.get('gae_lambda_combat_cross'))[row,col]
    adv,ret=mix(gae,v,ib,b.credit,float(pc['rloo_alpha_macro']))
    b.adv=torch.from_numpy(adv).to(dev)
    b.ret=torch.from_numpy(ret).to(dev)
    b.macro_changed=int(np.count_nonzero(b.credit[~ib]))
    if aux is not None:
        lam=[pc.get('aux_lambda',.99)]*2+[pc.get('aux_lambda_dmg',.95)]
        y=lambda_returns(pad(b.aux_r),done,pad(aux),np.zeros((N,aux.shape[1]),np.float32),
                         lam,pad(b.aux_cut & cut),cut_ch)[row,col]
        b.aux_target=torch.from_numpy(y).to(dev)

