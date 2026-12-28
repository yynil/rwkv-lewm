import torch,math
@torch.no_grad()
def moments(x):
    x=x.detach().flatten(0,-2).double()
    return [len(x),x.sum(0),x.T@x]
def merge(a,b):
    return b if a is None else [i+j for i,j in zip(a,b)]
def spectrum(mom,full=True):
    n,s,ss=mom
    cov=(ss-s[:,None]*s/n)/n
    vals=torch.linalg.eigvalsh(cov.cpu()).flip(0).clamp_min(0)
    tot=vals.sum()
    p=vals/tot.clamp_min(1e-30)
    def er(v):
        v=v/v.sum().clamp_min(1e-30)
        return float((-(v*v.clamp_min(1e-30).log()).sum()).exp()) if tot>0 else 0.
    res=dict(samples=n,energy=float(tot),fraction=float(tot/(ss.trace().cpu()/n).clamp_min(1e-30)),erank_cov=er(p),erank_svd=er(vals.sqrt()),top1=float(p[0]),top10=float(p[:10].sum()))
    if full:res['eigenvalues']=vals.tolist()
    return res
def scalar_metrics(h,z):
    out={}
    for k,x in [('H',h),('Z',z)]:
        x=x.detach().flatten(0,1).float()
        energy=(x-x.mean(0)).square().sum(-1).mean()
        out[k+'_energy']=energy
        out[k+'_frac']=energy/x.square().sum(-1).mean().clamp_min(1e-30)
    return out
