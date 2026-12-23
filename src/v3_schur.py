"""Calibration-only reliability and conditionally coupled precision."""
import math
import torch
from torch.nn import functional as F


RULES = ('W1','W2','W3','equal')


def reliability(x,c,cy):
    centers = x.reshape(1000,90,-1).mean(1)
    logits = c @ F.normalize(centers, dim=1).T
    acc = (logits.argmax(1)==cy).double().mean().item()
    # Fisher trace statistic for the empirical balanced calibration distribution.
    by = c.reshape(1000,10,-1)
    means = by.mean(1)
    b = (means-means.mean(0)).square().sum(1).mean()
    w = (by-means[:,None]).square().sum(2).mean()
    ce,temps = [],[]
    for fold in (0,1):
        val = torch.arange(len(c),device=c.device)%2==fold
        u = logits[~val].float()
        target = u.gather(1,cy[~val,None]).mean()
        # Convex CE in inverse temperature. Fit only on the opposite half.
        lo,hi = 0.,1.
        def grad(t):
            return float(((u*t).softmax(1)*u).sum(1).mean()-target)
        while grad(hi)<0 and hi<65536:
            hi *= 2
        for _ in range(24):
            mid = (lo+hi)/2
            if grad(mid)<0:
                lo = mid
            else:
                hi = mid
        t = (lo+hi)/2
        temps.append(1/t)
        ce.append(F.cross_entropy(logits[val]*t,cy[val]).item())
    return dict(acc=acc,between=b.item(),within=w.item(),fisher=(b/w).item(),temperatures=temps,
                ce=sum(ce)/2,ce_gain=max(0.,math.log(1000)-sum(ce)/2))


def rules(layers):
    def rel(key,power=1):
        return [(l[key]/layers[-1][key])**power for l in layers]
    return dict(W1=rel('acc',2),W2=rel('fisher'),W3=rel('ce_gain'),equal=[1.]*3)


def precision(cov,means,cal,cy):
    ridge = cov.diag().mean()*1e-4
    mat = cov.clone()
    mat.diagonal().add_(ridge)
    L = torch.linalg.cholesky(mat)
    A = torch.linalg.inv(L).T.contiguous()
    d = ((cal-means[cy]) @ A).square().sum(1)
    mu,sd = d.mean(),d.std()
    return dict(A=A,means=means @ A,mu=mu,sd=sd),dict(tau=ridge.item(),mu=mu.item(),sd=sd.item())


def distances(x,model):
    h = x @ model['A']
    p = model['means']
    d = h.square().sum(1,keepdim=True)+p.square().sum(1)-2*h @ p.T
    return (d-model['mu'])/model['sd']


def batch(xs,states,weights,pred):
    u = [x.double() for x in xs]
    ds = [distances(x,m) for x,m in zip(u,states[:3])]
    con = [distances(x-u[-1] @ m['bt'],m) for x,m in zip(u,states[3:])]+[ds[-1]]
    mins = [d.min(1) for d in ds]
    out = {'S0':-mins[2].values,'early':-mins[0].values,'mid':-mins[1].values}
    disagree = torch.stack([v.indices!=mins[-1].indices for v in mins[:-1]]).any(0)
    diag = {'disagree':disagree.double()}
    def gather(d,ix):
        return d.gather(1,ix[:,None]).flatten()
    for rule,w in weights.items():
        tag = rule+'/'
        independent = sum(a*v.values for a,v in zip(w,mins))
        same = sum(a*d for a,d in zip(w,ds))
        schur = sum(a*d for a,d in zip(w,con))
        out[tag+'S1'] = -independent
        out[tag+'S2'] = -same.amin(1)
        out[tag+'S3'] = -schur.amin(1)
        out[tag+'S2-head'] = -gather(same,pred)
        out[tag+'S3-head'] = -gather(schur,pred)
        out[tag+'S3-nearest'] = -gather(schur,mins[-1].indices)
        if rule=='W1':
            gap = -out[tag+'S2']-independent
            assert gap.min()>-1e-8 and (gap[~disagree].abs()<1e-8).all()
            diag.update(penalty=gap,head_same=(pred==schur.argmin(1)).double())
    return out,diag


@torch.no_grad()
def fit(xs,cal,cy):
    xs = [x.double() for x in xs]
    cal = [c.double() for c in cal]
    stats = [reliability(x,c,cy) for x,c in zip(xs,cal)]
    info = dict(reliability=stats,weights=rules(stats),marginal=[],conditional=[])
    centers = [x.reshape(1000,90,-1).mean(1) for x in xs]
    res = [(x.reshape(1000,90,-1)-mu[:,None]).flatten(0,1) for x,mu in zip(xs,centers)]
    cov = [r.T @ r/len(r) for r in res]
    states = []
    for C,mu,c in zip(cov,centers,cal):
        state,log = precision(C,mu,c,cy)
        info['marginal'].append(log)
        states.append(state)
    L = cov[-1].clone()
    L.diagonal().add_(info['marginal'][-1]['tau'])
    fac = torch.linalg.cholesky(L)
    for j in range(2):
        cross = res[-1].T @ res[j]/len(xs[j])
        bt = torch.cholesky_solve(cross,fac)
        schur = cov[j]-cross.T @ bt
        schur = (schur+schur.T)*.5
        c = cal[j]-cal[-1] @ bt
        mu = centers[j]-centers[-1] @ bt
        state,log = precision(schur,mu,c,cy)
        log['solve_relative_error'] = ((L @ bt-cross).norm()/cross.norm()).item()
        log['trace_fraction'] = (schur.trace()/cov[j].trace()).item()
        # Verify against the full two-block inverse for a sample of true classes.
        top = cov[j].clone()
        top.diagonal().add_(log['tau'])
        full = torch.cat([torch.cat([top,cross.T],1),torch.cat([cross,L],1)],0)
        test = torch.cat([cal[k][:32]-centers[k][cy[:32]] for k in (j,2)],1)
        joint = (torch.cholesky_solve(test.T,torch.linalg.cholesky(full)).T*test).sum(1)
        split = ((c[:32]-mu[cy[:32]]) @ state['A']).square().sum(1)
        split += ((cal[-1][:32]-centers[-1][cy[:32]]) @ states[2]['A']).square().sum(1)
        log['block_error'] = ((joint-split).abs()/joint).max().item()
        assert log['block_error']<1e-8
        info['conditional'].append(log)
        states.append(dict(**state,bt=bt))
    return states,info
