"""Measure the geometric sensitivity of the T10 residual intervention."""
import numpy as np
from threadpoolctl import threadpool_limits

from run_t11_geometry import ROOT, authorized_data, distinct_rows, orthogonal, publish, unit, transforms
from model2.eval.bootstrap import paired_interval


def overlap(a,b):
    rank=min(3,a.shape[1]-1,b.shape[1]-1)
    sa,sb=[np.linalg.svd(x,full_matrices=False)[2][:,:rank] for x in (a,b)]
    return ((sa@sb.swapaxes(1,2))**2).sum((1,2))/rank


def audit(data,n,t):
    cache=data.cache
    pools=distinct_rows(cache)
    ids=[i for i in data.split["validation"] if len(pools[i])>=2*n]
    x=cache.embeddings
    rng=np.random.default_rng(42)
    centers=unit(np.array([x[pools[k]].mean(0) for k in ids]))
    aa,bb,dd,clusters=[],[],[],[]
    matched=0
    for i,owner in enumerate(ids):
        for _ in range(16):
            a,b=np.split(x[rng.choice(pools[owner],2*n,replace=False)],2)
            # Draw each candidate independently and preserve the closest supported donor.
            candidate_ids=[j for j in np.argsort(-(centers@centers[i])) if j!=i][:16]
            candidates=np.array([x[rng.choice(pools[ids[j]],n,replace=False)] for j in candidate_ids for _ in range(3)])
            ca,cb=a.mean(0),b.mean(0)
            cd=candidates.mean(1)
            cos=np.abs(unit(cd)@unit(cb)-unit(ca)@unit(cb))
            da=np.linalg.norm(a-ca)
            dr=np.linalg.norm(candidates-cd[:,None],axis=(1,2))
            dispersion=np.abs(np.log((dr/da)**2))
            j=np.argmin((cos/.05)**2+(dispersion/.25)**2)
            matched+=int(cos[j]<=.05 and dispersion[j]<=.25)
            aa.append(a)
            bb.append(b)
            dd.append(candidates[j])
            clusters.append(owner)
    a,b,d=map(np.asarray,(aa,bb,dd))
    ca,cb=a.mean(1),b.mean(1)
    ra,rb,rd=(v-v.mean(1,keepdims=True) for v in (a,b,d))
    shifted=ca[:,None]+rd*(np.linalg.norm(ra,axis=(1,2))/np.linalg.norm(rd,axis=(1,2)))[:,None,None]
    normalized=unit(shifted)
    rn=normalized-normalized.mean(1,keepdims=True)
    dot=2*(ca[:,None]*ra).sum(-1)
    rhs=1-(ca**2).sum(-1,keepdims=True)-(ra**2).sum(-1)
    out=dict(identities=len(ids),pairs=len(a),natural_caliper_matches=matched,
             sphere_identity_max_error=float(np.abs(dot-rhs).max()),
             residual_centroid_fraction=float((((ra*unit(ca)[:,None]).sum(-1)**2).sum())/((ra**2).sum())),
             cosine_shift_after_l2=float(np.mean(np.abs((unit(normalized.mean(1))*unit(cb)).sum(-1)
                                                       -(unit(ca)*unit(cb)).sum(-1)))),
             norms={k:np.quantile(np.linalg.norm(v,axis=-1),[0,.05,.5,.95,1]).tolist()
                    for k,v in (("input",a),("intervention",shifted),("normalized",normalized))},
             contrasts={})
    for key,u,v,w in (("raw",ra,rb,rd),("renormalized",ra,rb,rn),
                      ("common_orthogonal",*(orthogonal(q,ca,cb) for q in (ra,rb,rd)))):
        genuine,donor=overlap(u,v),overlap(w,v)
        delta=genuine-donor
        out["contrasts"][key]=dict(genuine=float(genuine.mean()),donor=float(donor.mean()),
                                    ci=paired_interval(clusters,lambda weights:np.average(delta,weights=weights),
                                                       replicates=500,seed=42))
    _,basis,eigen=t
    out["whitening"]={}
    for dim in (32,64):
        u,v,w=[orthogonal(q,ca,cb)@basis[:,:dim] for q in (ra,rb,rd)]
        scales=np.sqrt(.8*eigen[:dim]+.2*np.mean(eigen[:dim]))
        out["whitening"][dim]=dict(projected_energy_fraction=float((u**2).sum()/(orthogonal(ra,ca,cb)**2).sum()),
            unwhitened_gap=float((overlap(u,v)-overlap(w,v)).mean()),
            whitened_gap=float((overlap(u/scales,v/scales)-overlap(w/scales,v/scales)).mean()))
    return out


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
        t=transforms(data.cache,data.split["train"])
        publish(ROOT/"geometry_audit.json",{n:audit(data,n,t) for n in (3,5,8,16)})
