"""T11 - Thí nghiệm GPV (kiểm soát hình học) trên CPU - báo cáo mục 3.4.4.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2). Kết quả GPV được so sánh với V2 ở T12 rồi bị loại.

Ý tưởng GPV: thay k_cov bằng một feature đo mức độ residual của tập này "giải
thích" được residual của tập kia sau khi loại thành phần nằm trong mặt phẳng
hai centroid (để không lặp lại thông tin cosine). Có các biến thể đối chứng:
không làm trắng, không xử lý hình học, quay ngẫu nhiên, hoán đổi enrollment.

Chọn số chiều 32 hoặc 64 bằng 3-fold CV trên danh tính TRAIN (không dùng validation).
Siêu tham số cố định trong CONFIG: shrinkage 0,35, C = 0,1, 160 genuine train,
400 genuine validation, bootstrap 500 lần.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_variation_signal import (authorized_data, build_protocol, distinct_rows, fit_transforms,
                                      features, grouped, paired_interval, auc_difference, unit, publish,
                                      validation_far_threshold, _metrics)
from sklearn.linear_model import Ridge
from diagnose_ito_population import plt

ROOT = Path("results/t11_geometry")
CONFIG = dict(seed=42, dimensions=[32,64], shrinkage=.35, ridge=.2, C=.1, min_tar_gain=.001,
              near_width=.05, bootstrap=500, genuine_train=160, genuine_validation=400)
VARIANTS = ("32", "64", "no-whitening", "no-geometry", "rotation", "swap")


def make_manifest(cache, ids, name, count):
    """Dựng trial cho GPV: giao thức ITO/3+1 qua build_protocol, hoặc giao thức n x n (n ảnh mỗi bên) với 5 hard + 5 random impostor."""
    if name in ("ito","model1"):
        return build_protocol(cache,ids,split="validation",protocol=name,genuine_per_cell=count,seed=42)
    n=int(name.split("x")[0])
    pools=distinct_rows(cache)
    ids=sorted(k for k in ids if len(pools[k])>=2*n)
    centers=unit(np.array([cache.embeddings[pools[k]].mean(0) for k in ids]))
    ranks=np.argsort(-(centers@centers.T),axis=1)
    rng=np.random.default_rng(42)
    rows=[]
    for i in np.resize(rng.permutation(len(ids)),count):
        a,b=np.split(rng.choice(pools[ids[i]],2*n,replace=False),2)
        rows.append(dict(a=a.tolist(),b=b.tolist(),label=1,kind="genuine"))
        candidates=[]
        for j in ranks[i]:
            if j==i:
                continue
            p=np.asarray(pools[ids[j]])
            p=p[~np.isin(cache.duplicate_groups[p],cache.duplicate_groups[b])]
            if len(p)>=n:
                candidates.append(p)
        for t in range(10):
            source=candidates[rng.integers(min(5,len(candidates)) if t<5 else len(candidates))]
            rows.append(dict(a=rng.choice(source,n,replace=False).tolist(),b=b.tolist(),
                             label=0,kind="hard" if t<5 else "random"))
    return dict(protocol=name,identities=ids,trials=rows)


def transforms(cache,ids):
    """Học các phép biến đổi từ danh tính train: (P, q, h) của T10 và 64 vector riêng / trị riêng của pooled within-person covariance."""
    pools=distinct_rows(cache)
    t10,_=fit_transforms(cache,pools,ids)
    rng=np.random.default_rng(42)
    groups=[cache.embeddings[rng.choice(pools[k],min(64,len(pools[k])),replace=False)] for k in ids]
    r=np.concatenate([x-x.mean(0) for x in groups])
    values,basis=np.linalg.eigh(r.T@r/(len(r)-len(groups)))
    return t10,basis[:,-64:][:,::-1].copy(),values[-64:][::-1]


def orthogonal(r,a,b):
    """Loại khỏi residual r thành phần nằm trong mặt phẳng tạo bởi hai centroid a, b (Gram-Schmidt)."""
    u=unit(a)
    v=unit(b-(b*u).sum(-1,keepdims=True)*u)
    for q in (u,v):
        r=r-(r*q[:,None]).sum(-1,keepdims=True)*q[:,None]
    return r


def direction(a,b,d):
    """Điểm định hướng: log-likelihood tương đối của residual b dưới covariance shrinkage tạo từ residual a (dùng Cholesky)."""
    lam=CONFIG["shrinkage"]
    base=1-lam
    a=a/np.linalg.norm(a,axis=(1,2),keepdims=True).clip(1e-10)*np.sqrt(d*lam/base)
    b=b/np.linalg.norm(b,axis=(1,2),keepdims=True).clip(1e-10)
    gram=a@a.swapaxes(1,2)+np.eye(a.shape[1])
    chol=np.linalg.cholesky(gram)
    cross=a@b.swapaxes(1,2)
    explained=(np.linalg.solve(chol,cross)**2).sum((1,2))
    logdet=d*np.log(base)+2*np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1)
    return .5*(d*(1-(1-explained)/base)-logdet)


def compatibility(a,b,basis,eigen,variant,donor=None,dimension=32):
    """Feature GPV cho một lô trial, theo biến thể: 32/64 chiều, no-whitening, no-geometry, rotation hoặc swap (donor)."""
    am,bm=a.mean(1),b.mean(1)
    raw_a,raw_b=a-am[:,None],b-bm[:,None]
    if donor is not None:
        raw_a=donor-donor.mean(1,keepdims=True)
    single_a,single_b=a.shape[1]==1,b.shape[1]==1
    if single_a and single_b:
        return np.zeros(len(a))
    ra,rb=raw_a,raw_b
    if single_a:
        ra=(am-bm)[:,None]
    if single_b:
        rb=(bm-am)[:,None]
    if variant!="no-geometry":
        # Singleton displacement lies in the two-centroid span. Use the component
        # tangent to the enrollment centroid so the directional query survives.
        if single_b:
            u=unit(am)[:,None]
            ra=raw_a-(raw_a*u).sum(-1,keepdims=True)*u
            rb=rb-(rb*u).sum(-1,keepdims=True)*u
        elif single_a:
            u=unit(bm)[:,None]
            ra=ra-(ra*u).sum(-1,keepdims=True)*u
            rb=rb-(rb*u).sum(-1,keepdims=True)*u
        else:
            ra,rb=orthogonal(ra,am,bm),orthogonal(rb,am,bm)
    d=int(variant) if variant in ("32","64") else dimension
    ra,rb=ra@basis[:,:d],rb@basis[:,:d]
    if variant!="no-whitening":
        sd=np.sqrt(.8*eigen[:d]+.2*np.mean(eigen[:d]))
        ra,rb=ra/sd,rb/sd
    if variant=="rotation":
        rot=qr(np.random.default_rng(42).normal(size=(d,d)))[0]
    else:
        rot=np.eye(d)
    xa=direction(ra@rot,rb,d)
    xb=direction(rb@rot,ra,d)
    va=np.linalg.norm(ra,axis=(1,2))>1e-8
    vb=np.linalg.norm(rb,axis=(1,2))>1e-8
    return np.where(va&vb,(xa if single_b else xb if single_a else (xa+xb)/2),0.)


def matrix(cache,rows,t,do_swap=True,main=None):
    """Tính 13 feature V2 và các feature GPV cho mọi trial; tùy chọn tạo bản hoán đổi enrollment khớp cosine và dispersion."""
    t10,basis,eigen=t
    x=cache.embeddings
    controls=np.empty((len(rows),13))
    extras={name:np.zeros(len(rows)) for name in VARIANTS}
    shadows={}
    for i,row in enumerate(rows):
        if row["kind"]=="hard":
            shadows.setdefault((tuple(row["b"]),len(row["a"])),[]).append(i)
    matched=0
    for ix in grouped(rows).values():
        for start in range(0,len(ix),96):
            ids=ix[start:start+96]
            rs=[rows[i] for i in ids]
            a,b=(x[np.asarray([r[k] for r in rs])] for k in ("a","b"))
            controls[ids]=features(x,rs,*t10)[0][:,:13]
            for v in (VARIANTS[:-1] if main else VARIANTS[:2]):
                extras[v][ids]=compatibility(a,b,basis,eigen,v,dimension=int(main or 32))
            if not do_swap:
                continue
            swap=a.copy()
            for j,r in enumerate(rs):
                owner=cache.identity_ids[r["a"][0]]
                cand=[k for k in shadows.get((tuple(r["b"]),len(r["a"])),[])
                      if cache.identity_ids[rows[k]["a"][0]]!=owner]
                if not cand or len(r["a"])==1:
                    continue
                v=x[np.asarray([rows[k]["a"] for k in cand])]
                cv=v.mean(1)
                cos=np.abs(unit(cv)@unit(b[j].mean(0))-controls[ids[j],0])
                spread=((v-cv[:,None])**2).sum((1,2))/(len(r["a"])-1)
                delta=np.abs(spread-controls[ids[j],4])
                eligible=np.flatnonzero((cos<=.05)&(delta<=.15))
                if len(eligible):
                    i=eligible[np.argmin((cos/.05+delta/.15)[eligible])]
                    swap[j]=v[i]
                    matched+=1
            extras["swap"][ids]=compatibility(a,b,basis,eigen,main or "32",swap)
    return controls,extras,matched


def fit(x,y):
    """Logistic regression (StandardScaler + C = 0,1) dùng cho mọi hệ của T11."""
    return make_pipeline(StandardScaler(),LogisticRegression(C=CONFIG["C"],max_iter=1000)).fit(x,y)


def combined(c,g):
    """Ghép 12 feature V1 với một cột feature GPV."""
    return np.column_stack((c[:,:12],g))


def labels(rows):
    """Nhãn của danh sách trial thành mảng [T]."""
    return np.asarray([r["label"] for r in rows])


def tar(y,s):
    """TAR tại FAR 0,1% (ngưỡng ước lượng trên chính bộ điểm)."""
    return _metrics(y,s)["operating"]["0.001"]["tar"]


def save_manifest(name,m,cache):
    """Lưu manifest trial dạng .json.gz kèm SHA-256."""
    from run_ito_residual import fingerprint
    m=dict(m,cache=cache.fingerprint())
    with gzip.open(ROOT/f"{name}.json.gz","wt",encoding="utf-8") as stream:
        json.dump(dict(manifest=m,sha256=fingerprint(m)),stream,separators=(",",":"))


def main():
    """Chọn số chiều bằng CV trên train, rồi chấm validation cho mọi giao thức và ghi results/t11_geometry/."""
    ROOT.mkdir(parents=True,exist_ok=True)
    publish(ROOT/"config.json",CONFIG)
    data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
    cache=data.cache
    ids=np.random.default_rng(42).permutation(data.split["train"])
    selection={k:[] for k in ("32","64")}
    # 3-fold CV CHỈ trên danh tính train để chọn số chiều 32 hay 64 (không đụng validation).
    for group in np.array_split(ids,3):
        train=sorted(set(ids)-set(group))
        t=transforms(cache,train)
        tr,va=[make_manifest(cache,i,"ito",CONFIG["genuine_train"])["trials"] for i in (train,group)]
        dm=[matrix(cache,r,t,False) for r in (tr,va)]
        for k in selection:
            u,v=[combined(d[0],d[1][k]) for d in dm]
            score=fit(u,labels(tr)).decision_function(v)
            selection[k].append(tar(labels(va),score))
    choice=max(selection,key=lambda k:(np.mean(selection[k]),-int(k)))
    publish(ROOT/"selection.json",dict(folds=selection,selected=choice))
    t=transforms(cache,ids)
    out={}
    for name in ("model1","3x3","5x5","8x8","16x16","ito"):
        trm=make_manifest(cache,ids,name,CONFIG["genuine_train"])
        vam=make_manifest(cache,data.split["validation"],name,CONFIG["genuine_validation"])
        save_manifest("train-"+name,trm,cache)
        save_manifest("validation-"+name,vam,cache)
        tr,va=trm["trials"],vam["trials"]
        ct,gt,_=matrix(cache,tr,t,False,choice)
        cv,gv,n=matrix(cache,va,t,True,choice)
        yt,y=labels(tr),labels(va)
        train_scores={"B0":ct[:,0]}
        scores={"B0":cv[:,0]}
        designs={"V1":(ct[:,:12],cv[:,:12]),"V2":(ct,cv)}
        ablations=("no-whitening","no-geometry","rotation")
        for k in (choice,*ablations):
            designs["GPV" if k==choice else "GPV-"+k]=(combined(ct,gt[k]),combined(cv,gv[k]))
        for k,(u,v) in designs.items():
            model=fit(u,yt)
            train_scores[k]=model.decision_function(u)
            scores[k]=model.decision_function(v)
            if k=="GPV":
                train_scores["GPV-swap"]=train_scores[k]
                scores["GPV-swap"]=model.decision_function(combined(cv,gv["swap"]))
        cluster=np.asarray([cache.identity_ids[r["b"][0]] for r in va])
        threshold=validation_far_threshold(ct[:,0],yt,split="validation")
        near=np.abs(cv[:,0]-threshold)<=CONFIG["near_width"]
        hard=np.asarray([r["kind"]!="random" for r in va])
        result=dict(coverage=len(vam["identities"]),trials=len(y),swap_matched=n,near_trials=int(near.sum()),
                    train_near_center=threshold,metrics={},paired={},directional={})
        for k in (choice,"no-whitening","no-geometry","rotation"):
            regression=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(ct[:,:12],gt[k])
            residual=gv[k]-regression.predict(cv[:,:12])
            result["directional"][k]=dict(raw_auc=float(roc_auc_score(y,gv[k])),
                conditioned_auc=float(roc_auc_score(y,residual)),
                near_conditioned_auc=float(roc_auc_score(y[near],residual[near])) if len(np.unique(y[near]))==2 else None)
        for group, mask in (("all",np.ones(len(y),bool)),("hard",hard),("near",near)):
            yy=y[mask]
            if len(np.unique(yy))!=2:
                continue
            metrics={}
            for k,v in scores.items():
                s=v[mask]
                op=_metrics(yy,s)
                th=validation_far_threshold(train_scores[k],yt,split="validation")
                hit=s>=th
                fixed_far=float(hit[yy==0].mean())
                metrics[k]=dict(auc=op["roc_auc"],eer=op["eer"],tar=op["operating"]["0.001"]["tar"],
                                far=op["operating"]["0.001"]["far"],
                                pauc=float(roc_auc_score(yy,s,max_fpr=.001)),
                                locked_threshold=th,locked_tar=float(hit[yy==1].mean()),locked_far=fixed_far,
                                false_accept=int(hit[yy==0].sum()),false_reject=int((~hit[yy==1]).sum()))
            contrasts={}
            for k in ("B0","V1","V2","GPV-no-whitening","GPV-no-geometry","GPV-rotation","GPV-swap"):
                a,b=scores["GPV"][mask],scores[k][mask]
                at,bt=[validation_far_threshold(s,yy,split="validation") for s in (a,b)]
                dif=(a>=at).astype(int)-(b>=bt)
                pos=yy==1
                def compare(w):
                    return np.average(dif[pos],weights=w[pos]) if w[pos].sum() else np.nan
                ci=dict(replicates=CONFIG["bootstrap"],seed=42)
                at_locked=metrics["GPV"]["locked_threshold"]
                bt_locked=metrics[k]["locked_threshold"]
                fixed=(a>=at_locked).astype(int)-(b>=bt_locked)
                contrasts[k]=dict(locked_flips=[int(((yy==label)&(fixed==d)).sum()) for label,d in
                                                ((1,1),(1,-1),(0,-1),(0,1))],
                                  auc=paired_interval(cluster[mask],auc_difference(yy,a,b),**ci),
                                  tar=paired_interval(cluster[mask],compare,**ci))
            result["metrics"][group]=metrics
            result["paired"][group]=contrasts
        out[name]=result
        publish(ROOT/"metrics.json",out)
        print(name,result["metrics"]["all"]["GPV"],flush=True)
    with (ROOT/"metrics.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["protocol","group","system",*out["ito"]["metrics"]["all"]["B0"]])
        for name,r in out.items():
            for g,systems in r["metrics"].items():
                for k,v in systems.items():
                    writer.writerow([name,g,k,*v.values()])
    fig,ax=plt.subplots(figsize=(10,4))
    for k in ("B0","V1","V2","GPV","GPV-rotation","GPV-swap"):
        ax.plot(list(out),[v["metrics"]["all"][k]["tar"] for v in out.values()],marker="o",label=k)
    ax.set_ylabel("TAR at validation FAR 0.1%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/"tar.png",dpi=150)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
