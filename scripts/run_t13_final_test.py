"""T13 - Kiểm tra trước (preflight) và chạy DUY NHẤT MỘT LẦN final test.

Báo cáo: mục 4.12 (chuẩn bị final test), 4.13 - 4.19 (kết quả).

Thiết kế chống rò rỉ và chống "chọn lại sau khi xem test":
  * preflight: tái tạo V1, V2 từ train và kiểm tra điểm/ngưỡng trùng khớp tuyệt
    đối với T12; kiểm tra split 194/49/552/126 không chồng lấn; khóa giao thức,
    ngưỡng và SHA-256 của các file code quan trọng vào final_test_protocol.json.
  * test: chỉ chạy được nếu preflight PASS và code/dữ liệu không đổi. File
    test_access_started.json được tạo bằng chế độ "x" (không ghi đè), nên lần
    chạy thứ hai sẽ thất bại - test chỉ được mở một lần.
  * Mô hình trên test là các hệ số đã đóng băng (mean, scale, weights, intercept),
    không fit lại bất cứ thứ gì trên test.

Siêu tham số cố định: 2.000 genuine mỗi ô, 5 hard + 5 random impostor mỗi
genuine, seed 42, FAR 0,1%, bootstrap 1.000 lần theo danh tính probe.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_variation_signal import matrix
from model2.eval.bootstrap import auc_difference, paired_interval
from model2.eval.protocols import CELLS, build_protocol, validate_protocol
from model2.train.validation import _metrics
from run_t12_final import authorized_data, changes, decisions, fingerprint, labels, publish, read, thresholds

ROOT = Path("results/t13_final_test")
DEV = Path("results/t12_final")
SYSTEMS = ("B0", "V1", "V2")
PAIRS = (("V1", "B0"), ("V2", "B0"), ("V2", "V1"))
CODE = ("scripts/run_t13_final_test.py", "scripts/analyze_variation_signal.py",
        "src/model2/eval/protocols.py", "src/model2/data/sampler.py")
FAR = .001
CI = dict(seed=42, replicates=1000)


def require(condition, message):
    """Dừng chương trình với thông báo lỗi nếu điều kiện sai (dùng cho mọi kiểm tra khóa)."""
    if not condition:
        raise ValueError(message)


def digest(path):
    """SHA-256 của một file - dùng để khóa nội dung code và giao thức."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def seal(payload):
    """Gắn fingerprint (SHA-256 của nội dung) vào một gói dữ liệu."""
    return dict(payload, fingerprint=fingerprint(payload))


def verify(payload):
    """Kiểm tra fingerprint của gói dữ liệu còn khớp với nội dung (chưa bị sửa)."""
    require(payload["fingerprint"]==fingerprint({k:v for k,v in payload.items() if k!="fingerprint"}),
            "Incorrect artifact fingerprint")


def immutable(path, payload):
    """Ghi JSON ở chế độ "x": nếu file đã có thì lỗi, nên kết quả khóa không thể bị ghi đè."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload,stream,indent=2,allow_nan=False)


def log(message):
    """In thông báo và ghi thêm vào results/t13_final_test/execution.log."""
    print(message,flush=True)
    with (ROOT/"execution.log").open("a",encoding="utf-8") as stream:
        stream.write(message+"\n")


def data_source():
    """Nạp cache embedding và manifest đã được cấp quyền (kiểm tra fingerprint bên trong)."""
    return authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")


def transforms(package):
    """Đọc (P, q, h) từ gói V2 đã đóng băng và kiểm tra tính hợp lệ.

    P phải có shape [512, 32] và trực chuẩn (P^T P = I), q [32] dương, h > 0.
    Các giá trị này được học từ train ở T12, không học lại trên test.
    """
    basis=np.asarray(package["basis"],dtype=np.float32)
    prior=np.asarray(package["prior_scale"],dtype=np.float32)
    require(basis.shape==(512,32) and prior.shape==(32,) and np.isfinite(basis).all()
            and np.isfinite(prior).all() and (prior>0).all() and package["bandwidth"]>0,
            "Preprocessing invalid")
    np.testing.assert_allclose(basis.T@basis,np.eye(32),atol=2e-6)
    return basis,prior,package["bandwidth"]


def score_head(x, head):
    """Tính điểm logistic từ hệ số đã đóng băng (báo cáo mục 3.10).

    x: ma trận feature [T, 15]; head: dict(mean, scale, weights, intercept).
    Điểm = sum_j w_j * (phi_j - m_j) / a_j + b, với j chạy trên số feature của
    head (12 cho V1, 13 cho V2). Đây là logit, không qua sigmoid.
    """
    dimension=len(head["weights"])
    mean,scale,weights=(np.asarray(head[k]) for k in ("mean","scale","weights"))
    require(mean.shape==scale.shape==weights.shape==(dimension,) and np.isfinite(mean).all()
            and np.isfinite(weights).all() and np.isfinite(scale).all() and (scale>0).all()
            and np.isfinite(head["intercept"]), "Invalid model coefficients")
    return ((x[:,:dimension]-mean)/scale)@weights+head["intercept"]


def model_scores(x,v1,v2):
    """Trả về điểm của ba hệ trên cùng ma trận feature: B0 = cột cosine, V1 và V2 = logit."""
    return dict(B0=x[:,0],V1=score_head(x,v1),V2=score_head(x,v2))


def preflight(data):
    """Kiểm tra toàn bộ điều kiện trước khi mở test và khóa giao thức.

    Các bước:
      1. Test chưa từng được mở (không có test_access_started.json).
      2. Fingerprint dữ liệu, split và gói V2 khớp với bản nháp đã chuẩn bị ở T12.
      3. Bốn nhóm danh tính có đúng 194/49/552/126 phần tử và không giao nhau.
      4. Tham số giao thức khớp: score >= threshold, seed 42, 2.000 genuine/ô,
         5 hard + 5 random, bootstrap theo probe identity 1.000 lần.
      5. Dựng lại trial train, tái tạo V1, tính lại ngưỡng: phải trùng với
         ngưỡng đã lưu (sai số 1e-10). Chấm lại validation: điểm và quyết định
         phải trùng T12.
      6. Ghi v1_package, v2_package, preflight.json và final_test_protocol.json
         (kèm SHA-256 của code) ở chế độ không ghi đè.
    """
    require(not (ROOT/"test_access_started.json").exists(),"Final test already opened")
    draft=read(DEV/"final_test_protocol_draft.json")
    proposal=read(DEV/"locked_config.json")
    v2=read(DEV/"v2_candidate.json")
    verify(v2)
    dataset,split=data.cache.fingerprint(),fingerprint(data.split)
    require(dataset==draft["dataset"]==proposal["cache"]==v2["dataset"] and
            split==draft["split"]==proposal["split"]==v2["split"] and
            v2["fingerprint"]==draft["package_fingerprint"],"Dataset, split or package lock mismatch")
    groups=[data.split[k] for k in ("train","validation","test","excluded")]
    # Chia theo DANH TÍNH: kiểm tra số danh tính mỗi tập và không có danh tính nào
    # xuất hiện ở hai tập (tổng phần tử phân biệt = tổng kích thước).
    require([len(g) for g in groups]==[194,49,552,126] and
            len(set(sum(groups,[])))==sum(map(len,groups)),"Split overlap or count mismatch")
    require(draft["decision"]=="score>=threshold" and draft["duplicate_policy"]=="existing_t10_duplicate_groups"
            and draft["seed"]==42 and draft["genuine_per_cell"]==2000 and draft["target_far"]==FAR
            and draft["hard_impostors_per_genuine"]==draft["random_impostors_per_genuine"]==5
            and draft["bootstrap"]==dict(probe_identity=True,paired=True,**CI)
            and {k:[list(c) for c in v] for k,v in CELLS.items()}==draft["protocols"]
            and draft["status"]=="PREPARED_NOT_EXECUTED","T12 draft protocol invalid")
    t=transforms(v2)
    require(v2["covariance_shrinkage"]==.5,"Covariance shrinkage mismatch")
    v1=dict(dataset=dataset,split=split,transforms_from=v2["fingerprint"],protocols={})
    checks={}
    accepted={}
    for manifest in data.validation:
        name=manifest["protocol"]
        log(f"Preflight checking {name} on train and validation")
        validate_protocol(data.cache,manifest,data.split["validation"],split="validation")
        require(manifest["fingerprint"]==proposal["protocol"][name],"Validation manifest mismatch")
        # Dựng lại đúng trial TRAIN của T12 (cùng danh tính, cùng seed) để tái tạo mô hình.
        tr=build_protocol(data.cache,data.split["train"],split="validation",protocol=name,seed=42,
                          genuine_per_cell=300 if name=="ito" else 1200,impostors_per_genuine=10)
        head2=v2["protocols"][name]
        require(head2["train_manifest"]==tr["fingerprint"] and head2["C"]==proposal["V"][name]["V2"]
                and len(head2["weights"])==13,"V2 training manifest or feature count mismatch")
        x=matrix(data.cache.embeddings,tr["trials"],t)
        y=labels(tr["trials"])
        c=proposal["V"][name]["V1"]
        # T12 retained scores, not the V1 estimator. Reconstruct the exact
        # deterministic estimator on its original train manifest, with no selection.
        reg=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000)).fit(x[:,:12],y)
        scaler,head=(step for _,step in reg.steps)
        head1=dict(C=c,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                   weights=head.coef_[0].tolist(),intercept=float(head.intercept_[0]),
                   train_manifest=tr["fingerprint"])
        # Ngưỡng tính lại từ điểm TRAIN phải trùng ngưỡng đã lưu ở T12 -> chứng minh ngưỡng khóa từ train.
        replay=thresholds(model_scores(x,head1,head2),y)
        frozen=read(DEV/f"{name}-statistical-thresholds.json")
        for k in SYSTEMS:
            np.testing.assert_allclose(replay[k],frozen[k],atol=1e-10,rtol=0)
        for k in ("B0","V2"):
            np.testing.assert_allclose(draft["thresholds"][name][k],frozen[k],atol=1e-10,rtol=0)
        accepted[name]={k:frozen[k] for k in SYSTEMS}
        head1["threshold"]=frozen["V1"]
        v1["protocols"][name]=head1
        xv=matrix(data.cache.embeddings,manifest["trials"],t)
        uv=model_scores(xv,head1,head2)
        with np.load(DEV/f"{name}-statistical.npz",allow_pickle=False) as previous:
            checks[name]={}
            for k in SYSTEMS:
                np.testing.assert_allclose(uv[k],previous[k],atol=1e-10,rtol=0)
                require(np.array_equal(uv[k]>=frozen[k],previous[k]>=frozen[k]),
                        "T12 validation decision parity failed")
                checks[name][k]=float(np.max(np.abs(uv[k]-previous[k])))
    v1=seal(v1)
    # Khóa SHA-256 của code: nếu file feature/giao thức bị sửa sau preflight, run_test sẽ từ chối chạy.
    code={path:digest(path) for path in CODE}
    protocol=seal(dict(version="T13.1",status="LOCKED_BEFORE_TEST",draft_sha256=digest(DEV/"final_test_protocol_draft.json"),
                       dataset=dataset,split=split,models=list(SYSTEMS),v1=v1["fingerprint"],v2=v2["fingerprint"],
                       counts=dict(train=194,validation=49,test=552,excluded=126),
                       protocols=draft["protocols"],seed=42,target_far=FAR,genuine_per_cell=2000,
                       hard_impostors_per_genuine=5,random_impostors_per_genuine=5,thresholds=accepted,
                       duplicate_policy=draft["duplicate_policy"],decision=draft["decision"],
                       primary="frozen_train_threshold",near_width=.05,bootstrap=CI,
                       sensitivity=["reestimated_matched_far","two_way_identity_multiplier_deployment"],
                       code_sha256=code))
    immutable(ROOT/"v1_package.json",v1)
    immutable(ROOT/"v2_package.json",v2)
    immutable(ROOT/"preflight.json",seal(dict(status="PASS",parity_max_score_error=checks,protocol=protocol["fingerprint"])))
    immutable(ROOT/"final_test_protocol.json",protocol)
    log("Preflight PASS. Locked protocol "+protocol["fingerprint"])


def dynamic_bootstrap(y, a, b, groups):
    """Phân tích độ nhạy: hiệu TAR khi ngưỡng FAR 0,1% được ƯỚC LƯỢNG LẠI trong từng lần bootstrap.

    Mỗi lần lặp, các danh tính probe được lấy lại với số lần lặp nguyên (bootstrap
    thường); ngưỡng của mỗi hệ được tính lại trên impostor có trọng số rồi mới đo
    TAR. Như vậy khoảng tin cậy phản ánh cả độ bất định của chính ngưỡng.
    y, a, b, groups: nhãn, điểm hệ a, điểm hệ b, danh tính probe (cùng độ dài T).
    """
    _, ix=np.unique(groups,return_inverse=True)
    size=int(ix.max())+1
    rng=np.random.default_rng(42)
    plans=[]
    for s in (a,b):
        neg=np.flatnonzero(y==0)
        neg=neg[np.argsort(-s[neg],kind="stable")]
        pos=y==1
        plans.append((s[neg],ix[neg],s[pos],ix[pos]))
    def metric(plan,counts):
        """TAR có trọng số tại ngưỡng FAR 0,1% tính lại trên impostor có trọng số."""
        ns,ng,ps,pg=plan
        nw=counts[ng]
        pw=counts[pg]
        if not pw.sum() or nw.sum()*FAR<1:
            return np.nan
        i=np.searchsorted(np.cumsum(nw),np.floor(FAR*nw.sum()),side="right")
        return pw[ps>ns[i]].sum()/pw.sum()
    ds=[]
    for _ in range(CI["replicates"]):
        counts=np.bincount(rng.integers(size,size=size),minlength=size)
        delta=metric(plans[0],counts)-metric(plans[1],counts)
        if np.isfinite(delta):
            ds.append(delta)
    full=np.ones(size,dtype=int)
    return dict(estimate=float(metric(plans[0],full)-metric(plans[1],full)),
                ci95=np.quantile(ds,[.025,.975]).tolist() if ds else [None,None],valid_replicates=len(ds))


def two_way(y, delta, probe, enroll):
    """Phân tích độ nhạy: bootstrap hai chiều theo danh tính (Bayesian bootstrap).

    Mỗi danh tính nhận một trọng số ngẫu nhiên phân phối mũ, dùng chung cho vai
    trò probe và vai trò enrollment, vì một danh tính có thể xuất hiện ở cả hai.
    Trial genuine (probe = enrollment) chỉ nhân trọng số một lần.
    """
    _, groups=np.unique(np.concatenate((probe,enroll)),return_inverse=True)
    p,e=np.split(groups,2)
    pos=y==1
    p,e,delta=p[pos],e[pos],delta[pos]
    size=int(groups.max())+1
    rng=np.random.default_rng(42)
    samples=[]
    for _ in range(CI["replicates"]):
        w=rng.exponential(size=size)
        weight=w[p]*np.where(p==e,1,w[e])
        samples.append(np.average(delta,weights=weight))
    return dict(estimate=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
                valid_replicates=len(samples))


def evaluate(cache,manifest,scores,locked):
    """Tính toàn bộ metric final test cho một giao thức.

    Đầu vào: manifest test đã niêm phong, điểm của B0/V1/V2, ngưỡng khóa từ train.
    Với mỗi nhóm (overall, hard, near, từng ô n_A x n_B):
      * deployment  : TAR/FAR tại ngưỡng khóa từ train (đánh giá chính, mục 4.5.1).
      * matched_far : TAR tại FAR 0,1% ước lượng lại trên chính nhóm đó (mục 4.5.2).
      * AUC, EER, pAUC (FAR <= 0,1%).
      * Hiệu giữa các cặp (V1-B0, V2-B0, V2-V1) với CI 95%: paired bootstrap theo
        danh tính probe; nhóm overall có thêm two_way và dynamic_bootstrap.
    """
    name=manifest["protocol"]
    rows=manifest["trials"]
    y=labels(rows)
    # Danh tính probe là đơn vị bootstrap chính (mục 4.6).
    probe,enroll=(np.array([cache.identity_ids[r[k][0]] for r in rows]) for k in ("b","a"))
    cells=np.array([f"{len(r['a'])}x{len(r['b'])}" for r in rows])
    kinds=np.array([r["kind"] for r in rows])
    groups=dict(overall=np.ones(len(y),bool),hard=kinds!="random",
                near=np.abs(scores["B0"]-locked["B0"])<=.05)
    groups.update({k:cells==k for k in sorted(set(cells))})
    report=dict(manifest_fingerprint=manifest["fingerprint"],groups={},roc={})
    for k,values in scores.items():
        fpr,tpr,_=roc_curve(y,values)
        report["roc"][k]=dict(fpr=fpr.tolist(),tpr=tpr.tolist())
    for name_group,keep in groups.items():
        yy=y[keep]
        pos=yy==1
        n=int((~pos).sum())
        support=bool(pos.any() and n*FAR>=1)
        m=dict(genuine=int(pos.sum()),impostors=n,probe_identities=len(set(probe[keep])),
               enrollment_identities=len(set(enroll[keep])),identities=len(set(probe[keep])|set(enroll[keep])),
               hard=int((kinds[keep]=="hard").sum()),random=int((kinds[keep]=="random").sum()),
               resolution=1/n if n else None,supported=support,systems={},paired={})
        report["groups"][name_group]=m
        if not pos.any() or not (~pos).any():
            continue
        frozen={}
        matched={}
        for k,values in scores.items():
            s=values[keep]
            frozen[k],point=decisions(yy,s,locked[k])
            point.update(threshold=locked[k],frr=1-point["tar"])
            stat=_metrics(yy,s)
            op=None
            if support:
                th=stat["operating"]["0.001"]["threshold"]
                matched[k],op=decisions(yy,s,th)
                op.update(threshold=th,frr=1-op["tar"])
            m["systems"][k]=dict(deployment=point,matched_far=op,auc=stat["roc_auc"],
                                 eer=stat["eer"],pauc=float(roc_auc_score(yy,s,max_fpr=FAR)))
        for a,b in PAIRS:
            aa,bb=scores[a][keep],scores[b][keep]
            p,e=probe[keep],enroll[keep]
            # Paired: hai hệ được đánh giá trên CÙNG trial và CÙNG trọng số bootstrap trong mỗi lần lặp.
            out=dict(auc=paired_interval(p,auc_difference(yy,aa,bb),**CI))
            for mode,decs in (("deployment",frozen),("matched_far",matched)):
                if not decs:
                    continue
                delta,flips=changes(yy,decs[a],decs[b])
                out[mode]=dict(flips=flips)
                for metric,mask in (("tar",pos),("far",~pos)):
                    def stat(w):
                        """Hiệu trung bình có trọng số bootstrap của delta trên tập trial được chọn (genuine hoặc impostor)."""
                        return np.average(delta[mask],weights=w[mask]) if w[mask].sum() else np.nan
                    out[mode][metric]=paired_interval(p,stat,**CI)
            if name_group=="overall":
                out["deployment_two_way_tar"]=two_way(yy,changes(yy,frozen[a],frozen[b])[0],p,e)
                out["matched_reestimated_tar"]=dynamic_bootstrap(yy,aa,bb,p)
            m["paired"][f"{a}-{b}"]=out
        log(f"Scored {name}/{name_group}: {len(yy)} trials, {n} impostors")
    return report


def run_test(data):
    """Mở test đúng một lần và tính kết quả chính thức.

    Kiểm tra khóa (fingerprint, SHA-256 code, dữ liệu, split) -> tạo
    test_access_started.json -> với mỗi giao thức: dựng trial test từ 552 danh tính
    test, kiểm tra số lượng 2.000/10.000/10.000 mỗi ô, niêm phong manifest, tính
    feature bằng (P, q, h) đóng băng, chấm điểm bằng hệ số đóng băng, đánh giá.
    """
    protocol=read(ROOT/"final_test_protocol.json")
    pre=read(ROOT/"preflight.json")
    v1,v2=(read(ROOT/f"{k}_package.json") for k in ("v1","v2"))
    for p in (protocol,pre,v1,v2):
        verify(p)
    require(pre["status"]=="PASS" and pre["protocol"]==protocol["fingerprint"] and
            all(p["fingerprint"]==protocol[k] for k,p in (("v1",v1),("v2",v2))) ,"Invalid test lock")
    require(data.cache.fingerprint()==protocol["dataset"] and fingerprint(data.split)==protocol["split"] and
            all(digest(path)==value for path,value in protocol["code_sha256"].items()),"Protocol inputs changed")
    # Đánh dấu đã mở test. Ghi ở chế độ "x" nên không thể chạy test lần thứ hai.
    immutable(ROOT/"test_access_started.json",dict(protocol=protocol["fingerprint"],status="STARTED_ONCE"))
    log("Test access opened once under "+protocol["fingerprint"])
    results={}
    for name in ("model1","ito"):
        # Trial test chỉ dùng 552 danh tính test. Mỗi genuine kèm 5 hard impostor (5 danh tính
        # có centroid gần nhất) và 5 random impostor - xem build_protocol.
        m=build_protocol(data.cache,data.split["test"],split="test",protocol=name,seed=42,
                         genuine_per_cell=2000,impostors_per_genuine=10)
        validate_protocol(data.cache,m,data.split["test"],split="test")
        counts=Counter((len(r["a"]),len(r["b"]),r["kind"]) for r in m["trials"])
        for a,b in CELLS[name]:
            require([counts[a,b,k] for k in ("genuine","hard","random")]==[2000,10000,10000],
                    "Trial sampling did not match locked counts")
        with gzip.open(ROOT/f"{name}_test_manifest.json.gz","xt",encoding="utf-8") as stream:
            json.dump(m,stream,separators=(",",":"))
        log(f"Sealed {name} test manifest {m['fingerprint']} with {len(m['trials'])} trials")
        # Feature test tính bằng P, q, h đã học từ train; không có bước fit nào trên test.
        x=matrix(data.cache.embeddings,m["trials"],transforms(v2))
        values=model_scores(x,v1["protocols"][name],v2["protocols"][name])
        require(all(np.isfinite(x).all() for x in values.values()),"Nonfinite test score")
        np.savez(ROOT/f"{name}_scores.npz",**values)
        # Đánh giá chính dùng ngưỡng khóa từ train (protocol["thresholds"]).
        results[name]=evaluate(data.cache,m,values,protocol["thresholds"][name])
        publish(ROOT/"metrics.json",dict(protocol=protocol["fingerprint"],results=results))
    immutable(ROOT/"test_access_completed.json",dict(protocol=protocol["fingerprint"],status="COMPLETE",
             manifests={k:v["manifest_fingerprint"] for k,v in results.items()}))
    log("Final test evaluation complete")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("preflight","test"))
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1,user_api="blas"):
        try:
            data=data_source()
            (preflight if args.stage=="preflight" else run_test)(data)
        except Exception as exc:
            log(f"{args.stage} failed: {exc}")
            raise
