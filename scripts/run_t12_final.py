"""T12 - Khóa ứng viên và so sánh các mô hình trên toàn bộ validation.

Đây là bước CHỌN mô hình cuối cùng (báo cáo mục 4.11). Mọi quyết định được
khóa vào results/t12_final/locked_config.json trước khi tính kết quả; nếu cấu
hình bị đổi sau đó, lock() sẽ báo lỗi.

Các giai đoạn (tham số dòng lệnh "stage"):
  lock        : ghi cấu hình khóa (C đã chọn ở T10, tham số GPV, checkpoint residual).
  statistical : tính điểm B0, V1, V2, V4 và GPV trên validation; ngưỡng lấy từ train.
  residual    : tính điểm ITO-Residual (hướng khảo sát, không phải mô hình cuối).
  report      : so sánh từng cặp mô hình, bootstrap theo danh tính probe, ghi metrics.

Siêu tham số cố định: FAR mục tiêu 0,1%, bootstrap 1.000 lần seed 42,
vùng "near" = |điểm B0 - ngưỡng B0| <= 0,05.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analyze_variation_signal import matrix as t10_matrix
from analyze_variation_signal import fit_transforms, distinct_rows
from run_t11_geometry import matrix as gpv_matrix
from run_t11_geometry import transforms, make_manifest, combined, fit as gpv_fit
from run_ito_residual import authorized_data, build_protocol, collect, fingerprint, publish, read_checkpoint
from model2.eval.bootstrap import auc_difference, paired_interval
from model2.eval.protocols import apply_threshold, validate_protocol, validation_far_threshold
from model2.models.residual import ITOResidual
from model2.train.validation import _metrics
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path("results/t12_final")
T10=Path("results/variation_signal/metrics.json")
T11=Path("results/t11_geometry")
RES=Path("results/ito_residual")
FAR=.001
CI=dict(seed=42,replicates=1000)


def read(path):
    """Đọc một file JSON và trả về đối tượng Python."""
    return json.loads(path.read_text())


def labels(rows):
    """Lấy nhãn của danh sách trial thành mảng [T] (1 = genuine, 0 = impostor)."""
    return np.asarray([r["label"] for r in rows])


def thresholds(scores,y):
    """Tính ngưỡng tại FAR 0,1% cho từng hệ từ điểm số và nhãn TRAIN.

    scores: {tên hệ: điểm [T]}, y: nhãn [T]. Trả về {tên hệ: ngưỡng}.
    Đây là "ngưỡng khóa từ train" của báo cáo mục 4.5.1. Tham số split="validation"
    chỉ là cờ kiểm tra của validation_far_threshold, dữ liệu thực tế là train.
    """
    return {k:validation_far_threshold(s,y,split="validation",target_far=FAR) for k,s in scores.items()}


def lock(data):
    """Ghi và kiểm tra cấu hình khóa của T12.

    Gồm: fingerprint dữ liệu và split, fingerprint các manifest validation, hệ số C
    đã chọn ở T10 cho từng hệ V1..V4, tham số GPV, alpha và SHA-256 checkpoint
    ITO-Residual. Nếu file khóa đã tồn tại mà nội dung khác, dừng ngay để không
    thể âm thầm đổi cấu hình sau khi đã xem kết quả.
    """
    old=read(T10)["protocols"]
    residual=read(RES/"metrics.json")
    specs=dict(cache=data.cache.fingerprint(),split=fingerprint(data.split),
               protocol={m["protocol"]:m["fingerprint"] for m in data.validation},
               # C của từng hệ lấy từ kết quả T10 (đã chọn trên validation) và bị khóa từ đây.
               V={k:v["selected_C"] for k,v in old.items()},
               GPV=dict(dimension=read(T11/"selection.json")["selected"],C=.1,
                        shrinkage=.35,epsilon_mix=.2,train_genuine_per_cell=160),
               residual=dict(alpha=residual["alpha"],checkpoint="personal-05000.pt"),
               comparator=dict(far=FAR,bootstrap=CI,near_width=.05))
    for name,seal in specs["protocol"].items():
        if old[name]["fingerprint"]!=seal or residual["protocols"][name]["fingerprint"]!=seal:
            raise ValueError("T10 / residual manifest mismatch")
    from hashlib import file_digest
    with (RES/"checkpoints"/specs["residual"]["checkpoint"]).open("rb") as stream:
        specs["residual"]["sha256"]=file_digest(stream,"sha256").hexdigest()
    path=ROOT/"locked_config.json"
    if path.exists() and read(path)!=specs:
        raise ValueError("Candidate lock changed")
    publish(path,specs)
    return specs


def residual_scores(model,cache,manifest,alpha):
    """Điểm ITO-Residual cho một manifest: s = B0 + alpha * correction.

    Trả về (điểm B0 tham chiếu [T], điểm ITO-Residual [T]) theo đúng thứ tự trial.
    Chỉ dùng để so sánh hướng khảo sát ITO-Residual (mục 3.4.2), không thuộc V2.
    """
    rows=manifest["trials"]
    records=collect(model,cache,manifest,full=True)
    # collect groups rows by shape. Restore original manifest order for pairing.
    from analyze_variation_signal import grouped
    order=np.concatenate(list(grouped(rows).values()))
    static=np.empty(len(rows),np.float32)
    score=static.copy()
    static[order]=[r["b0"] for r in records]
    score[order]=static[order]+np.float32(alpha)*np.asarray([r["correction"] for r in records],np.float32)
    return static,score


def compute(data,manifest,specs,model,kind):
    """Tính và lưu điểm validation cho một giao thức.

    kind = "statistical": học lại P, q, h trên train; dựng trial train (300 genuine
    mỗi ô ITO hoặc 1.200 cho 3+1, 10 impostor mỗi genuine, seed 42); fit logistic
    V1/V2/V4 với C đã khóa; tính ngưỡng FAR 0,1% trên điểm train; chấm điểm
    validation. Kèm theo GPV và các đối chứng hoán đổi của GPV.
    kind = "residual": điểm ITO-Residual.
    Kết quả ghi vào results/t12_final/<giao thức>-<kind>.npz và file ngưỡng .json.
    File đã tồn tại thì báo lỗi (không ghi đè kết quả cũ).
    """
    cache=data.cache
    name=manifest["protocol"]
    ids=data.split["train"]
    # Trial TRAIN dựng từ danh tính train (ids = split train). Dùng để fit logistic và lấy ngưỡng.
    train=build_protocol(cache,ids,split="validation",protocol=name,genuine_per_cell=300 if name=="ito" else 1200,
                         impostors_per_genuine=10,seed=42)
    train_gpv=make_manifest(cache,np.random.default_rng(42).permutation(ids),name,160)
    tr,va,tg=(m["trials"] for m in (train,manifest,train_gpv))
    y,yt,yg=map(labels,(va,tr,tg))
    result_file=ROOT/f"{name}-{kind}.npz"
    if result_file.exists():
        raise FileExistsError(result_file)
    if kind=="residual":
        st,s=residual_scores(model,cache,manifest,specs["residual"]["alpha"])
        stt,ss=residual_scores(model,cache,train,specs["residual"]["alpha"])
        validation={"ITO-Residual":s,"B0-reference":st}
        training={"ITO-Residual":ss}
        thresholds_out=thresholds(training,yt)
    else:
        # P, q, h học lại từ danh tính train - giống hệt T10 vì cùng seed và cùng danh tính.
        t10,_=fit_transforms(cache,distinct_rows(cache),ids)
        u,v=(t10_matrix(cache.embeddings,r,t10) for r in (tr,va))
        validation={"B0":v[:,0]}
        training={"B0":u[:,0]}
        cols=dict(V1=list(range(12)),V2=list(range(13)),V4=list(range(15)))
        for k,c in cols.items():
            # StandardScaler lấy mean/scale trên train; logistic regression (BCE + L2) với C đã khóa.
            reg=make_pipeline(StandardScaler(),LogisticRegression(C=specs["V"][name][k],max_iter=1000))
            reg.fit(u[:,c],yt)
            training[k]=reg.decision_function(u[:,c])
            validation[k]=reg.decision_function(v[:,c])
        # Ngưỡng khóa: FAR 0,1% trên điểm TRAIN, không nhìn validation.
        thresholds_out=thresholds(training,yt)
        order=np.random.default_rng(42).permutation(ids)
        t=transforms(cache,order)
        d=specs["GPV"]["dimension"]
        gu,guv,_=gpv_matrix(cache,tg,t,False,d)
        gv,gvv,n=gpv_matrix(cache,va,t,True,d)
        xg=combined(gu,guv[d])
        reg=gpv_fit(xg,yg)
        tg_score=reg.decision_function(xg)
        gth=validation_far_threshold(tg_score,yg,split="validation")
        for k,c in (("GPV",d),("GPV-rotation","rotation"),("GPV-swap","swap")):
            validation[k]=reg.decision_function(combined(gv,gvv[c]))
            thresholds_out[k]=gth
        publish(ROOT/f"{name}-donors.json",dict(matched=n,trials=len(va)))
    np.savez(result_file,**validation)
    publish(ROOT/f"{name}-{kind}-thresholds.json",thresholds_out)
    print(name,kind,"scored",len(y),flush=True)


def decisions(y,s,threshold):
    """Áp ngưỡng và đếm kết quả.

    Trả về (quyết định chấp nhận [T] kiểu bool, dict gồm tar, far, false_accept,
    false_reject). Quy tắc quyết định: chấp nhận khi score >= threshold.
    """
    r=apply_threshold(s,threshold)
    return r,dict(tar=float(r[y==1].mean()),far=float(r[y==0].mean()),
                  false_accept=int(r[y==0].sum()),false_reject=int((~r[y==1]).sum()))


def changes(y,a,b):
    """So sánh quyết định của hai hệ trên cùng trial.

    Trả về (delta [T] = quyết định a - quyết định b, gồm -1/0/1) và 4 số đếm:
    genuine được cứu, genuine bị mất, impostor bị chặn thêm, impostor lọt thêm.
    """
    delta=a.astype(int)-b.astype(int)
    return delta,[int(((y==label)&(delta==d)).sum()) for label,d in ((1,1),(1,-1),(0,-1),(0,1))]


def compare(data,manifest):
    """So sánh các hệ trên một manifest validation (báo cáo mục 4.11).

    Với mỗi nhóm trial (toàn bộ, hard, near, từng ô n_A x n_B): AUC, EER, pAUC,
    TAR/FAR tại ngưỡng khóa từ train và tại cùng FAR 0,1% ước lượng lại trên nhóm.
    Hiệu của từng cặp hệ có khoảng tin cậy 95% bằng paired bootstrap, đơn vị lấy
    mẫu là danh tính probe. Nhóm chỉ được tính "matched FAR" khi số impostor đủ
    để FAR 0,1% có nghĩa (impostor * 0,001 >= 1).
    """
    name=manifest["protocol"]
    rows=manifest["trials"]
    y=labels(rows)
    cluster=np.array([data.cache.identity_ids[r["b"][0]] for r in rows])
    cells=np.array([f"{len(r['a'])}x{len(r['b'])}" for r in rows])
    kinds=np.array([r["kind"] for r in rows])
    scores={}
    train={}
    for kind in ("statistical","residual"):
        with np.load(ROOT/f"{name}-{kind}.npz",allow_pickle=False) as f:
            scores.update({k:f[k] for k in f.files})
        train.update(read(ROOT/f"{name}-{kind}-thresholds.json"))
    # Kiểm tra chéo: điểm B0 tính trong pipeline residual phải trùng với B0 của pipeline thống kê.
    np.testing.assert_allclose(scores.pop("B0-reference"),scores["B0"],atol=2e-7,rtol=1e-6)
    masks=dict(overall=np.ones(len(y),bool),hard=kinds!="random",
               # Nhóm "near": trial có điểm B0 gần ngưỡng (trong khoảng 0,05) - nơi quyết định dễ thay đổi nhất.
               near=np.abs(scores["B0"]-train["B0"])<=.05)
    masks.update({key:cells==key for key in sorted(set(cells))})
    comparisons=(("V1","B0"),("V2","B0"),("V2","V1"),("V4","B0"),("V4","V2"),
                 ("ITO-Residual","B0"),("GPV","B0"),("GPV","V1"),("GPV","V2"),
                 ("GPV","GPV-rotation"),("GPV","GPV-swap"))
    result=dict(fingerprint=manifest["fingerprint"],groups={})
    for key,keep in masks.items():
        yy=y[keep]
        g=cluster[keep]
        positives=int(yy.sum())
        negatives=len(yy)-positives
        # Chỉ ước lượng TAR tại FAR 0,1% khi có ít nhất 1.000 impostor (độ phân giải FAR, mục 4.5.3).
        supported=bool(positives and negatives*FAR>=1)
        panel=dict(positives=positives,impostors=negatives,far_resolution=1/negatives if negatives else None,
                   supported=supported,systems={},paired={})
        result["groups"][key]=panel
        if not positives or not negatives:
            continue
        matched={}
        fixed={}
        for k,val in scores.items():
            s=val[keep]
            _,fixed_metrics=decisions(yy,s,train[k])
            fixed[k]=apply_threshold(s,train[k])
            stat=_metrics(yy,s)
            same=None
            if supported:
                th=stat["operating"]["0.001"]["threshold"]
                matched[k],same=decisions(yy,s,th)
                same.update(threshold=th)
            panel["systems"][k]=dict(auc=stat["roc_auc"],eer=stat["eer"],
                                    partial_auc=float(roc_auc_score(yy,s,max_fpr=FAR)),
                                    locked=dict(threshold=train[k],**fixed_metrics),matched=same)
        for a,b in comparisons:
            da,fix=changes(yy,fixed[a],fixed[b])
            target=matched if supported else None
            def bootstrap_tar(delta):
                """Khoảng tin cậy của hiệu TAR (chỉ tính trên trial genuine), bootstrap theo danh tính probe."""
                pos=yy==1
                def weighted(w):
                    """Trung bình có trọng số bootstrap của delta trên các trial genuine."""
                    return np.average(delta[pos],weights=w[pos]) if w[pos].sum() else np.nan
                return paired_interval(g,weighted,**CI)
            out=dict(auc=paired_interval(g,auc_difference(yy,scores[a][keep],scores[b][keep]),**CI),
                     locked_flips=fix,locked_delta_tar=bootstrap_tar(da),matched_flips=None,matched_delta_tar=None)
            if target is not None:
                delta,out["matched_flips"]=changes(yy,target[a],target[b])
                out["matched_delta_tar"]=bootstrap_tar(delta)
            panel["paired"][f"{a}-{b}"]=out
    return result


def main():
    """Điểm vào dòng lệnh: luôn kiểm tra khóa trước, sau đó chạy giai đoạn được yêu cầu."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("lock","statistical","residual","report"))
    a=p.parse_args()
    torch.set_num_threads(6)
    ROOT.mkdir(parents=True,exist_ok=True)
    data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
    specs=lock(data)
    if a.stage=="lock":
        return
    model=None
    if a.stage=="residual":
        model=ITOResidual().eval()
        model.load_state_dict(read_checkpoint(RES/"checkpoints"/specs["residual"]["checkpoint"])["model"])
    out={}
    for m in sorted(data.validation,key=lambda m:len(m["trials"])):
        validate_protocol(data.cache,m,data.split["validation"],split="validation")
        expected={"ito":264000,"model1":22000}
        if len(m["trials"])!=expected[m["protocol"]]:
            raise ValueError("Unexpected trial count")
        if a.stage=="report":
            name=m["protocol"]
            verified=ROOT/f"{name}_verified.json"
            panel=read(verified) if verified.exists() else compare(data,m)
            if panel["fingerprint"]!=m["fingerprint"]:
                raise ValueError("Verification used a different trial manifest")
            old=read(T10)["protocols"][name]["systems"]["overall"]
            current=panel["groups"]["overall"]["systems"]
            for system in ("B0","V1","V2","V4"):
                if abs(current[system]["auc"]-old[system]["roc_auc"])>1e-8:
                    raise ValueError(f"{name}/{system} differs from T10")
            out[name]=panel
            publish(ROOT/"metrics.json",out)
            print(m["protocol"],"bootstrap complete",flush=True)
        else:
            compute(data,m,specs,model,a.stage)
    if a.stage=="report":
        with (ROOT/"metrics.csv").open("w",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(("protocol","regime","system","auc","eer","partial_auc","tar_at_far_001","matched_far",
                        "locked_tar","locked_far","false_accept","false_reject","impostors"))
            for name,r in out.items():
                for group,m in r["groups"].items():
                    for k,x in m["systems"].items():
                        point=x["matched"] or {}
                        locked=x["locked"]
                        w.writerow((name,group,k,x["auc"],x["eer"],x["partial_auc"],point.get("tar"),point.get("far"),
                                    locked["tar"],locked["far"],locked["false_accept"],locked["false_reject"],
                                    m["impostors"]))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
