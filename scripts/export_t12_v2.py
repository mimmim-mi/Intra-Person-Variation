"""Xuất gói hệ số V2 đóng băng và chuẩn bị giao thức final test (chưa chạy).

Gói results/t12_final/v2_candidate.json chứa mọi thứ cần để chấm điểm V2 mà
không cần học lại: P, q, h, hệ số shrinkage 0,5, và cho mỗi giao thức: C,
mean/scale của StandardScaler, trọng số w, hệ số chệch b, ngưỡng train.
Tất cả được học từ trial TRAIN; C lấy từ cấu hình đã khóa ở T12.
"""
import json

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_variation_signal import distinct_rows, fit_transforms, matrix
from run_t12_final import ROOT, authorized_data, build_protocol, fingerprint, labels, publish, thresholds


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
        config=json.loads((ROOT/"locked_config.json").read_text())
        # P, q, h học từ danh tính train.
        t,_=fit_transforms(data.cache,distinct_rows(data.cache),data.split["train"])
        basis,prior,bandwidth=t
        package=dict(dataset=config["cache"],split=config["split"],basis=basis.tolist(),
                     prior_scale=prior.tolist(),bandwidth=bandwidth,covariance_shrinkage=.5,protocols={})
        # Số genuine mỗi ô cho trial train: 1.200 với 3+1 (1 ô), 300 với ITO (12 ô).
        for protocol,count in (("model1",1200),("ito",300)):
            tr=build_protocol(data.cache,data.split["train"],split="validation",protocol=protocol,
                              genuine_per_cell=count,impostors_per_genuine=10,seed=42)
            train=matrix(data.cache.embeddings,tr["trials"],t)[:,:13]
            y=labels(tr["trials"])
            c=config["V"][protocol]["V2"]
            # Hàm loss: binary cross-entropy + L2 (scikit-learn: 0,5||w||^2 + C * tổng BCE), solver lbfgs.
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000)).fit(train,y)
            scaler,head=(step for _,step in model.steps)
            score=model.decision_function(train)
            # Ngưỡng FAR 0,1% tính trên điểm train - đây là ngưỡng khóa dùng cho final test.
            th=thresholds({"B0":train[:,0],"V2":score},y)
            package["protocols"][protocol]=dict(C=c,train_manifest=tr["fingerprint"],mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),weights=head.coef_[0].tolist(),intercept=float(head.intercept_[0]),
                thresholds=th)
        package["fingerprint"]=fingerprint(package)
        publish(ROOT/"v2_candidate.json",package)
