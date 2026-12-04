"""Export deterministic V2 coefficients and prepare a locked, unexecuted final protocol."""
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
        t,_=fit_transforms(data.cache,distinct_rows(data.cache),data.split["train"])
        basis,prior,bandwidth=t
        package=dict(dataset=config["cache"],split=config["split"],basis=basis.tolist(),
                     prior_scale=prior.tolist(),bandwidth=bandwidth,covariance_shrinkage=.5,protocols={})
        for protocol,count in (("model1",1200),("ito",300)):
            tr=build_protocol(data.cache,data.split["train"],split="validation",protocol=protocol,
                              genuine_per_cell=count,impostors_per_genuine=10,seed=42)
            train=matrix(data.cache.embeddings,tr["trials"],t)[:,:13]
            y=labels(tr["trials"])
            c=config["V"][protocol]["V2"]
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000)).fit(train,y)
            scaler,head=(step for _,step in model.steps)
            score=model.decision_function(train)
            th=thresholds({"B0":train[:,0],"V2":score},y)
            package["protocols"][protocol]=dict(C=c,train_manifest=tr["fingerprint"],mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),weights=head.coef_[0].tolist(),intercept=float(head.intercept_[0]),
                thresholds=th)
        package["fingerprint"]=fingerprint(package)
        publish(ROOT/"v2_candidate.json",package)
