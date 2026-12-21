"""Chấm các phép can thiệp hình học (rotation, swap) của GPV tại ngưỡng train không đổi.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2). Đọc manifest đã lưu ở T11, fit GPV trên train, lấy ngưỡng FAR 0,1% từ điểm
train, rồi đếm số quyết định thay đổi khi quay hoặc hoán đổi residual.
"""
import gzip
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from run_t11_geometry import (ROOT, authorized_data, transforms, matrix, fit, labels, combined,
                              validation_far_threshold, publish)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
        t=transforms(data.cache,np.random.default_rng(42).permutation(data.split["train"]))
        choice=json.loads((ROOT/"selection.json").read_text())["selected"]
        out={}
        for name in ("model1","3x3","5x5","8x8","16x16","ito"):
            files=[ROOT/f"{k}-{name}.json.gz" for k in ("train","validation")]
            until=time.monotonic()+360
            while not all(path.is_file() for path in files):
                if time.monotonic()>until:
                    raise FileNotFoundError(files)
                time.sleep(3)
            rows=[]
            for path in files:
                with gzip.open(path,"rt",encoding="utf-8") as stream:
                    rows.append(json.load(stream)["manifest"]["trials"])
            x,g,_=matrix(data.cache,rows[0],t,False,choice)
            v,h,n=matrix(data.cache,rows[1],t,True,choice)
            yt,y=map(labels,rows)
            train=combined(x,g[choice])
            model=fit(train,yt)
            threshold=validation_far_threshold(model.decision_function(train),yt,split="validation")
            predictions={k:model.decision_function(combined(v,h[k]))>=threshold
                         for k in (choice,"rotation","swap")}
            base=predictions[choice]
            out[name]={k:dict(tar=float(pred[y==1].mean()),far=float(pred[y==0].mean()),
                              changes=int((pred!=base).sum())) for k,pred in predictions.items()}
            publish(ROOT/"locked_interventions.json",out)
