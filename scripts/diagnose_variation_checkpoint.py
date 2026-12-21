"""Chẩn đoán chỉ đọc checkpoint ITO-Residual (T10). Lan truyền ngược chỉ để đo gradient, không cập nhật trọng số.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_ito_residual import batches, authorized_data, ITOResidual, EpisodeSampler, publish, read_checkpoint
from model2.losses.personal import consistency_matrix
from model2.train.config import load_config

ROOT = Path("results/variation_signal")
CHECK = Path("results/ito_residual/checkpoints")


def quantile(x):
    """Các phân vị 0, 5, 50, 95, 99, 100%."""
    return np.quantile(x, [0,.05,.5,.95,.99,1]).tolist()


def load(path):
    """Nạp ITO-Residual từ checkpoint ở chế độ eval."""
    model = ITOResidual()
    model.load_state_dict(read_checkpoint(path)["model"])
    return model.eval()


@torch.no_grad()
def inspect(data, model, alpha):
    """Thu các đại lượng trung gian (cross_gain, within_gain, gain, correction) và độ lệch của operator cá nhân so với operator population, theo ô và nhãn."""
    columns = defaultdict(lambda: defaultdict(list))
    for manifest in data.light_validation:
        for (a,b), rows, args in batches(data.cache,manifest):
            o = model(*args,alpha=alpha)
            s = o.population.cache.sources.operator
            ai,bi,am,bm = args[1:]
            for label in (0,1):
                which = torch.tensor([r["label"]==label for r in rows])
                current = columns[f"{a}x{b}/{label}"]
                for name in ("cross_gain","within_gain","gain","correction"):
                    current[name].extend(getattr(o,name)[which].tolist())
                for key, z, ix, mask, gamma in (
                    ("self_a",o.operators.a_with_a,ai,am,o.gamma_a),
                    ("self_b",o.operators.b_with_b,bi,bm,o.gamma_b),
                    ("cross_a",o.operators.b_with_a,bi,bm,o.gamma_a),
                    ("cross_b",o.operators.a_with_b,ai,am,o.gamma_b),
                ):
                    delta = torch.linalg.matrix_norm(z-s[ix])
                    active = which[:,None]&mask&(gamma[:,None]>0)
                    current["gamma_delta_"+key].extend(delta[active].tolist())
                    current["delta_"+key].extend((delta/gamma[:,None].clamp_min(1e-12))[active].tolist())
    return {cell:{key:dict(n=len(x),quantiles=quantile(x) if x else None,
                            saturation_at_095=float(np.mean(np.abs(x)>=.95)) if x else None)
                  for key,x in group.items()} for cell,group in columns.items()}


def gradients(data, model, alpha, cfg):
    """Đo gradient của loss personal trên vài batch train (không gọi optimizer)."""
    sampler=EpisodeSampler(data.cache,data.split["train"],seed=42,**cfg["sampler"])
    _, ids=np.unique(data.cache.identity_ids,return_inverse=True)
    model.train()
    model.set_stage("personal")
    model.alpha=alpha
    groups={name:list(getattr(model,name).parameters()) for name in ("relation","memory","personal_operator")}
    groups["head"]=[model.raw_cross,model.raw_within,model.personal_scale,model.personal_bias]
    params=sum(groups.values(),[])
    values=defaultdict(lambda:defaultdict(list))
    geometry=[]
    for _ in range(12):
        batch=next(sampler)
        rows=batch.sample_indices
        a,b,am,bm,y=(torch.from_numpy(getattr(batch,k)) for k in ("a_indices","b_indices","a_mask","b_mask","labels"))
        o=model(torch.from_numpy(data.cache.embeddings[rows]),a,b,am,bm)
        owner,duplicate=torch.from_numpy(ids[rows]),torch.from_numpy(data.cache.duplicate_groups[rows])
        loss=model.loss_personal(o,y,owner,duplicate)
        for name in ("verification","discrimination","consistency","total"):
            grads=iter(torch.autograd.grad(getattr(loss,name),params,allow_unused=True,retain_graph=name!="total"))
            for key, ps in groups.items():
                g=[v for v in (next(grads) for _ in ps) if v is not None]
                values[name][key].append(float(sum(float(v.square().sum()) for v in g)**.5))
        with torch.no_grad():
            q0,q1,q2=consistency_matrix(model.consistency_operators(o,owner,duplicate,split="train")).unbind(1)
            within=(q0-q1).square().sum((-2,-1))
            between=(q0-q2).square().sum((-2,-1))
            geometry.append(dict(within=float(within.mean()),between=float(between.mean()),
                                 hinge_active=float((within-between+.5>0).float().mean()),loss=float(loss.consistency)))
    return {k:{g:quantile(x) for g,x in v.items()} for k,v in values.items()},geometry


@torch.no_grad()
def reconstruction(data, model, epsilon, prior):
    """So sánh lỗi tái tạo genuine và impostor với epsilon và prior cho trước."""
    manifest=next(m for m in data.light_validation if m["protocol"]=="model1")
    out=defaultdict(list)
    stats=model.evidence_ema.snapshot()
    for _,rows,args in batches(data.cache,manifest):
        o=model(*args,mode="population").population
        y=np.array([r["label"] for r in rows])
        for direct in (o.a_to_b,o.b_to_a):
            norm=direct.relation.square().sum(-1)
            fixed=(direct.cost+epsilon*prior)/(norm+epsilon)
            own=(direct.cost+stats.epsilon_squared*stats.mean_population_cost)/(norm+stats.epsilon_squared)
            for kind,label in (("genuine",1),("impostor",0)):
                for key,v in (("raw",direct.cost),("fixed",fixed),("own",own)):
                    out[f"{kind}_{key}"].extend(v.mean((-2,-1))[y==label].tolist())
    return {k:float(np.mean(v)) for k,v in out.items()}


def main():
    """Chạy các chẩn đoán và ghi kết quả."""
    torch.manual_seed(42)
    torch.set_num_threads(6)
    ROOT.mkdir(parents=True,exist_ok=True)
    data=authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
    cfg=load_config(Path("configs/ito_residual.yaml"))
    old=json.loads(Path("results/ito_residual/metrics.json").read_text())
    final=load(CHECK/"personal-05000.pt")
    pop=load(CHECK/"population-01000.pt")
    torch.manual_seed(42)
    initial=ITOResidual().eval()
    stats=pop.evidence_ema.snapshot()
    eps,prior=float(stats.epsilon_squared),float(stats.mean_population_cost)
    report=dict(weights={},validation={},gradients={},consistency={},reconstruction={},
                fixed_epsilon=eps,fixed_prior=prior)
    systems=old["protocols"]["ito"]["groups"]["overall"]
    report["threshold_case"]=dict(examples=old["protocols"]["ito"]["decision_examples"],
                                 b0=systems["B0"]["operating"]["0.001"],
                                 p=systems["NEW-P"]["operating"]["0.001"])
    for step,model in ((0,initial),(1000,pop)):
        report["reconstruction"][step]=reconstruction(data,model,eps,prior)
    for step in (500,1000,3000,5000):
        model=final if step==5000 else load(CHECK/f"personal-{step:05d}.pt")
        report["weights"][step]=[float(F.softplus(model.raw_cross).detach()),float(F.softplus(model.raw_within).detach())]
        report["gradients"][step],report["consistency"][step]=gradients(data,model,cfg["alpha"],cfg)
        print("diagnostic checkpoint",step,flush=True)
    final.eval()
    report["validation"]=inspect(data,final,old["alpha"])
    publish(ROOT/"checkpoint_diagnostics.json",report)


if __name__=="__main__":
    main()
