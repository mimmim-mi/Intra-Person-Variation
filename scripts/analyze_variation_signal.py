"""T10 - Kiểm định thống kê tín hiệu biến thiên và bộ trích xuất feature của Model 2.

File này là "trái tim" của Model 2 cuối cùng (V2): các hàm features(), matrix()
và fit_transforms() được run_t12_final.py, export_t12_v2.py và run_t13_final_test.py
import lại nguyên vẹn, nên mọi con số final test đều đi qua code ở đây.

Vai trò:
  * fit_transforms(): học các phép biến đổi CỐ ĐỊNH từ danh tính train
    (population basis P, prior scale q, bandwidth h) - báo cáo mục 3.6.3, 3.7.1, 3.7.2.
  * features(): tính 15 feature cho mỗi trial (13 feature đầu là V2) - mục 3.6 đến 3.9.
  * trial_report(): huấn luyện logistic regression V1..V4 trên trial train, chọn C
    trên validation (T10), tính metric và bootstrap.
  * structure(): thí nghiệm residual intervention (mục 4.9 - 4.10).

Nguyên tắc chống rò rỉ: mọi đại lượng được "fit" (P, q, h, trọng số logistic,
ngưỡng) chỉ dùng danh tính train; validation chỉ dùng để đo. Tập test không
được đọc trong file này.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_ito_residual import authorized_data, build_protocol, fingerprint, publish
from model2.data.sampler import distinct_rows
from model2.eval.bootstrap import auc_difference, paired_interval
from model2.eval.protocols import apply_threshold, validation_far_threshold, validate_protocol
from model2.train.validation import _metrics

ROOT = Path("results/variation_signal")
CI = dict(replicates=500, seed=42)


def unit(x):
    """Chuẩn hóa L2 theo chiều cuối: x / ||x||.

    Đầu vào: mảng [..., d]. Đầu ra: cùng shape, mỗi vector có độ dài 1.
    clip(1e-12) để tránh chia cho 0 khi vector bằng 0.
    """
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def features(x, rows, basis, prior, bandwidth, donor=None, shrink=.5):
    """Tính vector feature cho một lô trial có CÙNG kích thước (n_A, n_B).

    Đầu vào:
      x         : [N, 512] toàn bộ embedding ArcFace đã chuẩn hóa L2 (cache.embeddings).
      rows      : list trial, mỗi trial là dict(a=[n_A chỉ số], b=[n_B chỉ số], ...).
                  Tất cả trial trong lô phải cùng n_A và cùng n_B (matrix() lo việc gom nhóm).
      basis     : P, [512, 32] - population basis học từ train (fit_transforms).
      prior     : q, [32]      - prior scale học từ train.
      bandwidth : h, số thực   - bandwidth của Gaussian kernel, học từ train.
      donor     : (tùy chọn) [T, n_A] chỉ số ảnh enrollment "thay thế" - chỉ dùng
                  trong thí nghiệm hoán đổi (swap), KHÔNG dùng cho V2 chính thức.
      shrink    : hệ số shrinkage lambda = 0,5 (siêu tham số cố định, mục 3.7.3).

    Đầu ra: (F, speca)
      F     : [T, 15] ma trận feature, cột theo thứ tự:
              0  c        centroid cosine s_B0(A,B)                 (mục 3.3.2)
              1  c^2      cosine bậc hai
              2  n_A      số ảnh enrollment                          (mục 3.6.1)
              3  n_B      số ảnh probe
              4  D_A      dispersion enrollment  (biến va)           (mục 3.6.2)
              5  D_B      dispersion probe       (biến vb)
              6  e_A      effective evidence enrollment (biến ea)    (mục 3.6.3)
              7  e_B      effective evidence probe      (biến eb)
              8  delta_D  = D_A - D_B (hiệu có dấu)                  (mục 3.8)
              9  delta_e  = e_A - e_B (hiệu có dấu)
              10 c*D_A    tương tác cosine - dispersion
              11 c*D_B
              12 k_cov    covariance compatibility (biến cov)        (mục 3.7.4)
              13 explained energy  (chỉ dùng cho V3/V4 khảo sát, không thuộc V2)
              14 subspace similarity (chỉ dùng cho V3/V4 khảo sát)
              V1 = cột 0..11, V2 = cột 0..12.
      speca : [T, rank] bình phương giá trị suy biến của residual enrollment, chỉ
              dùng để báo cáo phổ trong structure().

    Không có tham số nào được học trong hàm này: P, q, h, shrink đều nhận từ ngoài.
    """
    # a: [T, n_A, 512] embedding enrollment, b: [T, n_B, 512] embedding probe.
    a, b = (x[np.array([r[key] for r in rows])] for key in ("a", "b"))
    # Centroid mu_A, mu_B của mỗi tập (mục 2.2.2).
    ac, bc = a.mean(1), b.mean(1)
    # Feature 0: c = cos(mu_A, mu_B) - chính là điểm của baseline B0 (Model 1).
    cosine = (unit(ac)*unit(bc)).sum(-1)
    # Chỉ dùng trong thí nghiệm hoán đổi: thay enrollment bằng tập của danh tính khác
    # nhưng GIỮ cosine gốc, để tách riêng ảnh hưởng của thông tin biến thiên.
    if donor is not None:
        a = x[donor]
    # Ma trận residual R_A, R_B (mục 3.6.2): mỗi ảnh trừ đi centroid của tập.
    da, db = a-a.mean(1, keepdims=True), b-bc[:, None]
    # Feature 4-5: dispersion D_X = ||R_X||_F^2 / max(n_X - 1, 1). Tập 1 ảnh cho D_X = 0.
    va, vb = ((d*d).sum((1, 2))/max(1, d.shape[1]-1) for d in (da, db))

    def evidence(v):
        """Effective evidence e_X của mỗi tập (báo cáo mục 3.6.3, công thức eq:evidence).

        v: [T, n, 512] embedding gốc của tập. ds[i, j] = ||x_i - x_j||^2.
        K_h = exp(-ds / (2 h^2)); rho_i = tổng_j K_h; e_X = tổng_i 1 / rho_i.
        Kết quả nằm trong [1, n]: bằng 1 khi mọi ảnh trùng nhau, gần n khi các ảnh
        cách xa nhau so với h. Trả về [T].
        """
        ds = ((v[:, :, None]-v[:, None, :])**2).sum(-1)
        return (1/np.exp(-ds/(2*bandwidth**2)).sum(-1)).sum(-1)

    # Feature 6-7: effective evidence e_A, e_B (tính trên embedding gốc, không phải residual).
    ea, eb = evidence(a), evidence(b)
    def factor(v):
        """Bước biến đổi residual Z_X của báo cáo mục 3.7.2.

        v: residual [T, n, 512]. Chiếu lên basis P (512 -> 32), chia từng hướng cho
        prior scale q, rồi chia cho sqrt(max(n - 1, 1)):
            Z_X = R_X P diag(q)^-1 / sqrt(max(n_X - 1, 1)).
        Trả về [T, n, 32].
        """
        return ((v @ basis)/prior) / np.sqrt(max(1, v.shape[1]-1))
    # Z_A, Z_B: residual đã chiếu xuống 32 chiều và chuẩn hóa theo q (mục 3.7.2).
    za, zb = factor(da), factor(db)
    # Covariance 32x32: C_X = Z_X^T Z_X.
    ca, cb = za.swapaxes(1, 2)@za, zb.swapaxes(1, 2)@zb
    d = ca.shape[-1]
    eye = np.eye(d)
    # Chuẩn hóa trace rồi shrinkage (mục 3.7.3, công thức eq:covariance_final):
    #   C_tilde = C / (tr(C)/32 + 1e-6)          -> loại bỏ scale tổng thể
    #   C_hat   = 0,5 * I + 0,5 * C_tilde        -> shrink = 0,5 là siêu tham số cố định
    # Tập 1 ảnh: C = 0 nên C_hat = 0,5 I (mục 3.7.6).
    ca, cb = (eye*shrink + (1-shrink)*c/(np.trace(c, axis1=1, axis2=2)[:, None, None]/d+1e-6)
              for c in (ca, cb))
    # Feature 12: k_cov = -(1/32^2) * ||C_hat_A - C_hat_B||_F^2 (mục 3.7.4).
    # Bằng 0 khi hai covariance giống hệt, càng âm khi càng khác.
    cov = -((ca-cb)**2).mean((1, 2))

    def project(u, v):
        """Feature khảo sát "explained energy" và không gian con chính (chỉ cho V3/V4).

        Lấy tối đa 3 hướng chính (SVD) của residual u và đo tỷ lệ năng lượng residual v
        nằm trong không gian con đó. Với tập 1 ảnh, hạng = 0 nên trả về 0.
        Không thuộc 13 feature của V2.
        """
        rank = min(3, u.shape[1]-1)
        if rank == 0 or v.shape[1] == 1:
            return np.zeros(len(u)), np.zeros((len(u), u.shape[2], 0)), np.zeros((len(u), 0))
        _, eig, basis = np.linalg.svd(u, full_matrices=False)
        space = basis[:, :rank].swapaxes(1, 2)
        explained = ((v @ space)**2).sum((1, 2))/((v*v).sum((1, 2))+1e-12)
        return explained, space, eig[:, :rank]**2

    # Estimate principal directions in the original 512-dimensional residual space.
    pa, sa, speca = project(da, db)
    pb, sb, specb = project(db, da)
    sim = ((sa.swapaxes(1, 2)@sb)**2).sum((1, 2))/max(1, min(sa.shape[-1], sb.shape[-1]))
    na, nb = a.shape[1], b.shape[1]
    n = len(rows)
    # Ghép theo đúng thứ tự bảng feature của báo cáo (mục 3.9). V1 = 12 cột đầu, V2 = 13 cột đầu.
    return np.column_stack((cosine, cosine**2, np.full(n, na), np.full(n, nb), va, vb, ea, eb,
                            va-vb, ea-eb, cosine*va, cosine*vb, cov, (pa+pb)/2, sim)), speca


def grouped(rows):
    """Gom chỉ số trial theo kích thước (n_A, n_B).

    Lý do: features() xử lý theo lô bằng mảng numpy nên mọi trial trong một lô
    phải cùng số ảnh. Trả về dict {(n_A, n_B): [chỉ số trial theo thứ tự gốc]}.
    """
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((len(r["a"]), len(r["b"])), []).append(i)
    return groups


def matrix(x, rows, transforms, donors=None):
    """Tính ma trận feature [T, 15] cho toàn bộ danh sách trial, giữ nguyên thứ tự trial.

    Đầu vào: x [N, 512]; rows là danh sách trial; transforms = (P, q, h) từ
    fit_transforms(); donors (tùy chọn) dùng cho thí nghiệm hoán đổi enrollment.
    Trial được gom theo (n_A, n_B) và xử lý theo lô 128 để tiết kiệm bộ nhớ;
    kết quả được ghi trở lại đúng vị trí ban đầu (out[ix]).
    Đây là hàm duy nhất tạo feature cho cả train, validation và test.
    """
    out = np.empty((len(rows), 15))
    for indices in grouped(rows).values():
        for start in range(0, len(indices), 128):
            ix = indices[start:start+128]
            out[ix], _ = features(x, [rows[i] for i in ix], *transforms,
                                  donor=np.array([donors[i] for i in ix]) if donors is not None else None)
    return out


def fit_transforms(cache, pools, identities):
    """Học các phép biến đổi cố định của Model 2 CHỈ từ danh tính train.

    Báo cáo: mục 3.7.1 (population basis P), 3.7.2 (prior scale q), 3.6.3 (bandwidth h).

    Đầu vào:
      cache      : EmbeddingCache (toàn bộ embedding).
      pools      : {danh tính: [chỉ số ảnh không trùng lặp]} (distinct_rows).
      identities : danh sách danh tính dùng để fit - luôn là data.split["train"].
                   Truyền pools chứa nhiều danh tính hơn cũng không sao vì chỉ
                   các danh tính trong identities được dùng.

    Các bước:
      1. Với mỗi danh tính train, lấy ngẫu nhiên tối đa 64 ảnh (seed 42).
         Giới hạn 64 ảnh để danh tính nhiều ảnh không lấn át covariance chung.
      2. Residual = embedding - centroid của chính danh tính đó.
      3. Pooled within-person covariance = R^T R / (số residual - số danh tính)
         (mỗi danh tính mất 1 bậc tự do vì đã trừ centroid).
      4. Phân rã trị riêng; P = 32 vector riêng ứng với 32 trị riêng lớn nhất.
      5. q = sqrt(0,8 * lambda_k + 0,2 * trung bình(lambda_1..lambda_32)).
         Pha 20% trị riêng trung bình để hướng có trị riêng nhỏ không bị chia
         cho số quá nhỏ (một dạng shrinkage của chính scale).
      6. h = phân vị 10% của khoảng cách giữa các cặp ảnh LIÊN TIẾP trong mẫu
         ngẫu nhiên của mỗi danh tính (xấp xỉ khoảng cách within-identity).

    Đầu ra: ((P [512,32], q [32], h float), toàn bộ trị riêng giảm dần [512]).
    Các con số 64, 32, 0,8/0,2, 10% và seed 42 là siêu tham số cố định, không
    được tinh chỉnh trên validation hay test.
    """
    rng = np.random.default_rng(42)
    # Bước 1: tối đa 64 ảnh không trùng lặp mỗi danh tính TRAIN (siêu tham số cố định).
    groups = [cache.embeddings[rng.choice(pools[key], min(len(pools[key]), 64), replace=False)]
              for key in sorted(identities)]
    # Bước 2: residual so với centroid của chính danh tính đó.
    residuals = np.concatenate([g-g.mean(0) for g in groups])
    # Bước 3: pooled within-person covariance [512, 512].
    cov = residuals.T @ residuals/(len(residuals)-len(groups))
    eigen, vec = np.linalg.eigh(cov)
    # Bước 4: eigh trả trị riêng tăng dần, nên lấy 32 giá trị cuối rồi đảo thành giảm dần.
    eig = eigen[-32:][::-1]
    # Bước 6: khoảng cách giữa các ảnh liên tiếp (thứ tự ngẫu nhiên) của cùng danh tính.
    distance = np.concatenate([np.linalg.norm(g[1:]-g[:-1], axis=-1) for g in groups])
    # Trả về (P, q, h). Bước 5: q = sqrt(0,8 lambda + 0,2 mean(lambda)); h = phân vị 10% khoảng cách.
    return (vec[:, -32:][:, ::-1].copy(), np.sqrt(.8*eig+.2*np.mean(eig)), float(np.quantile(distance, .1))), eigen[::-1]


def structure(cache, pools, ids, transforms, na, nb):
    """Thí nghiệm residual intervention (báo cáo mục 4.9 - 4.10), không dùng cho V2.

    Với mỗi danh tính, ghép tập enrollment thật (genuine) với một tập "donor" lấy
    từ danh tính gần nhất sao cho cosine và dispersion gần bằng nhau (caliper
    0,05 và 0,25 trên log-variance). Khi đó khác biệt còn lại giữa hai tập chủ yếu
    là HƯỚNG biến thiên, nên có thể kiểm tra feature covariance có thật sự nhận
    ra hướng biến thiên riêng theo danh tính hay không.
    Đầu ra: dict thống kê (số cặp khớp, độ cân bằng, AUC và khoảng tin cậy
    của từng feature 12-14).
    """
    rng = np.random.default_rng(42)
    ids = sorted(k for k in ids if len(pools[k]) >= na+nb)
    x = cache.embeddings
    centers = unit(np.array([x[pools[k]].mean(0) for k in ids]))
    ranks = np.argsort(-(centers@centers.T), axis=1)
    samples, closest = [], []
    for i, key in enumerate(ids):
        for _ in range(16):
            rows = rng.choice(pools[key], na+nb, replace=False)
            candidates = [ids[j] for j in ranks[i] if j != i][:16]
            probe = rows[na:]
            allowed = [np.asarray(pools[k]) for k in candidates]
            allowed = [v[~np.isin(cache.duplicate_groups[v], cache.duplicate_groups[probe])] for v in allowed]
            negs = [rng.choice(v, na, replace=False) for v in allowed if len(v) >= na for _ in range(3)]
            if not negs:
                continue
            a = x[rows[:na]]
            b = x[probe]
            donor = x[negs]
            target_cos = float(unit(a.mean(0)) @ unit(b.mean(0)))
            donor_cos = unit(donor.mean(1)) @ unit(b.mean(0))
            target_var = np.sum((a-a.mean(0))**2)/(na-1)
            donor_var = ((donor-donor.mean(1, keepdims=True))**2).sum((1,2))/(na-1)
            cos_gap = np.abs(donor_cos-target_cos)
            var_gap = np.abs(np.log((donor_var+1e-8)/(target_var+1e-8)))
            choice = int(np.argmin((cos_gap/.05)**2+(var_gap/.25)**2))
            candidate = (key, dict(a=rows[:na], b=probe), dict(a=negs[choice], b=probe))
            closest.append(candidate)
            if cos_gap[choice] <= .05 and var_gap[choice] <= .25:
                samples.append(candidate)
    result = dict(eligible_identities=len(ids), attempts=len(ids)*16, matched=len(samples))
    if not closest:
        return result
    result["support"] = "caliper_matched" if samples else "closest_only_unmatched_cosine"
    cluster, pos, neg = zip(*(samples if samples else closest))
    p, n = matrix(x, pos, transforms), matrix(x, neg, transforms)
    result["analyzed_identities"] = len(set(cluster))
    result["analyzed_pairs"] = len(cluster)
    # Center and rescale donor residuals to the genuine gallery centroid and variance.
    # This counterfactual controls both exactly. Compatibility features below are
    # invariant to those translations and positive scales by construction.
    r = [x[np.asarray([row["a"] for row in subset])] for subset in (pos,neg)]
    base, donor = [v-v.mean(1,keepdims=True) for v in r]
    scale = np.linalg.norm(base,axis=(1,2))/np.linalg.norm(donor,axis=(1,2)).clip(1e-12)
    translated = r[0].mean(1,keepdims=True)+scale[:,None,None]*donor
    result["recenter_rescale_max_error"] = dict(
        centroid=float(np.max(np.linalg.norm(translated.mean(1)-r[0].mean(1),axis=-1))),
        dispersion=float(np.max(np.abs(np.linalg.norm(translated-translated.mean(1,keepdims=True),axis=(1,2))
                                       -np.linalg.norm(base,axis=(1,2))))))
    result["balance"] = {key: float(np.abs(p[:, i]-n[:, i]).mean())
                         for key, i in (("cosine",0),("dispersion",4),("effective_evidence",6))}
    result["features"] = {}
    for key, i in (("covariance",12),("explained_energy",13),("subspace_similarity",14)):
        delta = p[:, i]-n[:, i]
        result["features"][key] = dict(
            means=[float(p[:, i].mean()),float(n[:, i].mean())],
            paired_dz=float(delta.mean()/delta.std(ddof=1)) if len(delta)>1 and delta.std()>0 else None,
            paired_ci=paired_interval(cluster, lambda w: np.average(delta, weights=w), **CI),
            auc=float(roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))], np.r_[p[:, i],n[:, i]])))
    result["cross_reconstruction_fraction"] = [float(1-p[:, 13].mean()), float(1-n[:, 13].mean())]
    spectra = np.concatenate([features(x, pos[i:i+64], *transforms)[1] for i in range(0,len(pos),64)])
    result["top3_eigenvalues"] = np.median(spectra/(na-1), axis=0).tolist()
    return result


def trial_report(train, val, y, yt, rows, cache, swapped):
    """Huấn luyện và đánh giá V1..V4 trên một giao thức (T10).

    Đầu vào:
      train, val : ma trận feature [T, 15] của trial train / validation.
      y, yt      : nhãn validation / train (1 = genuine, 0 = impostor).
      rows       : trial validation (để lấy kích thước và loại impostor).
      cache      : để tra danh tính probe (đơn vị bootstrap).
      swapped    : feature validation sau khi hoán đổi enrollment (đối chứng V4-swap).

    Điểm cần lưu ý khi bảo vệ:
      * Trọng số logistic và mean/scale của StandardScaler học trên TRAIN.
      * Hệ số regularization C được CHỌN trên VALIDATION trong lưới {0,01; 0,1; 1}
        theo thứ tự ưu tiên: TAR@FAR 0,1% -> AUC -> C lớn hơn. Kết quả chọn được
        ghi vào selected_C rồi được khóa ở T12 (V2 chọn C = 1 cho cả hai giao thức).
      * Ngưỡng "train_threshold" lấy từ điểm số TRAIN (validation_far_threshold
        được gọi với split="validation" chỉ là cờ kiểm tra; dữ liệu truyền vào là train).
    Đầu ra: dict chứa metric từng hệ, so sánh cặp và C đã chọn.
    """
    # Ngưỡng B0 tại FAR 0,1% xác định trên điểm TRAIN (tham số split chỉ là cờ kiểm tra).
    train_threshold = validation_far_threshold(train[:,0], yt, split="validation")
    width = .05  # locked before computing any validation metrics
    region = np.abs(val[:,0]-train_threshold) <= width
    sizes = np.array([(len(r["a"]),len(r["b"])) for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    # Đơn vị bootstrap = danh tính PROBE: mọi trial cùng probe identity được lấy lại cùng nhau,
    # vì các trial này không độc lập (mục 4.6).
    clusters = np.array([cache.identity_ids[r["b"][0]] for r in rows])
    blocks = dict(V1=list(range(12)), V2=list(range(13)), V3=list(range(12))+[13,14], V4=list(range(15)))
    scores, train_scores, picked, models = {"B0":val[:,0]}, {"B0":train[:,0]}, {}, {}
    for key, cols in blocks.items():
        variants = []
        # Chọn C trên validation: lưới {0,01; 0,1; 1}. Trọng số luôn được fit trên train (yt).
        for penalty in (.01,.1,1.):
            model = make_pipeline(StandardScaler(),LogisticRegression(C=penalty,max_iter=1000))
            model.fit(train[:,cols],yt)
            score = model.decision_function(val[:,cols])
            m = _metrics(y,score)
            variants.append((m["operating"]["0.001"]["tar"],m["roc_auc"],-penalty,score,model))
        # Tiêu chí chọn: TAR@FAR 0,1% cao nhất, hòa thì AUC, hòa tiếp thì -C lớn nhất (C nhỏ nhất).
        _, _, penalty, scores[key], models[key] = max(variants, key=lambda t:t[:3])
        picked[key] = -penalty
        train_scores[key] = models[key].decision_function(train[:,cols])
    # Replace variation compatibility only. Preserve B0, dispersion, size and evidence exactly.
    counter = val.copy()
    counter[:,12:] = swapped[:,12:]
    scores["V4-swap"] = models["V4"].decision_function(counter)
    train_scores["V4-swap"] = train_scores["V4"]
    from sklearn.linear_model import Ridge
    controlled = {}
    for name, col in (("covariance",12),("cross_reconstruction",13),("subspace",14)):
        reg=make_pipeline(StandardScaler(),Ridge(alpha=10.))
        reg.fit(train[:,:12],train[:,col])
        residual=val[:,col]-reg.predict(val[:,:12])
        controlled[name]={}
        for stratum, keep in (("overall",np.ones(len(y),bool)),("near",region),
                              ("both_multishot",(sizes[:,0]>=2)&(sizes[:,1]>=2))):
            if len(np.unique(y[keep]))==2:
                yy=y[keep]
                vv=residual[keep]
                def contrast(w):
                    positive=yy==1
                    return (np.average(vv[positive],weights=w[positive])-np.average(vv[~positive],weights=w[~positive])
                            if w[positive].sum() and w[~positive].sum() else np.nan)
                controlled[name][stratum]=dict(auc=float(roc_auc_score(yy,vv)),
                    gap=paired_interval(clusters[keep],contrast,**CI), trials=int(keep.sum()))
    result = dict(conditional_features=controlled,train_b0_threshold=train_threshold, width=width, selected_C=picked, systems={}, paired={})
    overall = {key:_metrics(y,s) for key,s in scores.items()}
    positive = y==1
    regions = dict(overall=np.ones(len(y),bool), hard=(kinds!="random"), near=region,
                   low_enrollment=(sizes[:,0]<=3), enrollment_3to5=(sizes[:,0]>=3)&(sizes[:,1]>=2))
    for key, mask in regions.items():
        if len(np.unique(y[mask]))<2:
            continue
        result["systems"][key] = {}
        for model, score in scores.items():
            stat = _metrics(y[mask],score[mask])
            accept = apply_threshold(score, overall[model]["operating"]["0.001"]["threshold"])
            frozen = apply_threshold(score,validation_far_threshold(train_scores[model],yt,split="validation"))
            stat.update(pooled_threshold_tar=float(accept[mask&positive].mean()),
                        pooled_threshold_far=float(accept[mask&~positive].mean()),
                        train_threshold_tar=float(frozen[mask&positive].mean()),
                        train_threshold_far=float(frozen[mask&~positive].mean()))
            result["systems"][key][model] = stat
        result["paired"][key] = {}
        for a,b in (("V1","B0"),("V2","V1"),("V3","V1"),("V4","B0"),("V4","V1"),("V4","V4-swap")):
            p1,p0 = (apply_threshold(scores[m],overall[m]["operating"]["0.001"]["threshold"]) for m in (a,b))
            delta = p1.astype(int)-p0
            pos=positive[mask]
            diff=delta[mask]
            tar=lambda w: np.average(diff[pos],weights=w[pos]) if w[pos].sum() else np.nan
            result["paired"][key][f"{a}-{b}"] = dict(
                auc=paired_interval(clusters[mask],auc_difference(y[mask],scores[a][mask],scores[b][mask]),**CI),
                tar=paired_interval(clusters[mask],tar,**CI),
                flips=[int((mask & (positive==label) & (delta==direction)).sum())
                       for label,direction in ((1,1),(1,-1),(0,-1),(0,1))])
    return result


def main():
    """Chạy toàn bộ T10 trên train + validation và ghi results/variation_signal/.

    Thứ tự: nạp dữ liệu đã được cấp quyền -> fit_transforms trên train -> dựng trial
    train (300 genuine mỗi ô ITO, 1.200 cho 3+1; 10 impostor / genuine) -> thí
    nghiệm structure -> feature + trial_report cho từng giao thức validation.
    """
    torch.set_num_threads(6)
    ROOT.mkdir(parents=True, exist_ok=True)
    data = authorized_data("data/ito/embeddings.npz","data/ito/training_manifest.json")
    cache = data.cache
    # Chỉ nạp ảnh của train + validation. Danh tính test không xuất hiện ở bước này.
    pools = {k:v for k,v in distinct_rows(cache).items() if k in set(data.split["train"]+data.split["validation"])}
    # P, q, h học CHỈ từ danh tính train.
    transform, eigen = fit_transforms(cache,pools,data.split["train"])
    # Trial TRAIN để học logistic: dựng từ danh tính train (split="validation" chỉ là nhãn hợp lệ
    # của build_protocol, không có nghĩa là dùng dữ liệu validation).
    train_manifest = build_protocol(cache,data.split["train"],split="validation",protocol="ito",
                                    genuine_per_cell=300,impostors_per_genuine=10,seed=42)
    manifests = {m["protocol"]:m for m in data.validation}
    for m in manifests.values():
        validate_protocol(cache,m,data.split["validation"],split="validation")
    output = dict(train_fingerprint=train_manifest["fingerprint"],train_pca_spectrum=eigen.tolist(),
                  evidence_bandwidth=transform[-1], structure={}, protocols={})
    for a,b in ((16,16),(8,8),(5,5),(3,3)):
        for split in ("train","validation"):
            key=f"{split}-{a}x{b}"
            output["structure"][key]=structure(cache,pools,data.split[split],transform,a,b)
            print(key,output["structure"][key]["matched"],flush=True)
        publish(ROOT/"structure.json",output)
    for name,manifest in manifests.items():
        if name=="ito":
            source=train_manifest
        else:
            source=build_protocol(cache,data.split["train"],split="validation",protocol=name,
                                  genuine_per_cell=1200,impostors_per_genuine=10,seed=42)
        tr,va=source["trials"],manifest["trials"]
        train,val=(matrix(cache.embeddings,r,transform) for r in (tr,va))
        # Pick a different-identity gallery from the existing hard trials with identical probe/size.
        rng=np.random.default_rng(42)
        gallery_groups={}
        for i,r in enumerate(va):
            if r["kind"]=="hard":
                gallery_groups.setdefault((tuple(r["b"]),len(r["a"])),[]).append(i)
        donors=[]
        available=0
        matched_gaps=[]
        for i,r in enumerate(va):
            owner=cache.identity_ids[r["a"][0]]
            candidates=[j for j in gallery_groups.get((tuple(r["b"]),len(r["a"])),())
                        if cache.identity_ids[va[j]["a"][0]]!=owner]
            if candidates:
                distance=(np.abs(val[candidates,0]-val[i,0])/.05
                          +np.abs(val[candidates,4]-val[i,4])/.1+np.abs(val[candidates,6]-val[i,6]))
                j=candidates[int(np.argmin(distance))]
                gap=np.abs(val[j,[0,4,6]]-val[i,[0,4,6]])
                if gap[0]<=.05 and gap[1]<=.15 and gap[2]<=.75:
                    available+=1
                    matched_gaps.append(gap)
                else:
                    j=i
            else:
                j=i
            donors.append(va[j]["a"])
        swapped=matrix(cache.embeddings,va,transform,donors)
        output["protocols"][name]=trial_report(train,val,np.array([r["label"] for r in va]),
                                               np.array([r["label"] for r in tr]),va,cache,swapped)
        output["protocols"][name].update(fingerprint=manifest["fingerprint"], swap_eligible=available, trials=len(va),
            swap_mean_gaps=np.mean(matched_gaps,axis=0).tolist() if matched_gaps else None)
        publish(ROOT/"metrics.json",output)
        print(name,"complete",flush=True)
    with (ROOT/"metrics.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("protocol","group","system","auc","eer","tar_pooled","far_pooled","tar_train_threshold","far_train_threshold"))
        for protocol,result in output["protocols"].items():
            for group,systems in result["systems"].items():
                for system,r in systems.items():
                    writer.writerow((protocol,group,system,*(r[k] for k in ("roc_auc","eer","pooled_threshold_tar",
                                      "pooled_threshold_far","train_threshold_tar","train_threshold_far"))))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
