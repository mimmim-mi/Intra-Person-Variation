# Project III — ITO-Net v2.3

Model 2 của Project III dùng ITO-Net v2.3 cho xác minh danh tính từ các tập
embedding ArcFace có sẵn. Model 1 được dùng để đối chiếu giao thức. Trạng thái
quyền dữ liệu và các gate được ghi trong các tài liệu của dự án.

- [Hợp đồng kiến trúc](docs/ITO_V23_ARCHITECTURE_CONTRACT.md)
- [Quyền sử dụng embedding](docs/data_rights.md)
- [Notebook smoke ITO-Net](notebooks/00_ito_smoke.ipynb) · [Hướng dẫn chạy](notebooks/README.md)

## Cài đặt và chạy trên Windows CPU

Dùng Python 3.11. Nếu workspace đã có `.venv`, dùng interpreter của môi trường đó.

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python311/python.exe'
& $python311 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
```

The ITO trainer is available from the repository root. Each new run needs a
fresh output directory. The smoke profile uses an internal fixture and runs
all three phases.

```powershell
$env:PYTHONPATH = 'src'
$itoRun = Join-Path 'checkpoints' ('ito-smoke-' + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m model2.train smoke --config configs/smoke.yaml --output $itoRun --max-iterations 1
& .\.venv\Scripts\python.exe -m model2.train smoke --config configs/smoke.yaml --resume (Join-Path $itoRun 'latest.pt')
& .\.venv\Scripts\python.exe -m model2.train validate --fixture --config configs/smoke.yaml --resume (Join-Path $itoRun 'latest.pt')
```

Real training uses `train --config configs/base.yaml --cache PATH --manifest PATH
--output NEW_DIRECTORY`. The JSON manifest must carry verified authorization
(`training_authorized`, `source`, `terms`, `verified_by`, `verified_on`,
`source_sha256`), `dataset` fingerprint, verified `membership` (cleaned,
development, test and excluded IDs), `split`, `split_fingerprint`, and fixed
`validation` manifests. Optional `light_validation` manifests support interim
monitoring. The official source rights and membership are currently pending.

Use `configs/pilot.yaml --pilot-iterations 500` for an authorized pilot, with
1,000, 3,000 and 5,000 as additional choices. Use `--phase 1`, `--phase 2a`
or `--phase 2b` to stop after one named phase. A new phase 2a run needs
`--initialize-from` a completed phase 1 checkpoint. For phase 2b use the
`accepted-2a.pt` artifact from a completed 2a run. Full-state resume uses
`--resume` in the original run directory with the same effective configuration.
Remove `--fixture` and supply the authorized cache and manifest for real
validation. Per-iteration metrics and rollback events are recorded in
`events.jsonl`.

## Benchmark CPU

```powershell
& .\.venv\Scripts\python.exe scripts/benchmark_ito.py --output results/benchmark/ito-rerun
```

Lệnh chạy ba pha trên fixture, ghi JSON/CSV và so 4/6/8/10/16 luồng.

<details>
<summary>Tài liệu tham chiếu cho pipeline M2-Learned cũ</summary>

Dự án nghiên cứu: **Exploiting Identity-Specific Within-Person Variation in
Face Embedding Space for Face Verification**. Mục tiêu là kiểm tra liệu thông
tin phân tán trong enrollment có bổ sung cho điểm danh tính hay không.
Chưa có kết quả nghiên cứu trên embeddings thật; synthetic chỉ kiểm thử phần mềm.

`main` chứa cấu hình/mã chung, `model1` dành cho Model 1 của Kiên,
`model2` dành cho triển khai này. Mã Model 1 chưa có trong snapshot ban đầu.
Không commit dữ liệu, `.venv`, kết quả hoặc checkpoint. Không cần train hay
tải ArcFace: đầu vào là embeddings từ backbone pretrained, frozen.

## 1. Model 1 và Model 2

Model 1/B0: lấy trung bình embeddings enrollment rồi tính cosine với probe.
Model 2: kết hợp cosine gốc, cosine qua identity MLP và một correction từ
relative Gaussian compatibility của probe với phân phối enrollment.
Không mặc định xem covariance là đặc trưng variation riêng của danh tính;
đây là giả thuyết cần thực nghiệm và ablation.

| Mô-đun | Đầu vào → đầu ra | Vai trò |
|---|---|---|
| `common/dataset.py` | NPZ → split/trials/episodes | Kiểm tra dữ liệu, sampling và chống lẫn danh tính |
| `projection.py` | 512 → 64 | PCA cố định, lưu mean và projection |
| `covariance.py` | `[N,64]` → `[64,64]` | Covariance mẫu, pooled prior và shrinkage |
| `identity.py` | 512 → 256 → 128 | Linear, ReLU, Linear dùng chung enrollment/probe |
| `shrinkage.py` | 5 features → 32 → 1 | ReLU, sigmoid, sinh trọng số shrinkage |
| `matching.py` | residual/covariance → scalar | Cholesky và linear solve, không tính inverse |
| `model.py` | `[B,N,512]`, `[B,512]` → scores | Fusion và các điểm trung gian |
| `train.py` | config → checkpoint | Episodic training và early stopping |
| `evaluate.py` | checkpoint + NPZ → CSV/JSON/PNG | Metrics chung và theo N |
| `ablations.py` | config → nhiều mô hình | Dùng một protocol cho mọi baseline |

Model cũng nhận một episode `[N,512]`, `[512]`. Batch được nhóm theo N,
không padding enrollment. Khác N được xử lý trong các batch riêng.

## 2. Công thức và quy tắc thống kê

Cho embeddings đã L2-normalize, enrollment có N ảnh:

```text
m = mean(x_i)                          s0 = cosine(p, m)
hI = mean(fI(x_i))                     sI = cosine(fI(p), hI)
y_i = (x_i - mean_train) @ P           yp = (p - mean_train) @ P
muA = mean(y_i)
SA = sum((y_i-muA)(y_i-muA)^T)/(N-1)   khi N>=2
SA = 0                                khi N=1
```

Cosine chuẩn hóa vector ngay khi tính. PCA dùng SVD trên embeddings của
train identities, không whitening. Cần ít nhất 65 train samples cho PCA 64D;
rank thấp vẫn có thể khiến một số chiều thiếu thông tin.

Prior thô dùng pooled within-class estimator:

```text
Sigma_w_raw = sum_k sum_j (y_kj - mean_k)(y_kj - mean_k)^T
              / sum_k(n_k - 1)
W = symmetrize(Sigma_w_raw) + epsilon I
SA_reg = symmetrize(SA) + epsilon I
Sigma_A = W + wA * (SA_reg - W)
```

Đây là trọng số theo degrees of freedom, không phải trung bình đều covariance
của các danh tính. Cần ít nhất một danh tính train có hai ảnh. `epsilon` là
ridge tuyệt đối trong không gian PCA; phải chọn bằng validation và giữ cố định
khi test. Prior được regularize đúng một lần.

Features shrinkage chỉ lấy từ enrollment:

1. `log(1+N)`.
2. `log(1+trace(SA)/trace(W))`: dispersion tương đối với prior.
3. `sum(eigenvalue²)/max(trace(SA)²,1e-12)`: độ tập trung phổ.
4. `log(1+max_eigenvalue/(trace(W)/64))`.
5. `log(1+trace(SA)/(N*trace(W)))`: proxy sai số centroid, nhỏ hơn nghĩa là ổn định hơn dưới giả định ảnh độc lập.

Feature 2 và 5 có tương quan, cần kiểm tra bằng ablation sau này. Không có
quality metadata nên không sử dụng quality feature. Feature không dùng probe,
label hay thống kê của validation/test.

```text
wA = sigmoid(MLP(features))             # learned
wA = (N-1)/(N-1+kappa)                  # M2-stat
wA = 0                                # bắt buộc khi N=1
d = yp - muA
CA = (1+1/N) Sigma_A
Cw = (1+1/N) W
L(d,C) = -0.5 * (d^T solve(C,d) + logdet(C))
delta_raw = L(d,CA) - L(d,Cw)
delta_V = lambda_v * tanh(softplus(raw_gamma) * delta_raw)
logit = softplus(alpha0)*s0 + softplus(alphaI)*sI + bias + delta_V
score = sigmoid(logit)
```

`lambda_v > 0` cố định theo config; gamma dương có học. Covariance SPD nhờ ridge
và trọng số trong [0,1]. Với wA=0, Sigma_A bằng chính W, nên delta_raw và delta_V
bằng 0, bao gồm N=1. Không tự thêm jitter riêng vào một nhánh để làm sai điều kiện
này: Cholesky thất bại thì báo lỗi. Có thể tăng epsilon bằng validation.

Điểm variation là **relative Gaussian compatibility**, không phải likelihood
ratio đầy đủ giữa cùng và khác danh tính. Score sigmoid **chưa được hiệu chuẩn
thành xác suất**. Output có `s0`, `s_I`, `w_A`, `delta_raw`, `delta_V`, `logit`, `score`.

## 3. Dữ liệu thực

Đặt file tại `data/embeddings.npz`, gồm:

| Key | Kiểu / shape | Ý nghĩa |
|---|---|---|
| `embeddings` | float32 `[M,512]` | Finite, L2 norm gần 1 (tolerance 1e-3) |
| `identity_ids` | int hoặc Unicode `[M]` | Mã danh tính nhất quán |
| `sample_ids` | int hoặc Unicode `[M]` | Mã ảnh duy nhất |
| `synthetic` | bool scalar, optional | True chỉ với dữ liệu kiểm thử |

Không dùng object arrays/pickle. Loader báo lỗi thay vì âm thầm chuẩn hóa lại.
Nếu Kiên có CSV, tensor hoặc schema khác, viết adapter chuyển về hợp đồng này;
chưa giả định định dạng chưa được cung cấp. Cần kiểm tra ảnh trùng, danh tính
trùng mã và quy trình ArcFace/align trước khi xuất embeddings.

Protocol mặc định chia danh tính train/validation/test khoảng 60/20/20 bằng seed,
mỗi split ít nhất hai danh tính; yêu cầu ít nhất sáu danh tính tổng cộng. Có thể
cung cấp protocol JSON riêng cùng schema khi cần split cố định theo benchmark.
PCA và W chỉ fit trên train; chỉ validation chọn checkpoint và threshold.
Không dùng test để chọn cấu hình. Fingerprint gồm embeddings, identity IDs,
sample IDs và thứ tự: evaluation yêu cầu chính NPZ của protocol, không phải file
test được sắp xếp lại hoặc subset riêng.

Positive probe không nằm trong enrollment. Negative thuộc danh tính khác.
Mỗi N có đúng nửa positive/nửa negative. Sampler chọn enrollment identity có
ít nhất N+1 ảnh cho cả hai lớp để tránh confound do eligibility. Nếu không có
identity đủ ảnh, báo lỗi; hãy cấu hình N nhỏ hơn, không âm thầm bỏ N.
Các danh tính ít ảnh hơn vẫn có thể là negative probe.

## 4. Tái lập môi trường Windows

`requirements-lock.txt` ghi lại toàn bộ phiên bản của môi trường đã kiểm tra.
Có thể thay dòng cài requirements bằng `-r requirements-lock.txt` trên cùng
Python/Windows để tái tạo môi trường. Lock Windows không bảo đảm tương thích
binary trên hệ điều hành khác. Không cần activate hoặc đổi PATH/Execution Policy.

## 5. Chạy kiểm thử và synthetic smoke test

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m model2_learned.synthetic
& .\.venv\Scripts\python.exe -m model2_learned.train --config configs/smoke.yaml
& .\.venv\Scripts\python.exe -m model2_learned.evaluate --checkpoint checkpoints/synthetic/best.pt --data data/synthetic/embeddings.npz --output results/synthetic/evaluation
```

Synthetic có 12 danh tính giả, mỗi danh tính 12 vector. Smoke chạy 2 epochs,
N thuộc {1,2,3,5,10}. Các chỉ số trong `results/synthetic` **không phải bằng chứng
khoa học**. `gradients.json` ghi max L2 gradient norm quan sát được cho identity
và shrinkage; cả hai phải finite và >0 trong smoke M2-learned.

## 6. Training thật và evaluation

Chỉnh đường dẫn và tham số trong `configs/model2.yaml`, sau đó:

```powershell
& .\.venv\Scripts\python.exe -m model2_learned.train --config configs/model2.yaml
& .\.venv\Scripts\python.exe -m model2_learned.evaluate --checkpoint checkpoints/model2/best.pt --data data/embeddings.npz --output results/model2
```

BCEWithLogitsLoss và AdamW train identity MLP, shrinkage và fusion. Enrollment
sizes mặc định {2,3,5,10}; N=1 được hỗ trợ. Training sinh episode mới mỗi epoch,
validation/test dùng trial manifest cố định. Early stopping theo validation BCE.
`semi_hard: false` mặc định. Khi bật, chọn negative cosine gần nhất nhưng thấp hơn
positive cosine, fallback random nếu không có; chỉ áp dụng train, không đổi eval trials.

Evaluation có ROC-AUC, EER (nội suy giao điểm FAR/FNR), empirical TAR@FAR 1e-2
và 1e-3, ROC và histogram. TAR dùng operating point có FAR thực nghiệm không vượt
target, không nội suy lạc quan. `far_resolution=1/negative_count` và cờ supported
cảnh báo khi không đủ negative trials. Có 1.000 negatives vẫn chưa đủ bảo đảm
ước lượng FAR 1e-3 đáng tin cậy; trial lặp/cùng danh tính cũng không độc lập.
Threshold quyết định lấy từ validation theo điểm gần EER; test chỉ áp dụng
threshold đó. EER test là mô tả ROC, không dùng làm threshold triển khai.

## 7. Ablations và so sánh công bằng

```powershell
& .\.venv\Scripts\python.exe -m model2_learned.ablations --config configs/model2.yaml
& .\.venv\Scripts\python.exe -m model2_learned.ablations --config configs/model2.yaml --variants M2-fixed-vs-learned
```

| Variant | Thiết lập |
|---|---|
| B0 | Raw ArcFace centroid cosine, không train fusion |
| B1 | Train s0 + sI + bias; không variation |
| M2-stat | Fixed shrinkage theo N và kappa >0 |
| M2-learned | Learned shrinkage |
| M2-no-variation | Cùng thiết lập B1; giữ tên để đối chiếu ablation |
| M2-no-identity-MLP | Bỏ sI khỏi fusion |
| M2-fixed-vs-learned | Alias chạy M2-stat và M2-learned riêng |

Mỗi variant được train riêng với cùng seed và protocol. B1 và M2-no-variation
là cùng công thức theo brief, không phải hai phương pháp độc lập. B0 chỉ là
comparator cosine trong M2 harness, không sửa hoặc thay thế implementation của
Kiên. Gửi `trials.json` và quy ước sample IDs cho Model 1 để dùng đúng trial;
không so sánh các bảng metrics từ trial khác nhau.

## 8. Output và tái lập

- `results/protocol.json`: split, sample-ID trials, seed, fingerprint dữ liệu.
- `checkpoints/model2/best.pt`: model buffers/weights, PCA, W, config, protocol,
  danh tính fit preprocessing, epoch và validation threshold.
- `history.json`, `config.json`, `gradients.json`: thông tin training.
- Evaluation: `metrics.json`, `scores.csv`, `trials.json`, `roc.csv`, `roc.png`,
  `score_distributions.png`. `scores.csv` giữ điểm trung gian cho từng trial.
- Ablations: checkpoint riêng và `ablations.json` tổng hợp.

Seed mặc định 42; bật deterministic algorithms và một CPU thread. Checkpoint
chỉ load state bằng `weights_only=True`. Không bảo đảm bitwise reproducibility
giữa phiên bản thư viện, CPU/GPU hoặc driver khác nhau. Lưu lock, config và
protocol kèm thí nghiệm. Khi thay dataset hoặc trial config, dùng đường dẫn
protocol/output mới; pipeline từ chối protocol không khớp thay vì ghi đè.

`device: cpu` mặc định. GPU: cài bản PyTorch phù hợp phần cứng theo
[hướng dẫn chính thức](https://pytorch.org/get-started/locally/), đặt `device: cuda`
trong YAML và `--device cuda` khi evaluate. Kiểm tra `torch.cuda.is_available()`;
không đổi CPU/GPU giữa các baseline nếu muốn so sánh thời gian. Pipeline xử lý
covariance float32, không bật mixed precision cho Cholesky.

## 9. Giới hạn nghiên cứu

Chưa có embeddings thật nên chưa có kết luận về độ chính xác hoặc cải thiện.
Learned shrinkage không được tuyên bố là phát minh mới khi chưa đối chiếu
tài liệu. Cần bổ sung PLDA/Mahalanobis/global covariance baseline trước khi
đưa ra kết luận về giá trị variation.

Các rủi ro cần báo cáo: ít train identities, ảnh enrollment tương quan,
variation trong ArcFace có thể yếu, covariance không ổn định khi N nhỏ,
overfitting của MLP/shrinkage, PCA có thể ưu tiên between-person variation,
và khả năng dữ liệu benchmark trùng dữ liệu train backbone. Synthetic không
đánh giá các rủi ro này. Cần chạy nhiều seed, nghiên cứu độ nhạy epsilon/kappa,
phân tích correction/weights theo N và confidence intervals theo identity.

Triển khai dùng API [PyTorch Cholesky](https://docs.pytorch.org/docs/stable/generated/torch.linalg.cholesky.html)
và [scikit-learn ROC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html).

</details>
