# Thứ tự đọc code - Model 2 (V2)

Tài liệu này dẫn đường đọc code của Model 2 cuối cùng (V2: 13 feature + logistic regression) và baseline B0, từ embedding đầu vào đến kết quả final test trong báo cáo. Số dòng `file:dòng` ứng với nhánh `v2-only`.

Các hệ có trong code:

- **B0:** centroid cosine (Model 1), là baseline.
- **V1:** V2 bỏ feature `k_cov` (12 feature). Đây là ablation; preflight T13 cần V1 để tái tạo và kiểm tra.
- **V2:** Model 2 cuối cùng.
- **V3/V4:** biến thể thăm dò ở T10 (`trial_report`, `structure` trong `analyze_variation_signal.py`), dùng cho báo cáo mục 4.9 - 4.10. Không dùng ở final test.

Bản đầy đủ có cả các hướng đã khảo sát rồi loại (ITO-Net, ITO-Residual, GPV/T11, M2-Learned), nằm ở tag `archive/full-models` (xem mục 6). Tài liệu `docs/Bản_thiết_kế_hệ_thống_Project_III.pdf` mô tả thiết kế ITO-Net ban đầu, không phải V2.

---

## 1. Luồng dữ liệu

```
casia_webface_arcface_embeddings.pkl  (921 danh tính, 180.600 embedding 512 chiều, chuẩn L2)
        |
        |  scripts/finalize_ito_dataset.py split      -> results/dataset/split_manifest.json
        |  scripts/finalize_ito_dataset.py prepare    -> data/ito/embeddings.npz
        v                                               data/ito/training_manifest.json
  EmbeddingCache + split theo DANH TÍNH
  train 194 | validation 49 | test 552 | loại 126
        |
        |  authorized_data()  (kiểm tra quyền, fingerprint, tính lại split)
        v
  +-----------------------------------------------------------------+
  | TRAIN (194 danh tính)                                           |
  |  fit_transforms()  -> P [512x32], q [32], h      (cố định)      |
  |  build_protocol()  -> trial train (300/ô ITO, 1.200 cho 3+1)    |
  |  matrix()/features() -> feature [T x 15], V2 = 13 cột đầu       |
  |  StandardScaler + LogisticRegression (BCE + L2)  -> w, b        |
  |  validation_far_threshold() trên điểm train -> ngưỡng khóa      |
  +-----------------------------------------------------------------+
        |                                   ^
        |                                   |  C chọn trên VALIDATION ở T10
        v                                   |  (lưới 0,01 / 0,1 / 1) rồi khóa ở T12
  T10 analyze_variation_signal.py  --------+   (kèm V3/V4 thăm dò, mục 4.9 - 4.10)
  T12 run_t12_final.py     -> so sánh B0/V1/V2 trên validation, khóa cấu hình
      export_t12_v2.py     -> results/t12_final/v2_candidate.json (hệ số đóng băng)
        |
        v
  T13 run_t13_final_test.py preflight -> tái tạo V1/V2, kiểm tra trùng khớp, khóa giao thức + SHA-256 code
  T13 run_t13_final_test.py test      -> MỞ TEST MỘT LẦN (đã chạy):
        build_protocol(552 danh tính test) -> 2.000 genuine + 5 hard + 5 random impostor mỗi genuine
        matrix() với P, q, h đóng băng -> score_head() với w, b đóng băng
        evaluate(): ngưỡng khóa từ train + TAR tại cùng FAR + bootstrap theo danh tính probe
        |
        v
  results/t13_final_test/metrics.json, metrics.csv, paired_comparisons.csv  -> bảng số trong báo cáo
```

---

## 2. Thứ tự đọc từng file

Tổng thời gian ước tính khoảng 4 giờ. Nên mở song song báo cáo, chương 3 và chương 4.

### 1. `src/model2/data/cache.py` - 15 phút
- **Vai trò:** cấu trúc dữ liệu embedding và cách xử lý ảnh trùng.
- **Đọc trước:** lớp `EmbeddingCache` (dòng 53), `_duplicate_groups` (dòng 39), `fingerprint` (dòng 87).
- **Vào / ra:** file `.npz`, trả về `EmbeddingCache` gồm `embeddings [N,512]`, `identity_ids [N]` và `duplicate_groups [N]`.

### 2. `src/model2/data/splits.py` - 15 phút
- **Vai trò:** chia dữ liệu theo danh tính (báo cáo mục 4.2).
- **Đọc trước:** `split_membership` (dòng 38), `validate_split` (dòng 23).
- **Vào / ra:** vào là danh sách thành viên của Model 1 và số ảnh mỗi danh tính; ra là `dict(train, validation, test, excluded)`.

### 3. `src/model2/data/authorized.py` - 10 phút
- **Vai trò:** `authorized_data()` (dòng 42) là cổng nạp dữ liệu duy nhất. Hàm kiểm tra quyền (`verify_authorization`, dòng 33), tính lại split và so với split đã lưu.
- **Vào / ra:** vào là đường dẫn cache và manifest; ra là `TrainingData(cache, split, validation, ...)` (dòng 21).

### 4. `src/model2/eval/protocols.py` - 30 phút ⭐
- **Vai trò:** dựng trial, chọn hard impostor, chống rò rỉ, chọn ngưỡng (báo cáo mục 4.3, 4.5).
- **Đọc trước:** `distinct_rows` (dòng 28), `unit_centroids` (dòng 43), `build_protocol` (dòng 58), `validate_protocol` (dòng 157), `validation_far_threshold` (dòng 211), `apply_threshold` (dòng 233).
- **Vào / ra:**
  - `build_protocol`: vào là cache và danh tính của một tập; ra là manifest có `trials = [dict(a, b, label, kind)]` và `fingerprint`.
  - `validation_far_threshold`: vào là điểm [T] và nhãn [T]; ra là ngưỡng.

### 5. `scripts/analyze_variation_signal.py` - 60 phút ⭐⭐ (trọng tâm)
- **Vai trò:** bộ trích xuất feature và các phép biến đổi học từ train (báo cáo mục 3.6 - 3.9). File này còn chọn C ở T10.
- **Đọc trước, theo thứ tự:**
  1. `fit_transforms` (dòng 196): sinh P, q, h.
  2. `features` (dòng 50): tính 15 feature.
  3. `matrix` (dòng 178).
  4. `trial_report` (dòng 318): fit logistic regression V1 - V4 và chọn C.
  5. Có thể bỏ qua `structure` (dòng 242). Hàm này chỉ dùng cho thí nghiệm mục 4.9.
- **Vào / ra:**
  - `features`: vào là `x [N,512]`, `rows` (trial cùng n_A, n_B), `P [512,32]`, `q [32]`, `h`; ra là `[T,15]`.
  - `fit_transforms`: ra là `(P, q, h)` và phổ trị riêng `[512]`.

### 6. `src/common/metrics.py` và `src/model2/eval/metrics.py` - 10 phút
- **Vai trò:** tính AUC, EER, TAR@FAR (`verification_metrics`, dòng 6), và "TAR tại cùng FAR" (`_metrics`, dòng 13, mục `operating["0.001"]`).

### 7. `src/model2/eval/bootstrap.py` - 15 phút ⭐
- **Vai trò:** khoảng tin cậy bằng paired bootstrap theo danh tính probe (báo cáo mục 4.6).
- **Đọc trước:** `paired_interval` (dòng 35), `auc_stat` (dòng 15).

### 8. `scripts/run_t12_final.py` - 20 phút
- **Vai trò:** khóa cấu hình và so sánh B0, V1, V2 trên validation (báo cáo mục 4.11).
- **Đọc trước:** `lock` (dòng 71), `compute` (dòng 102), `thresholds` (dòng 61), `compare` (dòng 162).

### 9. `scripts/export_t12_v2.py` - 5 phút
- **Vai trò:** xuất gói hệ số V2 đóng băng, gồm P, q, h, mean, scale, w, b và ngưỡng.

### 10. `scripts/run_t13_final_test.py` - 45 phút ⭐⭐
- **Vai trò:** kiểm tra trước (preflight) và chạy final test đúng một lần (báo cáo mục 4.12 - 4.19).
- **Đọc trước:** `preflight` (dòng 124), `run_test` (dòng 356), `score_head` (dòng 104), `evaluate` (dòng 282). Hai hàm `dynamic_bootstrap` (dòng 223) và `two_way` (dòng 260) là phân tích độ nhạy.

### 11. `scripts/finalize_ito_dataset.py` - 15 phút (đọc khi cần giải thích nguồn dữ liệu)
- **Đọc trước:** `create_split` (dòng 80), `validation_manifests` (dòng 121).

### 12. `src/model2/io.py` - 2 phút
- `fingerprint` (dòng 16): SHA-256 của JSON đã sắp khóa, dùng để khóa split, cấu hình và gói mô hình. `publish` (dòng 22): ghi JSON nguyên tử.

---

## 3. Bảng ánh xạ: báo cáo -> hàm -> file:dòng

| Báo cáo | Ký hiệu / nội dung | Hàm, biến trong code | Vị trí |
|---|---|---|---|
| 3.3, 3.3.2 | B0: centroid cosine `c` | `cosine` trong `features`; hàm `b0_centroid_cosine` | `scripts/analyze_variation_signal.py:92`; `src/model2/eval/protocols.py:201` |
| 3.6.1 | `n_A`, `n_B` | `np.full(n, na)`, `np.full(n, nb)` | `scripts/analyze_variation_signal.py:162` |
| 3.6.2 | Residual `R_X` | `da`, `db` | `scripts/analyze_variation_signal.py:98` |
| 3.6.2 | Dispersion `D_A`, `D_B` | `va`, `vb` | `scripts/analyze_variation_signal.py:100` |
| 3.6.3 | Effective evidence `e_A`, `e_B` (eq:evidence) | `features.evidence`, `ea`, `eb` | `scripts/analyze_variation_signal.py:102`, `:114` |
| 3.6.3 | Bandwidth `h` (phân vị 10%) | `distance`, `np.quantile(distance, .1)` | `scripts/analyze_variation_signal.py:237`, `:239` |
| 3.7.1 | Pooled within-person covariance | `cov` trong `fit_transforms` | `scripts/analyze_variation_signal.py:232` |
| 3.7.1 | Population basis `P` [512x32] | `vec[:, -32:][:, ::-1]` | `scripts/analyze_variation_signal.py:235`, `:239` |
| 3.7.2 | Prior scale `q` | `np.sqrt(.8*eig+.2*np.mean(eig))` | `scripts/analyze_variation_signal.py:239` |
| 3.7.2 | `Z_X = R_X P diag(q)^-1 / sqrt(max(n-1,1))` | `features.factor`, `za`, `zb` | `scripts/analyze_variation_signal.py:115`, `:125` |
| 3.7.2 | `C_X = Z_X^T Z_X` | `ca`, `cb` | `scripts/analyze_variation_signal.py:127` |
| 3.7.3 | Chuẩn hóa trace + shrinkage 0,5 (eq:covariance_final) | `ca, cb = (eye*shrink + ...)` | `scripts/analyze_variation_signal.py:134` |
| 3.7.4 | `k_cov` (eq:compatibility) | `cov = -((ca-cb)**2).mean((1, 2))` | `scripts/analyze_variation_signal.py:138` |
| 3.7.6 | Singleton: `C_hat = 0,5 I` | tự động: `da = 0` nên `C = 0` | `scripts/analyze_variation_signal.py:98`, `:134` |
| 3.8 | `delta_D`, `delta_e`, `c*D_A`, `c*D_B` | `va-vb`, `ea-eb`, `cosine*va`, `cosine*vb` | `scripts/analyze_variation_signal.py:163` |
| 3.8 - 3.9 | `phi_V1` = 12 cột đầu, `phi_V2` = 13 cột đầu | `cols=dict(V1=range(12), V2=range(13))`; `[:, :13]` | `scripts/run_t12_final.py:127`; `scripts/export_t12_v2.py:32` |
| 3.10 | Chuẩn hóa feature `(phi - m)/a` | `StandardScaler` (fit trên train); khi chấm test dùng `score_head` | `scripts/export_t12_v2.py:36`; `scripts/run_t13_final_test.py:104` |
| 2.7, 3.10 | Logistic regression, BCE + L2, `C = 1` | `LogisticRegression(C=..., max_iter=1000)` | `scripts/run_t12_final.py:130`; `scripts/export_t12_v2.py:36` |
| 3.10 | Chọn C | lưới `(.01, .1, 1.)` trên validation | `scripts/analyze_variation_signal.py:351`, `:358` |
| 3.11 | Quy trình huấn luyện | `compute`; `export_t12_v2.py` | `scripts/run_t12_final.py:102`; `scripts/export_t12_v2.py:24-45` |
| 3.12 | Suy luận trên test | `transforms`, `matrix`, `model_scores` | `scripts/run_t13_final_test.py:89`, `:391`, `:119` |
| 4.2 | Chia theo danh tính 194/49/552/126 | `split_membership`; kiểm tra lại ở `preflight` | `src/model2/data/splits.py:38`; `scripts/run_t13_final_test.py:151` |
| 4.2 | Validation phân tầng theo số ảnh | `quotas` (5 tầng) | `src/model2/data/splits.py:64` |
| 4.2.1 | Kiểm soát ảnh trùng | `_duplicate_groups`, `distinct_rows`, `blocked` | `src/model2/data/cache.py:39`; `src/model2/eval/protocols.py:28`, `:116` |
| 4.3.1 - 4.3.2 | Giao thức 3+1 và ITO 12 ô | `CELLS`, `A_SIZES`, `B_SIZES` | `src/model2/eval/protocols.py:50`, `:24` |
| 4.3.3 | 5 hard + 5 random impostor | `rankings`, `ranked` / `hard`, `kind` | `src/model2/eval/protocols.py:98`, `:125`, `:137` |
| 4.3.4 | Cùng trial cho mọi mô hình | `model_scores` chấm B0, V1, V2 trên cùng `x` | `scripts/run_t13_final_test.py:119` |
| 4.4 | AUC, EER, TAR@FAR | `verification_metrics`, `_metrics` | `src/common/metrics.py:6`; `src/model2/eval/metrics.py:13` |
| 4.5.1 | Ngưỡng khóa từ train | `thresholds` (điểm train) | `scripts/run_t12_final.py:61`; `scripts/export_t12_v2.py:40`; `scripts/run_t13_final_test.py:186` |
| 4.5.1 | Quy tắc `s >= tau` | `apply_threshold` | `src/model2/eval/protocols.py:233` |
| 4.5.2 | TAR tại cùng FAR | `stat["operating"]["0.001"]` trong `evaluate` | `scripts/run_t13_final_test.py:282` |
| 4.5.3 | Độ phân giải FAR | `support = n*FAR >= 1`; `far_resolution` | `scripts/run_t13_final_test.py:282`; `src/common/metrics.py:6` |
| 4.6 | Paired bootstrap theo probe identity, 1.000 lần | `paired_interval`, `CI` | `src/model2/eval/bootstrap.py:35`, `:52`; `scripts/run_t13_final_test.py:45` |
| 4.9 - 4.10 | Residual intervention, hoán đổi hướng (V3/V4 thăm dò) | `structure`; nhánh `donor` trong `features` | `scripts/analyze_variation_signal.py:242` |
| 4.12 | Chuẩn bị final test, khóa SHA-256 | `preflight`, `code={...}` | `scripts/run_t13_final_test.py:124`, `:206` |
| 4.13 - 4.19 | Kết quả final test | `run_test`, `evaluate` | `scripts/run_t13_final_test.py:356`, `:282` |
| 4.18 | Thay đổi quyết định (flips) | `changes` | `scripts/run_t12_final.py:152` |
| 4.19 | Kết quả theo từng ô (n_A, n_B) | `groups.update({k: cells==k ...})` trong `evaluate` | `scripts/run_t13_final_test.py:282` |
| A.1 | Seed 42, FAR 0,1%, shrinkage 0,5, 32 chiều | `FAR`, `CI`, `shrink=.5`, `eigen[-32:]` | `scripts/run_t13_final_test.py:44-45`; `scripts/analyze_variation_signal.py:50`, `:235` |
| A.2 | Ngưỡng B0 và V2 | `results/t12_final/*-statistical-thresholds.json` | sinh ở `scripts/run_t12_final.py:102` |

---

## 4. Cách chạy từng bước

Lệnh chạy từ thư mục gốc repo bằng `.venv`. Cần cài gói (`pip install -e .`) hoặc đặt `PYTHONPATH=src`.

```powershell
$env:PYTHONPATH = 'src'
$py = '.\.venv\Scripts\python.exe'
```

| Bước | Lệnh | Tham số chính | Đầu ra |
|---|---|---|---|
| 0. Chia split | `& $py scripts/finalize_ito_dataset.py split --config configs/dataset.yaml` | seed 42, quy tắc `distinct_count_rank_quintiles_v1` | `results/dataset/split_manifest.json` |
| 1. Tạo cache + manifest validation | `& $py scripts/finalize_ito_dataset.py prepare --authorization <file.json>` | `validation.full = 2000` genuine/ô, 10 impostor | `data/ito/embeddings.npz`, `data/ito/training_manifest.json` |
| 2. T10 | `& $py scripts/analyze_variation_signal.py` | lưới C {0,01; 0,1; 1}; bootstrap 500 | `results/variation_signal/metrics.json` (`selected_C`) |
| 3. T12 khóa | `& $py scripts/run_t12_final.py lock` | đọc C của V1, V2 từ T10; so nghiêm với `locked_config.json` nếu đã có | `results/t12_final/locked_config.json` (chỉ ghi khi chưa có) |
| 4. T12 chấm điểm | `& $py scripts/run_t12_final.py statistical` | 300 genuine/ô (ITO), 1.200 (3+1) | `*-statistical.npz`, `*-statistical-thresholds.json` |
| 5. T12 so sánh | `& $py scripts/run_t12_final.py report` | bootstrap 1.000 | `results/t12_final/metrics.json`, `.csv` |
| 6. Xuất V2 | `& $py scripts/export_t12_v2.py` |  | `results/t12_final/v2_candidate.json` |
| 7. T13 preflight | `& $py scripts/run_t13_final_test.py preflight` | cần `final_test_protocol_draft.json` (xem mục 5) | `v1_package.json`, `v2_package.json`, `final_test_protocol.json` |
| 8. T13 test | `& $py scripts/run_t13_final_test.py test` | **chỉ chạy được một lần** | `results/t13_final_test/metrics.json`, `*_scores.npz`, `*_test_manifest.json.gz` |
| Kiểm thử | `& $py -m pytest -q` | 11 test | |

> Bước 8 đã chạy xong và `test_access_started.json` đã tồn tại, nên cả `preflight` và `test` sẽ báo lỗi nếu chạy lại. Thiết kế này là cố ý. Các bước 2 - 6 ghi vào `results/` và từ chối ghi đè file đã có; muốn chạy lại để kiểm tra, hãy chạy trên một bản sao của repo.

---

## 5. Chỗ code và báo cáo không khớp hoặc báo cáo chưa nói

Mục này chỉ liệt kê, chưa sửa gì.

1. **Hệ số C không được chọn trên train.**
   - Báo cáo mục 3.10 viết các hệ số được học trên train. Điều này đúng với `w` và `b`.
   - Nhưng C được chọn trên **validation** trong lưới {0,01; 0,1; 1}, theo thứ tự ưu tiên TAR@FAR 0,1%, rồi AUC, rồi C nhỏ hơn (`scripts/analyze_variation_signal.py:351-358`). Kết quả khóa ở `results/t12_final/locked_config.json`: V1, V2 chọn C = 1 cho cả hai giao thức.
   - Báo cáo chỉ ghi C = 1, không nói C được chọn trên validation từ lưới nào.
2. **Công thức prior scale `q` chưa có trong báo cáo.** Báo cáo mục 3.7.2 chỉ viết `q ∈ R^32`. Code dùng `q = sqrt(0,8·λ_k + 0,2·mean(λ_1..λ_32))` (`scripts/analyze_variation_signal.py:239`).
3. **Giới hạn 64 ảnh mỗi danh tính khi ước lượng P, q, h chưa được nêu.** Code lấy ngẫu nhiên tối đa 64 ảnh không trùng mỗi danh tính train, seed 42 (`:227`). Pooled covariance chia cho (số residual − số danh tính) (`:232`).
4. **Cách tính bandwidth h chi tiết hơn báo cáo.** Báo cáo ghi "phân vị 10% của khoảng cách within-identity". Code chỉ lấy khoảng cách giữa các cặp ảnh **liên tiếp** trong mẫu ngẫu nhiên, không lấy mọi cặp (`:237`). Giá trị đóng băng là h = 0,7634.
5. **Số trial train chưa có trong báo cáo.** Mục 3.11 không nêu số trial dùng để fit logistic. Code dùng 300 genuine mỗi ô cho ITO (12 ô, tổng 39.600 trial) và 1.200 cho 3+1 (13.200 trial), 10 impostor mỗi genuine, seed 42.
6. **Hard impostor chưa được mô tả cụ thể.** Báo cáo mục 4.3.3 chỉ ghi "danh tính có centroid gần nhau hơn". Code chọn từ **5 danh tính** có centroid (tính trên mọi ảnh không trùng của danh tính) gần centroid probe nhất. Random impostor chọn đều theo danh tính, không theo ảnh. Impostor dùng **chung ảnh probe** với genuine trial tương ứng.
7. **Ngưỡng và bootstrap khác kế hoạch ghi trong `configs/dataset.yaml`.**
   - `threshold: validation_per_system`, nhưng pipeline cuối lấy ngưỡng từ điểm **train**.
   - `paired_bootstrap.replicates: 2000`, nhưng T12/T13 dùng 1.000 và T10 dùng 500. Giá trị mặc định của `paired_interval` vẫn là 2.000.
   - Báo cáo khớp với code, chỉ lệch so với file cấu hình kế hoạch.
8. **Tên gọi dễ gây hiểu nhầm.**
   - `validation_far_threshold(..., split="validation")` được gọi trên điểm **train**. Tham số `split` chỉ là cờ an toàn.
   - Trial train được dựng bằng `build_protocol(..., split="validation")` vì hàm chỉ chấp nhận "validation" hoặc "test".
   - Không có rò rỉ, nhưng dễ bị hỏi.
9. **`final_test_protocol_draft.json` không do script nào trong repo tạo ra.** `run_t13_final_test.py` đọc file này (dòng 140). Docstring cũ của `export_t12_v2.py` nói "prepare a locked, unexecuted final protocol", nhưng code chỉ ghi `v2_candidate.json`. File nháp có lẽ được tạo thủ công hoặc bằng script chưa commit.
10. **`locked_config.json` vẫn chứa mục của bản đầy đủ.** File khóa gốc có thêm C của V3/V4 và các mục `GPV`, `residual`. Ở nhánh `v2-only`, `lock()` chỉ so các mục của B0/V1/V2 (dữ liệu, split, manifest, C của V1/V2, tham số so sánh) và không ghi lại file. Tương tự, các file điểm `*-statistical.npz` còn cột V4 và GPV; `compare()` chỉ đọc B0, V1, V2.
11. **`CODE` trong `run_t13_final_test.py` (dòng 42) vẫn liệt kê `src/model2/data/sampler.py`.** File này đã chuyển sang `protocols.py` ở nhánh `v2-only`. Danh sách được giữ nguyên vì nó là bản ghi những gì đã được băm khi mở test (`final_test_protocol.json`, mục `code_sha256`). SHA-256 của các file code cũng đã khác từ khi thêm comment, nên `run_test` sẽ từ chối chạy lại; đây đúng là hành vi mong muốn.
12. **Một số phần chưa có unit test.**
    - Đã có test: `build_protocol`, `validate_protocol`, `validation_far_threshold`, `paired_interval`/`auc_stat`, split, cache, đọc export đã kiểm định, `verification_metrics`.
    - **Chưa có test:** `features()` (13 feature, k_cov, trường hợp singleton), `fit_transforms()`, `matrix()` (giữ thứ tự trial), `score_head()`, `thresholds()`, `evaluate()`, `dynamic_bootstrap()`, `two_way()`, `export_t12_v2.py`.
    - Phần V2 hiện chỉ được kiểm tra gián tiếp qua bước tái tạo trong `preflight` (sai số 1e-10).
13. **Một số feature được tính nhưng không thuộc V2.** `features()` trả 15 cột; cột 13 - 14 (explained energy, subspace similarity) chỉ dùng cho V3/V4 thăm dò. Báo cáo mục 4.9 có nhắc, nhưng mục 3.9 không nói vector được tính dư.
14. **Đơn vị bootstrap phụ.** Ngoài bootstrap theo probe identity (chính), T13 còn ghi hai phân tích độ nhạy: bootstrap hai chiều theo danh tính (`two_way`) và bootstrap có ước lượng lại ngưỡng (`dynamic_bootstrap`). Báo cáo chưa nói rõ con số nào lấy từ phân tích nào.

---

## 6. Bản đầy đủ ở tag `archive/full-models`

Nhánh `v2-only` đã xóa (bằng `git rm`) code của ITO-Net, ITO-Residual, GPV/T11, M2-Learned, các script chẩn đoán, notebook, cấu hình huấn luyện và các test tương ứng. Các hàm V2 từng mượn từ những file đó được chuyển nguyên văn:

| Hàm | Vị trí cũ | Vị trí mới |
|---|---|---|
| `fingerprint`, `publish`, `working_set_mib` | `src/model2/train/checkpoint.py`, `scripts/run_ito_residual.py`, `src/model2/train/monitoring.py` | `src/model2/io.py` |
| `TrainingData`, `verify_authorization`, `authorized_data` | `src/model2/train/config.py` | `src/model2/data/authorized.py` |
| `_metrics` | `src/model2/train/validation.py` | `src/model2/eval/metrics.py` |
| `A_SIZES`, `B_SIZES`, `distinct_rows`, `unit_centroids` | `src/model2/data/sampler.py` | `src/model2/eval/protocols.py` |
| `_merge`, `load_config`, `fixture_data` (chỉ cho test) | `src/model2/train/config.py` | `tests/support.py` |

Lệnh khôi phục:

```powershell
git show archive/full-models --stat                               # xem bản đầy đủ
git checkout -b full-models archive/full-models                   # mở toàn bộ bản đầy đủ trên nhánh riêng
git checkout archive/full-models -- scripts/run_t11_geometry.py   # khôi phục một file vào nhánh hiện tại
```
