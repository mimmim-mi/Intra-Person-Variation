# Project III - Model 2 (V2): xác thực khuôn mặt từ tập embedding ArcFace

Repo chứa Model 2 cuối cùng của Project III (**V2**: 13 feature + logistic regression)
và baseline **B0** (centroid cosine của Model 1) dùng để so sánh. Đầu vào là embedding
ArcFace 512 chiều đã trích sẵn từ CASIA-WebFace; backbone giữ cố định, không huấn luyện lại.

- [Thứ tự đọc code, bảng ánh xạ báo cáo -> code, cách chạy](docs/THU_TU_DOC_CODE.md)
- [Chốt dữ liệu và split](docs/DATASET_FINALIZATION.md) · [Khôi phục artifact Model 1](docs/MODEL1_ARTIFACT_RECOVERY.md) · [Quyền sử dụng embedding](docs/data_rights.md)

## Các hệ được so sánh

| Hệ | Mô tả | Vai trò |
|---|---|---|
| B0 | Cosine giữa centroid enrollment và centroid probe | Baseline (Model 1) |
| V1 | V2 bỏ feature `k_cov` (12 feature) | Ablation; preflight T13 cần V1 |
| V2 | 13 feature (cosine, số ảnh, dispersion, effective evidence, tương tác, `k_cov`) + `StandardScaler` + `LogisticRegression` (BCE + L2, C = 1) | Model 2 cuối cùng |

V3/V4 là biến thể thăm dò ở T10 (`scripts/analyze_variation_signal.py`), dùng cho
phân tích ở báo cáo mục 4.9 - 4.10. Hai biến thể này không dùng ở final test.

## Quy trình

| Bước | Script | Kết quả |
|---|---|---|
| Chốt split, cache, manifest validation | `scripts/finalize_ito_dataset.py split` / `prepare` | `results/dataset/`, `data/ito/` |
| T10: kiểm định tín hiệu biến thiên, chọn C | `scripts/analyze_variation_signal.py` | `results/variation_signal/` |
| T12: khóa cấu hình, so sánh B0/V1/V2 trên validation | `scripts/run_t12_final.py lock` / `statistical` / `report` | `results/t12_final/` |
| Xuất gói V2 đóng băng | `scripts/export_t12_v2.py` | `results/t12_final/v2_candidate.json` |
| T13: preflight và final test (đã chạy, chỉ mở test một lần) | `scripts/run_t13_final_test.py preflight` / `test` | `results/t13_final_test/` |

Lệnh và tham số chi tiết nằm ở [docs/THU_TU_DOC_CODE.md](docs/THU_TU_DOC_CODE.md#4-cách-chạy-từng-bước).
**Không chạy lại `run_t13_final_test.py test`:** test đã được mở một lần và script sẽ từ chối chạy lại.

## Cài đặt (Windows, Python 3.11, CPU)

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python311/python.exe'
& $python311 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
& .\.venv\Scripts\python.exe -m pytest -q
```

`requirements-lock.txt` ghi phiên bản chính xác của môi trường đã kiểm tra (numpy,
scipy, scikit-learn, PyYAML, pytest và phụ thuộc). Có thể cài bằng `-r requirements-lock.txt`
trên cùng Python/Windows. Pipeline V2 không cần PyTorch.

Không commit dữ liệu, `.venv`, `results/` hoặc checkpoint.

## Notebook đọc hiểu V2

`notebooks/01_v2_walkthrough.ipynb` dẫn qua V2 so với B0 bằng tiếng Việt:
- split theo danh tính;
- P, q, h học từ train;
- 13 feature và đóng góp `w_i · z_i` của từng feature trên một trial genuine và một trial impostor;
- ROC trên validation;
- đối chiếu kết quả final test với báo cáo;
- (tùy chọn) tái tạo hệ số V2.

Notebook chỉ đọc: không dùng danh tính test, không gọi `preflight`/`run_test`, không ghi vào `results/` hay `data/`. File được lưu kèm kết quả đã chạy, nên mở ra là xem được ngay; muốn chạy lại thì cần `data/ito/` và `results/` như khi chạy pipeline.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
```

- **VS Code:** mở file `.ipynb`, chọn kernel là interpreter `.venv\Scripts\python.exe` của repo, rồi chạy *Run All*.
- **Jupyter:** chạy `& .\.venv\Scripts\python.exe -m jupyter lab` từ thư mục gốc repo, mở `notebooks/01_v2_walkthrough.ipynb`.

Notebook tự tìm thư mục gốc repo (nơi có `pyproject.toml`), nên không cần đặt `PYTHONPATH`. Phần 7 (tái tạo hệ số) chậm hơn các phần khác, từ vài giây đến khoảng một phút tùy máy; đặt `RUN_SLOW = False` để bỏ qua.

## Cấu trúc thư mục

```
scripts/   finalize_ito_dataset.py, analyze_variation_signal.py, run_t12_final.py,
           export_t12_v2.py, run_t13_final_test.py
src/common/metrics.py         AUC, EER, TAR@FAR
src/model2/io.py              fingerprint SHA-256, ghi JSON nguyên tử, đo bộ nhớ
src/model2/data/              đọc export đã kiểm định, cache, split theo danh tính, cổng quyền dữ liệu
src/model2/eval/              giao thức trial, ngưỡng FAR, metric, paired bootstrap
configs/dataset.yaml          cấu hình chốt dữ liệu
configs/base.yaml, smoke.yaml chỉ dùng để dựng fixture cho test (tests/support.py)
tests/                        kiểm thử dữ liệu, giao thức, bootstrap, metric
notebooks/01_v2_walkthrough.ipynb   notebook đọc hiểu V2 so với B0 (chỉ đọc)
```

`configs/base.yaml` và `configs/smoke.yaml` chỉ được `tests/support.py` đọc để dựng
dữ liệu giả lập nhỏ cho test. Hai file này còn chứa các khóa cấu hình huấn luyện của
ITO-Net (bản đầy đủ), nhưng repo này **không có bước huấn luyện mạng**: V2 chỉ fit
`StandardScaler` + `LogisticRegression` trong `run_t12_final.py` / `export_t12_v2.py`.

## Code đã dùng khi mở test

Final test (T13) được mở lúc 2026-12-03 23:42 (`results/t13_final_test/test_access_started.json`).
SHA-256 của 4 file code được khóa trong `results/t13_final_test/final_test_protocol.json`
(mục `code_sha256`) khớp với nội dung các file đó ở commit
**`f0a7ccb`** ("Implement ITO-Net v2.3 and streamline project files"). Commit này được tạo
lúc 2026-12-04 10:12, sau khi chạy test, và chứa đúng code đã dùng để chấm test.

| File (lúc mở test) | Cách khớp |
|---|---|
| `scripts/run_t13_final_test.py` | Nội dung ở `f0a7ccb`, xuống dòng LF, riêng dòng cuối CRLF |
| `scripts/analyze_variation_signal.py` | Nội dung ở `f0a7ccb`, xuống dòng CRLF |
| `src/model2/eval/protocols.py` | Nội dung ở `f0a7ccb`, xuống dòng LF, riêng dòng cuối CRLF |
| `src/model2/data/sampler.py` | Nội dung ở `f0a7ccb`, xuống dòng LF, riêng dòng cuối CRLF |

Git lưu file với xuống dòng LF, nên `git show f0a7ccb:<file> | sha256sum` chỉ khớp sau khi
đổi về kiểu xuống dòng của working copy lúc đó (như bảng trên). Các commit sau
(`cb44bf5` thêm comment, nhánh `v2-only` chuyển hàm) đổi nội dung file nên SHA-256 khác;
vì vậy `run_t13_final_test.py test` từ chối chạy lại. Để xem đúng code đã chấm test:
`git checkout f0a7ccb -- <file>` trên một nhánh riêng, hoặc `git show f0a7ccb:<file>`.

## Bản đầy đủ (các hướng đã khảo sát)

Nhánh này chỉ giữ V2 và B0. Code của các hướng đã khảo sát rồi loại (ITO-Net,
ITO-Residual, GPV/T11, M2-Learned), các script chẩn đoán, notebook và cấu hình
huấn luyện nằm ở tag **`archive/full-models`**. Tài liệu
`docs/Bản_thiết_kế_hệ_thống_Project_III.pdf` mô tả thiết kế ITO-Net ban đầu,
không phải V2.

```powershell
git show archive/full-models --stat                      # xem commit của bản đầy đủ
git checkout -b full-models archive/full-models          # mở bản đầy đủ trên một nhánh riêng
git checkout archive/full-models -- scripts/run_ito_residual.py   # khôi phục một file vào nhánh hiện tại
```
