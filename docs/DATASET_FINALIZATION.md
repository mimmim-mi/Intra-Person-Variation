# T08B · Chốt dữ liệu và sẵn sàng huấn luyện

**Split đã chốt. Cache, validation thực nghiệm và pilot đang chờ xác minh quyền dữ liệu.** T08B dùng membership Model 1 first-final kiểm theo Git blob `37275ae9e3fc9b4277e929b86d99180e54bcecd8`. Thay đổi so với PDF là chia 243 dev thành train/validation để giải quyết tình trạng 0 danh tính train. Giữ đúng 552 test, 126 excluded và các file split gốc.

## Split và kiểm tra dữ liệu

Seed 42. Sắp xếp dev theo số embedding hợp lệ phân biệt theo byte, tie-break bằng ID, rồi chia 5 strata theo thứ hạng. Phân bổ 49 validation theo tỷ lệ với phần dư lớn nhất, cho quota 10/10/10/10/9. Lấy mẫu bằng NumPy PCG64 từ từng stratum. Dùng thống kê count, không dùng verification metrics hay variation score để chia. Kiểm bằng mã độc lập với thứ tự đầu vào đảo ngược và so toàn bộ membership, số ảnh/ID với file Model 1 đã hash.

| Split | ID | Embedding gốc | Vector phân biệt | Dòng trùng | Nhóm trùng | ID ≥8 vector |
|---|---:|---:|---:|---:|---:|---:|
| Train | 194 | 38.911 | 38.746 | 165 | 164 | 194 |
| Validation | 49 | 10.202 | 10.163 | 39 | 39 | 49 |
| Test | 552 | 110.159 | 109.588 | 571 | 569 | 552 |
| Excluded | 126 | 21.328 | 21.231 | 97 | 96 | 126 |
| Tổng | 921 | 180.600 | 179.728 | 872 | 868 | 921 |

| Split | Ảnh/ID min · Q1 · median · Q3 · max | Vector phân biệt/ID thấp nhất |
|---|---|---:|
| Train | 100 · 125,25 · 160 · 232,75 · 802 | 99 |
| Validation | 101 · 127 · 167 · 240 · 628 | 101 |
| Test | 100 · 122 · 160 · 236,25 · 651 | 95 |
| Excluded | 100 · 112,5 · 138,5 · 190 · 710 | 99 |

Các split disjoint, hợp chứa đúng 921 ID, excluded không giao train/validation/test. Không tìm thấy nhóm vector trùng khác ID. PKL được kiểm bằng opcode và buffer FP32 dưới SHA-256 đã biết. Không deserialize pickle, không tính score trên test.

- [Split manifest](../results/dataset/split_manifest.json), SHA-256 file `f9a8bd9ab8d521130e47d98e7953a042afd04bcebb478a52236cacfe9efa3acb`.
- Fingerprint split chuẩn hóa `698f1d292d4959737113c9d8b69b9cebcc9c04c6c6558ea7d28764918b9d5238`.
- PKL SHA-256 `ed7e075f0e584b75d8d72ff5036acb4ff39d1aff48c0ea640d82fdf53ef570b1`. Fingerprint cache sẽ được tính sau khi import hợp lệ.

Cache giữ đủ 921 ID cùng các dòng excluded để truy vết và kiểm fingerprint. Manifest chặn mọi dòng excluded khỏi các pool sử dụng. Trong sampler và protocol, một nhóm vector trùng byte chỉ lấy đại diện theo dòng gốc xuất hiện đầu tiên. Cả hai hệ dùng cùng chính sách. Nhóm trùng byte chỉ đo được vector y hệt, chưa xác nhận ảnh khác tên có nội dung độc lập. E4 tắt vì thiếu norm trước chuẩn hóa.

## Protocol khóa trước khi mở test

Mốc **97,29%** là historical Model 1 trong PDF, chưa tái lập. **97,156%** là centroid mean K=3 của cohort heuristic-filtered lưu trong Git. **B0 trên split mới** là một thực nghiệm riêng, sẽ tính lại từ cùng trial với ITO-Net. Trial first-final thiếu chỉ chặn tái lập mốc lịch sử.

Config đóng gói hai giao thức mới, 12 ô ITO và 3 enrollment + 1 probe. Sau khi được phép tạo cache, build full validation cố định trên cả 49 ID với 2.000 genuine và 20.000 impostor trên mỗi ô, cân bằng hard/random. Monitoring lấy 200 bundle đầu mỗi ô của full, với một genuine và 10 impostor cùng probe mỗi bundle. Full và monitoring seal fingerprint riêng. Không dùng test để chọn hạng mục validation.

Khi test được mở ở nhiệm vụ sau, B0 và ITO-Net sẽ chấm cùng một manifest trên 552 ID, chung image index, kích thước và duplicate policy. Mỗi hệ lấy threshold của chính nó từ **full validation**. Giữ threshold cố định khi tính TAR/FAR test, báo ROC-AUC/EER và ROC TAR tách riêng. Dùng percentile CI 95% của 2.000 lần bootstrap ghép cặp theo probe identity, seed 42. Mỗi lượt rút dùng chung cluster và trọng số cho hai hệ. CI này phản ánh biến thiên trên cụm probe có điều kiện theo threshold đã khóa. T08B khóa thông số, chưa sinh trial hoặc tính metric test.

## Pilot

CPU FP32 6 luồng, seed 42, P=32, K=8, N=256, E=64. Sampler có 6 batch đầy cho mỗi vòng hoán vị 194 ID, hai ID dư đổi theo vòng. Tỷ lệ lượt lấy ảnh dưới đây là số draw chia 38.746 vector phân biệt train, không phải số lượt mỗi ảnh đều được thấy.

| Iteration | Vòng hoàn tất | Lượt lấy ảnh | Draw / pool |
|---:|---:|---:|---:|
| 500 | 83 | 128.000 | 3,30 |
| 1.000 | 166 | 256.000 | 6,61 |
| 3.000 | 500 | 768.000 | 19,82 |
| 5.000 | 833 | 1.280.000 | 33,04 |
| EI 1.750 | 291 | 448.000 | 11,56 |

Identity-balanced làm nhóm ít ảnh quay vòng nhanh hơn. Hàng đợi giảm lặp ảnh trong một lượt, song episode và cặp có thể lặp qua các vòng. Theo dõi khoảng cách train/validation, EER, ΔAUCint, gain gap và collapse qua các mốc 500/1.000/3.000/5.000. Lịch warmup/full/light nằm trong [pilot config](../configs/pilot.yaml). EI vẫn **1.750 iteration** trong official với các gate và kiến trúc giữ nguyên.

## Quyền và lệnh chuẩn bị

Integrity và membership xác minh xong. Provenance có notebook, nguồn repack, model pack và normalization. Chưa có xác nhận tin cậy cho việc deserialize và quyền sử dụng đúng bản repack/embedding dẫn xuất. **training_authorized=false**. Chưa tạo cache NPZ, full/monitoring validation manifests hoặc đo import, peak RAM và byte size. [Bằng chứng và xác nhận còn thiếu](data_rights.md)

Khi có hồ sơ xác minh, lưu JSON local tại `data/ito/authorization.json` với các trường `training_authorized`, `trusted_serialization`, `source_sha256`, `source`, `terms`, `verified_by`, `verified_on`. Hai cờ chỉ được xác nhận sau khi có bằng chứng cho từng mục. Lệnh prepare đối chiếu lại split, gọi loader giới hạn globals, kiểm round-trip và ghi import time, peak RAM, size và SHA-256 cùng manifest. Sau đó mới có thể chạy B0 trên validation hoặc pilot.

```powershell
$env:PYTHONPATH = 'src'
& .\.venv\Scripts\python.exe scripts/finalize_ito_dataset.py prepare --config configs/dataset.yaml --authorization data/ito/authorization.json
& .\.venv\Scripts\python.exe -m model2.train train --config configs/pilot.yaml --cache data/ito/embeddings.npz --manifest data/ito/training_manifest.json --pilot-iterations 500 --phase 1 --output checkpoints/ito-pilot-500
```
Kiểm chứng T08B: 74 pytest đạt. Dựng lại từ nguồn đã hash cho manifest giống hệt. Cổng prepare từ chối authorization=false và không tạo cache hay training manifest.
