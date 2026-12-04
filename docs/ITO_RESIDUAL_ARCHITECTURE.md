# ITO-Residual v0.1

ITO-Residual dùng centroid cosine ArcFace frozen làm static score, với affine calibration đơn điệu fit trên train diagnostic. Chiếu trực giao 512→256 frozen, seed 42, không có LayerNorm học được. Population học cơ sở Ridge và không có verification head học được. Personal ghép cross/within gain có dấu thành residual alpha × tanh(g). Alpha train 0,05. Chọn alpha inference trên AUC pooled ITO validation từ grid đã chốt, ưu tiên alpha nhỏ hơn khi hòa. Giao thức 3+1 báo theo cùng alpha.

R01 đo loss AUC của cosine chiếu với ngưỡng chẩn đoán 0,01 trên 3+1, báo thêm direct 512 làm đối chứng. R02 học normalized population reconstruction trên các quan hệ cross-set genuine, margin 0,02 giữa trung bình genuine và impostor, dictionary Gram regularizer và operator column diversity. Không có BCE population. Tiêu chí trước khi chạy R03 là toàn bước hữu hạn, genuine reconstruction trên monitoring giảm và vẫn thấp hơn impostor, R_G ≤0,10, condition G tối đa ≤30 trên mẫu chẩn đoán 256 ảnh và jitter ≤0,1%. Giữ toàn bộ gate official v2.3 nguyên trạng. R03 đóng băng Population và Evidence EMA, dùng loss BCE đã calibrate + 0,5 Lpers + 0,2 Lop. POP-RES và EVIDENCE-ONLY fit trên train bằng residual có cùng alpha train và calibration frozen.

Hệ số within dùng joint evidence theo đúng biểu thức residual. Đầu Lpers dùng cùng joint evidence và giữ EMA bin từ train. Lop giữ cả ba toán tử ở cùng query. Mục đích của R02 là giúp diễn giải quan hệ, nên gate AUC verification của v2.3 không dùng cho R02.


## Thành phần và cách chạy

Dùng chung PopulationDictionary G, PopulationOperator ζ, Ridge FP32, EffectiveEvidence, RelationEncoder, PersonalMemory, PersonalOperator, signed gain và Q(Z). Entry point residual dùng static cosine gốc, buffer projection riêng, population energy cố định, calibration frozen và hệ số gain dương. Hai helper dùng chung tính population energy và personal gains. Entry point v2.3 giữ công thức score cũ.

`python scripts/run_ito_residual.py` bắt đầu từ cache được ủy quyền. Checkpoint lưu model, optimizer, sampler, RNG và fingerprint config/cache/split/manifest. Dùng `--resume <checkpoint>` để nối run trong cùng thư mục output. `--diagnostic-after-failed-r02` ghi rõ R03 là pilot chẩn đoán sau khi R02 FAIL. Cổng R02 và các ngưỡng K1–K3 giữ nguyên. Dùng `python scripts/report_ito_residual.py --checkpoint <personal-checkpoint>` để tạo lại bảng và kết quả can thiệp. Thêm `--monitoring` để dùng manifest monitoring và thư mục kết quả riêng.

POP-RES dùng negative population energy. EVIDENCE-ONLY dùng kích thước tập ảnh và effective images theo thứ tự đối xứng. Hai đối chứng fit trên cùng trial chẩn đoán train với calibration B0 frozen và alpha 0,05. Chọn một alpha của NEW-P trên ITO validation và áp dụng chung cho 12 cell ITO và 3+1. Bootstrap có 1.000 replicate theo cụm probe identity và seed 42, điều kiện theo alpha và ngưỡng đã chọn trên validation.
