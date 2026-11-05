# Phân tích biến thiên nội cá nhân

Pipeline chính nằm trong `phan_tich_bien_thien_noi_ca_nhan.py`. Nó sử dụng embedding đã
trích xuất nên không cần GPU.

## Chạy đầy đủ

```powershell
.\.venv\Scripts\python.exe .\phan_tich_bien_thien_noi_ca_nhan.py
```

Thiết lập mặc định:

- Chia 30% identity làm development và 70% identity làm test.
- Chia theo identity và stratify theo số lượng ảnh.
- Thử `K = 1, 3, 5, 10` ảnh enrollment.
- Lặp 5 lần với seed cố định.
- Dùng 200.000 impostor pairs trên development để chọn threshold.
- Dùng 500.000 impostor pairs trên test để đo FAR.
- Báo cáo FAR mục tiêu 1% và 0,1%.
- Bootstrap 2.000 lần theo identity để tạo khoảng tin cậy.

## Chạy kiểm tra nhanh

```powershell
.\.venv\Scripts\python.exe .\phan_tich_bien_thien_noi_ca_nhan.py `
  --output ket_qua_smoke `
  --repeats 1 `
  --enrollment-sizes 1 5 `
  --dev-impostor-pairs 10000 `
  --test-impostor-pairs 20000 `
  --bootstrap-repeats 100 `
  --sample-pairwise-variation
```

Không dùng kết quả smoke test trong báo cáo khoa học vì số impostor pairs quá nhỏ.

## Khi nào mới cần Kaggle GPU?

GPU chỉ cần khi:

1. Trích lại embedding từ ảnh.
2. Huấn luyện/fine-tune mô hình.
3. Muốn tính toàn bộ mọi so khớp probe–template ở quy mô rất lớn thay vì lấy mẫu
   impostor có kiểm soát.

Các bước thống kê hiện tại chạy tốt trên CPU. Chuyển sang Kaggle không tự làm kết quả
chính xác hơn; độ chính xác đến từ protocol development/test, số cặp impostor và cách
bootstrap.

## Nguyên tắc diễn giải

- Threshold chỉ được chọn trên development identities.
- Test identities không được dùng để tinh chỉnh threshold.
- `variation_score` cao có thể do biến thiên thật, chất lượng ảnh thấp hoặc sai nhãn.
- Luôn kiểm tra contact sheet trước khi kết luận nguyên nhân.
- Các cột `suspected_label_noise` và `suspected_heavy_near_duplicates` chỉ là heuristic
  để xếp ưu tiên kiểm tra thủ công, không được dùng như ground truth.
- Kết quả của `buffalo_l` trên CASIA-WebFace là một case study embedding; không nên tuyên
  bố là đánh giá generalization hoàn toàn độc lập nếu chưa chứng minh tập huấn luyện
  WebFace600K không chồng lấn identity.
