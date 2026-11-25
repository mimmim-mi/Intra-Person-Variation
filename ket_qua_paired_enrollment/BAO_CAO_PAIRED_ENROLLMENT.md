# Phân tích enrollment ghép cặp và lồng nhau

## Giao thức

- Cohort: `cleaned_795`, gồm 243 identity development và 552 identity test.
- Mỗi identity trong mỗi lần lặp dùng một thứ tự ảnh cố định.
- 10 ảnh đầu là enrollment pool; các template K=1/3/5/10 được lồng nhau.
- Mọi K dùng cùng tập probe nằm sau vị trí 10.
- Cùng các cặp impostor được dùng giữa các K trong một lần lặp.
- Threshold của mỗi K chỉ được học từ development, không dùng test để tinh chỉnh.

## Hiệu năng tổng thể tại target FAR=0.001

| enrollment_size | threshold_mean | test_far_mean | test_tar_mean | test_eer_mean |
| --- | --- | --- | --- | --- |
| 1.000000 | 0.225403 | 0.000876 | 0.936297 | 0.047083 |
| 3.000000 | 0.234697 | 0.000881 | 0.972897 | 0.023193 |
| 5.000000 | 0.238609 | 0.000873 | 0.973822 | 0.022992 |
| 10.000000 | 0.241615 | 0.000881 | 0.974193 | 0.022883 |

## Mức giảm FRR ghép cặp khi chuyển từ K=1 sang K=3

| variation_group | identities | mean_frr_reduction | ci95_low | ci95_high | fraction_improved | wilcoxon_p_bh |
| --- | --- | --- | --- | --- | --- | --- |
| low | 209 | 0.020586 | 0.012178 | 0.029844 | 0.511962 | 0.000000 |
| medium | 173 | 0.038367 | 0.027480 | 0.049783 | 0.820809 | 0.000000 |
| high | 170 | 0.055304 | 0.043647 | 0.067452 | 0.958824 | 0.000000 |

## Probe được cứu khi chuyển từ K=1 sang K=3

| variation_group | probes | from_rejected_mean | rescued_mean | rescue_rate_mean | worsened_rate_mean | net_reduction_rate_mean |
| --- | --- | --- | --- | --- | --- | --- |
| low | 37114 | 1551.000000 | 880.800000 | 0.538205 | 0.000191 | 0.023549 |
| medium | 34612 | 2201.600000 | 1223.200000 | 0.521452 | 0.000327 | 0.035034 |
| high | 32913 | 2913.200000 | 1770.400000 | 0.594976 | 0.000904 | 0.052964 |

## Diễn giải và quyết định

- `mean_frr_reduction > 0` nghĩa là tăng enrollment làm giảm false rejection trên cùng probe.
- Khoảng tin cậy bootstrap được tính theo identity sau khi lấy trung bình qua các lần lặp.
- Wilcoxon một phía kiểm định FRR reduction > 0; p-value được hiệu chỉnh Benjamini–Hochberg trong từng target FAR.
- Rescue rate là tỷ lệ probe bị reject ở K nguồn nhưng được accept ở K đích.
- Kết quả ghép cặp tách ảnh hưởng của enrollment size khỏi ảnh hưởng do thay đổi probe set.
- K=3 là lựa chọn thực dụng: thu được gần như toàn bộ lợi ích, còn mức cải thiện từ K=3 lên K=5 hoặc K=10 rất nhỏ.
- Bước tiếp theo phù hợp là so sánh thêm một hoặc hai mô hình pretrained dưới đúng protocol đã khóa này; chưa cần huấn luyện mô hình mới từ đầu.

Tổng thời gian chạy: 0.71 phút.
