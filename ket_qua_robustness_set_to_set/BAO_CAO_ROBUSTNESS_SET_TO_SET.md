# Robustness và xác thực set-to-set

## Mục tiêu

1. Kiểm tra tín hiệu identity trong covariance có bền theo số ảnh, số chiều PCA, estimator và các negative control hay không.
2. Kiểm tra covariance có hữu ích hơn khi cả enrollment và probe đều là tập nhiều ảnh hay không.

## Giao thức chống rò rỉ dữ liệu

- Cohort: `cleaned_795`, gồm 243 development và 552 test identity.
- PCA whitening tối đa 64 chiều chỉ học từ residual của development identities; tỷ lệ within-class variance giữ lại là 0.334142.
- Chuẩn hóa descriptor, trọng số fusion và threshold vận hành chỉ học từ development identities.
- Mỗi identity dùng enrollment ở đầu permutation và ba probe block không giao nhau ở phần sau.
- Mọi phương pháp trong cùng một cấu hình dùng đúng cùng impostor pairs.
- `test_far_matched_diagnostic` là hậu kiểm để so khả năng phân biệt ở cùng test FAR, không phải threshold triển khai.
- Với probe L=1, covariance-to-covariance không xác định vì một ảnh không ước lượng được covariance; chỉ centroid được báo cáo.

## Robustness tại cấu hình tham chiếu PCA=32, set=25

| descriptor_method | auc_mean | auc_std | eer_mean | rank1_accuracy_mean | rank5_accuracy_mean |
| --- | --- | --- | --- | --- | --- |
| ledoit_wolf_covariance | 0.932865 | 0.003802 | 0.124814 | 0.501087 | 0.640942 |
| sample_covariance | 0.989798 | 0.001768 | 0.050083 | 0.738768 | 0.880072 |

## Label-shuffle negative control

| runs | test_identities | auc_mean | auc_std | rank1_accuracy_mean | rank5_accuracy_mean |
| --- | --- | --- | --- | --- | --- |
| 100.000000 | 552.000000 | 0.498964 | 0.012037 | 0.000362 | 0.007228 |

Chance Rank-1 là 0.001812.

## Kiểm soát near-duplicate

- Threshold cosine để coi là near-duplicate: 0.9900.
- Tổng ảnh bị loại bởi greedy filter: 884/159,272 (0.5550%).
- Identity còn đủ ít nhất 50 ảnh sau lọc: 795/795.

| control | test_identities | auc_mean | auc_std | eer_mean | rank1_accuracy_mean |
| --- | --- | --- | --- | --- | --- |
| near_duplicate_filtered | 552 | 0.988985 | 0.001109 | 0.049290 | 0.722101 |
| unfiltered_same_identities | 552 | 0.988875 | 0.002775 | 0.049585 | 0.730072 |

## Set-to-set tại K=25, matched test FAR=0.001

| probe_set_size | method | test_far_mean | test_tar_mean | test_tar_std | test_eer_mean | selected_fusion_weight_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | centroid_cosine | 0.001000 | 0.972101 | 0.001080 | 0.025002 | 0.000000 |
| 3 | centroid_cosine | 0.001000 | 0.999879 | 0.000270 | 0.000135 | 0.000000 |
| 3 | centroid_plus_ledoit_wolf_covariance | 0.001000 | 0.999879 | 0.000270 | 0.000135 | 0.000000 |
| 3 | centroid_plus_sample_covariance | 0.001000 | 0.999879 | 0.000270 | 0.000135 | 0.000000 |
| 5 | centroid_cosine | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 5 | centroid_plus_ledoit_wolf_covariance | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 5 | centroid_plus_sample_covariance | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 10 | centroid_cosine | 0.001002 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 10 | centroid_plus_ledoit_wolf_covariance | 0.001002 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 10 | centroid_plus_sample_covariance | 0.001002 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 25 | centroid_cosine | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 25 | centroid_plus_ledoit_wolf_covariance | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| 25 | centroid_plus_sample_covariance | 0.001000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |

## Paired FRR gain của fusion so với centroid tại K=25

| probe_set_size | comparison | mean_frr_reduction | ci95_low | ci95_high | fraction_improved | wilcoxon_p_bh |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | centroid_plus_ledoit_wolf_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 3 | centroid_plus_sample_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 5 | centroid_plus_ledoit_wolf_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 5 | centroid_plus_sample_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 10 | centroid_plus_ledoit_wolf_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 10 | centroid_plus_sample_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 25 | centroid_plus_ledoit_wolf_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| 25 | centroid_plus_sample_covariance_vs_centroid_cosine | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |

## Quy tắc diễn giải

- Label shuffle phải đưa AUC về gần 0.5 và Rank-1 về gần chance; nếu không, pipeline có lỗi hoặc confound cấu trúc.
- Nếu tín hiệu vẫn mạnh sau near-duplicate filter, kết quả không thể giải thích chủ yếu bằng ảnh lặp/gần lặp.
- Chỉ coi covariance có giá trị xác thực khi fusion cải thiện centroid ở cùng FAR, có CI hợp lý và không chỉ xuất hiện với threshold test hậu kiểm.
- Nếu covariance giúp khi L>=3 nhưng không giúp L=1, kết luận phù hợp là second-order variation hữu ích cho multi-shot/set-to-set, không phải single-image probe.
- Nếu fusion vẫn không cải thiện đáng kể, covariance chứa identity-correlated structure nhưng estimator/metric thống kê hiện tại chưa chuyển hóa nó thành lợi ích xác thực.

Tổng thời gian chạy: 11.85 phút.
