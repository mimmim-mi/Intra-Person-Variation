# Phân tích moment bậc hai của biến thiên nội cá nhân

## Câu hỏi nghiên cứu

1. Covariance sau khi loại mean có còn chứa tín hiệu nhận dạng identity hay không?
2. Covariance cá nhân có shrinkage có cải thiện xác thực so với centroid và covariance toàn cục hay không?

## Giao thức

- Cohort: `cleaned_795`; development=243 và test=552 identity.
- PCA whitening 32 chiều chỉ được học từ residual của development identities.
- Không dùng mean trong variation-signature test.
- Mỗi covariance signature được ước lượng từ hai tập ảnh độc lập, mỗi tập 25 ảnh.
- Verification dùng cùng probe và cùng impostor pairs giữa các phương pháp.
- Shrinkage alpha và fusion weight chỉ được chọn trên development tại FAR=0.001.
- Threshold của từng phương pháp chỉ được học trên development.

## Tín hiệu danh tính trong covariance

| descriptor_method | auc_mean | auc_std | eer_mean | rank1_accuracy_mean | rank5_accuracy_mean | mean_reciprocal_rank_mean |
| --- | --- | --- | --- | --- | --- | --- |
| sample_covariance | 0.988380 | 0.002518 | 0.052404 | 0.717754 | 0.875000 | 0.789269 |
| ledoit_wolf_covariance | 0.928586 | 0.001587 | 0.128675 | 0.506884 | 0.638406 | 0.573476 |
| diagonal_variance | 0.793574 | 0.004510 | 0.279376 | 0.053623 | 0.149275 | 0.112059 |

## Hiệu năng vận hành tại K=10, threshold học từ development

| method | test_far_mean | test_tar_mean | test_tar_std | test_eer_mean | selected_alpha_mean | selected_fusion_weight_mean |
| --- | --- | --- | --- | --- | --- | --- |
| centroid_cosine | 0.000874 | 0.974078 | 0.000197 | 0.022888 | 1.000000 | 0.000000 |
| centroid_plus_global | 0.001258 | 0.974589 | 0.000220 | 0.022737 | 1.000000 | 0.400000 |
| centroid_plus_personal | 0.001334 | 0.974682 | 0.000199 | 0.022699 | 0.810000 | 0.500000 |
| global_mahalanobis | 0.003412 | 0.805583 | 0.008326 | 0.052736 | 1.000000 | 0.000000 |
| personal_shrinkage | 0.003412 | 0.806074 | 0.006848 | 0.052740 | 0.942000 | 0.000000 |

## Diagnostic tại K=10, các phương pháp được so ở cùng test FAR=0.001

| method | test_far_mean | test_tar_mean | test_tar_std | test_eer_mean | selected_alpha_mean | selected_fusion_weight_mean |
| --- | --- | --- | --- | --- | --- | --- |
| centroid_cosine | 0.001000 | 0.974187 | 0.000217 | 0.022888 | 1.000000 | 0.000000 |
| centroid_plus_global | 0.001000 | 0.974428 | 0.000234 | 0.022737 | 1.000000 | 0.400000 |
| centroid_plus_personal | 0.001000 | 0.974447 | 0.000225 | 0.022699 | 0.810000 | 0.500000 |
| global_mahalanobis | 0.001000 | 0.711314 | 0.005069 | 0.052736 | 1.000000 | 0.000000 |
| personal_shrinkage | 0.001000 | 0.712153 | 0.004935 | 0.052740 | 0.942000 | 0.000000 |

## Mức giảm FRR ghép cặp của centroid + personal covariance

| variation_group | identities | mean_frr_reduction | ci95_low | ci95_high | fraction_improved | wilcoxon_p_bh |
| --- | --- | --- | --- | --- | --- | --- |
| all | 552 | 0.000229 | 0.000151 | 0.000309 | 0.182971 | 0.000001 |
| high | 170 | 0.000433 | 0.000239 | 0.000639 | 0.252941 | 0.000081 |
| low | 209 | 0.000086 | 0.000002 | 0.000172 | 0.100478 | 0.036159 |
| medium | 173 | 0.000202 | 0.000067 | 0.000341 | 0.213873 | 0.004507 |

## Cách diễn giải

- Covariance-only AUC lớn hơn 0.5 và retrieval cao hơn chance cho thấy second moment chứa tín hiệu identity sau khi đã loại mean.
- Bảng threshold development phản ánh khả năng triển khai nhưng có thể xuất hiện FAR drift giữa development và test.
- Bảng matched-test-FAR chỉ là diagnostic hậu kiểm để so khả năng phân biệt công bằng; không được dùng như threshold triển khai.
- Personal covariance chỉ có giá trị vận hành nếu `centroid_plus_personal` cải thiện có ý nghĩa so với `centroid_cosine` và `centroid_plus_global` mà không đánh đổi bằng FAR cao hơn.
- Nếu signature test dương nhưng verification không cải thiện, tín hiệu covariance tồn tại nhưng chưa đủ ổn định để giúp một-probe verification với số ảnh enrollment hiện có.
- Covariance signature có thể phản ánh cả trạng thái khuôn mặt và các yếu tố thu nhận ảnh tương quan với identity; không nên diễn giải toàn bộ tín hiệu là đặc điểm sinh học nội tại.
- Đây là mô hình thống kê trên embedding ArcFace cố định, không phải một backbone mới và không phải “M2-Learned”.

Tổng thời gian chạy: 1.25 phút.
