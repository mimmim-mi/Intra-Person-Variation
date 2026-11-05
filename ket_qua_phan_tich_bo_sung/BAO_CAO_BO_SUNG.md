# Phan tich bo sung: robust template va label-noise sensitivity

## Canh bao phuong phap

`heuristic_filtered` loai cac identity bi embedding heuristic gan co. Day la sensitivity
analysis, khong phai ground-truth clean. Khong duoc dung muc tang hieu nang cua cohort nay
lam ket luan chinh neu chua duyet thu cong `curation_manifest.csv`.

## Quy mo audit

- Identity can duyet thu cong: 126
- Critical priority: 7
- High priority: 35

## Ket qua

| cohort | template_strategy | enrollment_size | target_far | test_far_mean | test_tar_mean | test_eer_mean |
| --- | --- | --- | --- | --- | --- | --- |
| heuristic_filtered | mean | 1 | 0.001000 | 0.000844 | 0.938900 | 0.045288 |
| heuristic_filtered | mean | 3 | 0.001000 | 0.000925 | 0.971560 | 0.023599 |
| heuristic_filtered | mean | 5 | 0.001000 | 0.000907 | 0.973655 | 0.023104 |
| heuristic_filtered | mean | 10 | 0.001000 | 0.000830 | 0.973935 | 0.023069 |
| heuristic_filtered | mean | 1 | 0.010000 | 0.009223 | 0.949255 | 0.045288 |
| heuristic_filtered | mean | 3 | 0.010000 | 0.009365 | 0.975057 | 0.023599 |
| heuristic_filtered | mean | 5 | 0.010000 | 0.009423 | 0.975910 | 0.023104 |
| heuristic_filtered | mean | 10 | 0.010000 | 0.009532 | 0.975967 | 0.023069 |
| raw | mean | 1 | 0.001000 | 0.000903 | 0.927792 | 0.051311 |
| raw | mean | 3 | 0.001000 | 0.000872 | 0.965211 | 0.029302 |
| raw | medoid | 3 | 0.001000 | 0.000882 | 0.959763 | 0.031695 |
| raw | trimmed_mean | 3 | 0.001000 | 0.000887 | 0.963173 | 0.030973 |
| raw | mean | 5 | 0.001000 | 0.000888 | 0.966439 | 0.029172 |
| raw | medoid | 5 | 0.001000 | 0.000889 | 0.963253 | 0.030273 |
| raw | trimmed_mean | 5 | 0.001000 | 0.000893 | 0.966035 | 0.029573 |
| raw | mean | 10 | 0.001000 | 0.000903 | 0.967190 | 0.028980 |
| raw | medoid | 10 | 0.001000 | 0.000822 | 0.964375 | 0.029967 |
| raw | trimmed_mean | 10 | 0.001000 | 0.000876 | 0.966810 | 0.029277 |
| raw | mean | 1 | 0.010000 | 0.009192 | 0.940525 | 0.051311 |
| raw | mean | 3 | 0.010000 | 0.009384 | 0.968853 | 0.029302 |
| raw | medoid | 3 | 0.010000 | 0.009464 | 0.965696 | 0.031695 |
| raw | trimmed_mean | 3 | 0.010000 | 0.009359 | 0.967067 | 0.030973 |
| raw | mean | 5 | 0.010000 | 0.009317 | 0.969100 | 0.029172 |
| raw | medoid | 5 | 0.010000 | 0.009401 | 0.967633 | 0.030273 |
| raw | trimmed_mean | 5 | 0.010000 | 0.009377 | 0.968770 | 0.029573 |
| raw | mean | 10 | 0.010000 | 0.009229 | 0.969362 | 0.028980 |
| raw | medoid | 10 | 0.010000 | 0.009465 | 0.968192 | 0.029967 |
| raw | trimmed_mean | 10 | 0.010000 | 0.009299 | 0.969126 | 0.029277 |

## Dien giai

- `mean`: trung binh tat ca embedding enrollment.
- `medoid`: chon mot enrollment embedding trung tam nhat.
- `trimmed_mean`: bo 20% enrollment embedding xa mean nhat roi tinh lai template.
- Threshold luon duoc chon tren development cua chinh cohort/strategy va ap dung sang test.

Tong thoi gian: 2.26 phut.
