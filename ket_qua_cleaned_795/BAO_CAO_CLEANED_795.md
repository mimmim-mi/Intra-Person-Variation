# Ket qua chinh: bien thien noi ca nhan tren cleaned_795

## Cohort va giao thuc

- Identity ban dau: 921
- Identity loai do label noise: 126
- Identity giu lai: 795
- Development identities: 243
- Test identities: 552
- Variation-score Q05 / median / Q95: 0.2160 / 0.2777 / 0.3423
- Moc low/medium: <= 0.263526
- Moc medium/high: <= 0.297151

Moc variation group duoc hoc chi tren development identities. Threshold xac thuc
duoc chon tren development impostor scores va ap dung nguyen ven sang test.

## Hieu nang tong the tai target FAR=0.001

| enrollment_size | threshold_mean | test_far_micro_mean | test_tar_micro_mean | test_eer_mean | variation_frr_spearman_mean |
| --- | --- | --- | --- | --- | --- |
| 1.000000 | 0.225508 | 0.000844 | 0.938900 | 0.045288 | 0.573643 |
| 3.000000 | 0.234028 | 0.000925 | 0.971560 | 0.023599 | 0.499784 |
| 5.000000 | 0.237624 | 0.000907 | 0.973655 | 0.023104 | 0.467279 |
| 10.000000 | 0.242372 | 0.000830 | 0.973935 | 0.023069 | 0.441999 |

## FRR theo nhom bien thien tai target FAR=0.001

| variation_group | enrollment_size | test_identities | variation_score_mean | test_frr_macro_mean | test_frr_macro_std |
| --- | --- | --- | --- | --- | --- |
| low | 1 | 209 | 0.237284 | 0.039678 | 0.008342 |
| low | 3 | 209 | 0.237284 | 0.018425 | 0.000123 |
| low | 5 | 209 | 0.237284 | 0.018203 | 0.000138 |
| low | 10 | 209 | 0.237284 | 0.018397 | 0.000224 |
| medium | 1 | 173 | 0.280326 | 0.059602 | 0.014208 |
| medium | 3 | 173 | 0.280326 | 0.029296 | 0.000255 |
| medium | 5 | 173 | 0.280326 | 0.028950 | 0.000231 |
| medium | 10 | 173 | 0.280326 | 0.028671 | 0.000340 |
| high | 1 | 170 | 0.322715 | 0.087934 | 0.016187 |
| high | 3 | 170 | 0.322715 | 0.038618 | 0.002860 |
| high | 5 | 170 | 0.322715 | 0.034983 | 0.000534 |
| high | 10 | 170 | 0.322715 | 0.034402 | 0.000307 |

## Tuong quan variation score va FRR

| enrollment_size | pearson_mean | spearman_mean | spearman_std |
| --- | --- | --- | --- |
| 1.000000 | 0.141922 | 0.573643 | 0.026597 |
| 3.000000 | 0.444022 | 0.499784 | 0.010035 |
| 5.000000 | 0.479701 | 0.467279 | 0.003506 |
| 10.000000 | 0.450003 | 0.441999 | 0.011372 |

## Dien giai

- `variation_score` cao hon nghia la embedding cua identity phan tan hon quanh centroid.
- `centroid_tail_distance_q95` va `pairwise_tail_distance_q95` nhan manh phan duoi kho cua phan phoi thay vi chi dung trung binh.
- So sanh low/medium/high cho biet enrollment nhieu anh co giam FRR manh hon o identity co bien thien cao hay khong.
- Ket qua raw 921 identities nen giu lam sensitivity analysis; cleaned_795 la cohort chinh theo quyet dinh kiem soat chat luong.
- Buffalo_l la pretrained model; ket qua nay danh gia bieu dien va giao thuc verification, khong phai thu nghiem train model tu dau.

## Tep ket qua chinh

- `excluded_identities.csv`: danh sach 126 identity bi loai.
- `identity_variation_metrics_cleaned.csv`: chi so bien thien va variation group.
- `verification_summary_by_k.csv`: TAR/FAR/EER tong the.
- `variation_group_performance.csv`: FRR/TAR theo low/medium/high va enrollment size.
- `variation_frr_correlation_summary.csv`: tuong quan cua nhieu variation metric voi FRR.
- `per_identity_performance.csv.gz`: FRR theo identity va repeat.

Tong thoi gian: 1.90 phut.
