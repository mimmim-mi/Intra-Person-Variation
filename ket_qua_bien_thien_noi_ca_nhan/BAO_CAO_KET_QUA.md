# Bao cao bien thien noi ca nhan trong xac thuc khuon mat

## Du lieu va kiem dinh

- Identities: 921
- Embeddings: 180,600
- So chieu: 512
- So anh/identity: min=100, median=157.0, max=802
- Norm embedding: [0.99999982, 1.00000012]
- Development identities: 276
- Test identities: 645
- Identities nghi sai nhan theo heuristic: 126
- Identities nghi co nhieu near-duplicate theo heuristic: 5

Threshold duoc chon tren development identities va ap dung nguyen ven sang test identities.
Moi cau hinh enrollment duoc lap 5 lan voi seed xac dinh.

## Ket qua enrollment-probe

| enrollment_size | target_far | threshold_mean | test_far_micro_mean | test_tar_micro_mean | test_eer_mean | variation_frr_spearman_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 1.000000 | 0.001000 | 0.222421 | 0.000903 | 0.927792 | 0.051311 | 0.671454 |
| 3.000000 | 0.001000 | 0.232431 | 0.000872 | 0.965211 | 0.029302 | 0.614029 |
| 5.000000 | 0.001000 | 0.235735 | 0.000888 | 0.966439 | 0.029172 | 0.588669 |
| 10.000000 | 0.001000 | 0.237562 | 0.000903 | 0.967190 | 0.028980 | 0.574016 |
| 1.000000 | 0.010000 | 0.158495 | 0.009192 | 0.940525 | 0.051311 | 0.605177 |
| 3.000000 | 0.010000 | 0.164255 | 0.009384 | 0.968853 | 0.029302 | 0.569544 |
| 5.000000 | 0.010000 | 0.166528 | 0.009317 | 0.969100 | 0.029172 | 0.563210 |
| 10.000000 | 0.010000 | 0.168480 | 0.009229 | 0.969362 | 0.028980 | 0.556056 |

`test_eer_mean` chi la chi so mo ta tren test. Tat ca ket qua tai operating point dung
`threshold_mean` duoc hoc tu development, khong chon threshold tren test.

## Identity co bien thien cao nhat

| identity | n_images | variation_score | centroid_similarity_q05 | suspected_label_noise |
| --- | --- | --- | --- | --- |
| id_9733 | 132 | 0.527728 | 0.015770 | True |
| id_9401 | 126 | 0.477667 | 0.088854 | True |
| id_684 | 112 | 0.456352 | 0.072134 | True |
| id_57 | 119 | 0.430079 | 0.329543 | False |
| id_3316 | 108 | 0.430068 | 0.042765 | True |
| id_3924 | 111 | 0.428077 | 0.073772 | True |
| id_157 | 203 | 0.412470 | 0.330153 | False |
| id_147 | 101 | 0.410895 | -0.000221 | True |
| id_9708 | 108 | 0.406600 | 0.043936 | True |
| id_166 | 123 | 0.399870 | 0.290950 | False |

## Dien giai

- `variation_score = 1 - mean(cosine(image, own_centroid))`; gia tri cao hon nghia la embedding phan tan hon.
- `test_tar_micro_mean` la ty le chap nhan dung tren toan bo probe.
- `variation_frr_spearman_mean` do moi quan he don dieu giua bien thien va false rejection theo identity.
- Contact sheet can duoc kiem tra thu cong de tach bien thien that khoi sai nhan, anh mo/toi hoac near-duplicate.
- `suspected_label_noise` va `suspected_heavy_near_duplicates` chi la co heuristic de uu tien kiem tra, khong phai nhan ket luan.

## Tep quan trong

- `identity_variation_metrics.csv`: chi so theo identity.
- `image_variation_scores.csv.gz`: similarity tung anh voi centroid cua chinh identity.
- `identity_split.csv`: development/test split co dinh.
- `verification_runs.csv`: AUC/EER va thong ke tung lan lap.
- `operating_point_results.csv`: threshold hoc tren development va TAR/FAR tren test.
- `verification_summary_by_k.csv`: bang tong hop de dua vao bao cao.
- `per_identity_performance.csv.gz`: FRR/FAR theo identity.
- `probe_scores_repeat0.csv.gz`: probe-level errors de truy vet anh.
- `score_samples_repeat0.npz`: score genuine/impostor de ve lai bieu do.

Tong thoi gian chay: 0.93 phut.
