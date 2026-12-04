# T08A · Khôi phục artifact Model 1

Ngày 03/12/2026, quét từ workspace Project III đang ở `model2`. Đã khôi phục **membership chính xác của Model 1 `cleaned_795`** bằng cách tái tạo đúng Git blob của split cuối. Mốc **TAR 97,29%** trong PDF vẫn thiếu đúng phiên bản runner hoặc trial. Quyền dùng PKL cho huấn luyện vẫn chưa được xác minh.

## Git và cách khôi phục

Nhánh local `model1` ở `2137d02` (khởi tạo repo). Ref `origin/model1` ở `e5329b1`, chứa script phân tích, curation, báo cáo, CSV/NPZ và workbook. Reflog ghi lần fetch `--filter=blob:none --depth=1` và cập nhật ref từ `2137d02`. Clone shallow có `remote.origin.promisor=true` và `partialclonefilter=blob:none`. Worktree duy nhất là `model2`, stash rỗng và sparse checkout tắt. Kiểm cây/ref/lịch sử và `git fsck --full --no-reflogs --unreachable`; các file CSV đã khôi phục là blob Git thường, không phải LFS pointer.

`git count-objects -v` báo `.git/objects/pack/tmp_pack_33joCf`, 155.361.291 byte, header PACK v2. Chạy `git unpack-objects -r` vào bare repo tạm, với object store Project III làm alternate chỉ đọc. Git dừng ở `fatal: early EOF` sau khi đã ghi nhiều object hoàn chỉnh. Đã kiểm lại Git blob SHA-1 từ nội dung trước khi sao chép byte gốc vào `results/model1_artifacts/`. Nhánh và Git object store của Project III giữ nguyên.

Đã thử đọc remote bằng `git ls-remote origin refs/heads/model1` và fetch riêng bằng `git -C <bare-tạm> fetch --no-tags --filter=blob:none <origin-url> refs/heads/model1`. Cả hai báo `Failed to connect to github.com:443 ... Could not connect to server`. Chưa xác định được quyền truy cập remote vì kết nối thất bại trước bước xác thực.

Trong Downloads, `results.zip` gồm bốn member, trong đó có PKL, bản xuất source notebook và hai PNG kết quả. Member có đuôi `.ipynb` thực tế là source IPython dạng text, không chứa cell output có cấu trúc. Bốn notebook M2-Learned và notebook ITO trong workspace cùng các trial synthetic chỉ phục vụ pipeline Model 2. Các file kết quả đã lưu và thư mục ITO-net lân cận được đối chiếu như nguồn tham khảo. Không tìm thấy ở đó trial gốc khớp PDF.

## Inventory

Đường dẫn tương đối trong bảng mang gốc `results/model1_artifacts/` đối với các tệp đã lưu. Tệp từ Git thuộc `origin/model1@e5329b1`.

| Hạng mục | Trạng thái | Bằng chứng và sử dụng |
|---|---|---|
| `ket_qua_phan_tich_bo_sung/curation_manifest.csv` | FOUND | 126 dòng gắn cờ. Blob `7b5f931eb835dbb280f1098fd58bf54a1eea65d4`, SHA-256 `d4e78c5c5f9eee157d3bd32426b33cbbc0c9e58ab872ab791c3cb7a4db2f5793`. Bản sao nguyên byte. |
| `ket_qua_bien_thien_noi_ca_nhan/identity_split.csv` | FOUND | 921 ID duy nhất, 276 dev và 645 test. SHA-256 `ac6d905ca39efca6c1c587832946ed10c37095d011738984ca07c69039aa4c1b`. |
| `ket_qua_bien_thien_noi_ca_nhan/identity_variation_metrics.csv` | FOUND | Từ pack, SHA-256 `2d30b1821a5af062f9cc535e081a256277fec0ecd88f1d643884890f8ee2c15c`. Quy tắc centroid q05 <0,10 hoặc ít nhất 10% genuine pair dưới 0,10 khớp đúng 126 ID manifest, sai khác tập hợp bằng 0. |
| `recovered_filtered_membership.csv` | FOUND | Bảng dẫn xuất theo thứ tự raw split, thêm cột cohort, SHA-256 `639fba38c521634b879f835aae80ec3fc108d0a282b0a2c050d9d043e7e877b1`. Dùng để đề xuất split ITO-Net, chưa dùng làm manifest train được phê duyệt. |
| Hai `run_metadata.json` | FOUND | Raw ghi SHA-256 PKL, software và config, hash metadata `193dd4e7e3b79555b7bed979c75c06b43cb91512f03e51cc082386518a34dc96`. Bản bổ sung ghi 243/552/126 và seed, hash `50c5b2d068410f09efaa465bb818b39c021c7f34cd1a1265c29a9e30d2b3de16`. |
| `verification_summary_by_k.csv`, `operating_point_results.csv`, `verification_runs.csv` | FOUND | Lưu thống kê raw theo K/repeat và ngưỡng dev. SHA-256 tương ứng `45c211660799815a37de184e369e8c7c25ca8f2e41602ad62707293ddddea346`, `2603aa214a6dea930aa39e545372d1a394fd35cb3f739d9facc7e6592375aa13`, `929bbf2d6d4f3e299015d81f717bede82496218a0c6a33e94d3ef4d13b1c2f9a`. |
| `supplementary_summary.csv` | FOUND | Lưu kết quả `heuristic_filtered`, SHA-256 `7a7e81d61f22e5baee895897539826ed40b2a8bb759844f09ef0adf1eee68a63`. |
| `phan_tich_bien_thien_noi_ca_nhan.py` và `lay_identity_tren_100_images.py` | FOUND | Source Git đọc được. Script raw xây protocol và chọn ngưỡng. Script còn lại xây metadata nhóm ≥100 ảnh. |
| `phan_tich_bo_sung.cpython-313.pyc` | FOUND | Bytecode Git, SHA-256 `69ee330243e9629d1fb24f0f344116e27b1e4cc0875a5088eed814d0e4ccdab5`. Đọc disassembly bằng CPython 3.13 trong tiến trình riêng, không import hoặc chạy module. Source `phan_tich_bo_sung.py` vẫn thiếu. |
| `score_samples_repeat0.npz` | PARTIAL | Khôi phục blob `78164ce5e9c5b83da29ad160868b74ff582a4aba`, SHA-256 `18d208f110542de49f6aa8e66653e21f1edbb4ce1b063b7807601b4c898cc191`. Chỉ đọc tên member, gồm mảng score raw genuine/impostor theo K, không có trial IDs. |
| `image_curation_manifest.csv`, `curation_protocol.json` | MISSING | Blob `8ede6bba3e2d703aba8e10bb659c0866d59251ec` và `31e7c195f2df48baae5c4a15aa4dbfb997e67ccd` vẫn thiếu. Summary curation cấp ảnh, workbook, `tao_image_curation.py`, `supplementary_runs.csv` và metadata PKL ≥100 ảnh gốc cũng chưa đọc được. |
| Trial chính xác cho mốc PDF | MISSING | Chưa tìm được trial/sample IDs, manifest curation cấp ảnh hoặc runner khớp số genuine và headline. |
| PKL và source export | FOUND | Live PKL, member ZIP và hash trong metadata Model 1 cùng SHA-256 `ed7e075f0e584b75d8d72ff5036acb4ff39d1aff48c0ea640d82fdf53ef570b1`, 373.048.212 byte. Source giữ ở `export_notebook_source.py`, SHA-256 `cb0b77a1e20a9ebb59c5968699d1b636fb55186777748d7cf39c62b379d78d90`. |
| Provenance và quyền | PARTIAL / BLOCKED | Notebook có nguồn Kaggle, model pack, chuẩn hóa và người xuất theo tài khoản. Thiếu checkpoint bytes/hash và bằng chứng quyền cho bản repack/embedding dẫn xuất. Xem [data rights](data_rights.md). |

## Membership và khả năng dựng lại trial

| Nhóm | Raw | Loại | Giữ |
|---|---:|---:|---:|
| Development | 276 | 33 | 243 |
| Test | 645 | 93 | 552 |
| Tổng | 921 | 126 | 795 |

So key và số ảnh theo identity từ opcode PKL với raw split khớp 921/921, không deserialize, không tính điểm test. Mỗi dev identity giữ lại có ít nhất 99 vector phân biệt chính xác theo byte. Có thể giữ nguyên 552 test và chia 243 dev thành 194 train/49 validation cho ITO-Net khi phương án protocol được chốt. T08A lưu membership nguồn, chưa tạo split chính thức hoặc validation trials. Cohort gọi là sạch theo heuristic của Model 1, chưa có xác nhận thủ công đầy đủ.

Protocol raw và protocol bổ sung `heuristic_filtered` **RECOVERABLE** dù thiếu trial manifest. Code dùng ID đã sắp xếp, seed 42, 5 repeat, seed theo `stable_seed(seed, repeat, K, 700)` raw hoặc hậu tố 701 filtered, sau đó seed theo owner và K để hoán vị các ảnh theo thứ tự PKL. Với K=3, lấy ba ảnh đầu làm centroid L2 và mỗi ảnh còn lại là genuine probe riêng. Impostor lấy ngẫu nhiên source ID, một probe từ source và target ID khác source, theo chunk 25.000, với RNG riêng dev/test hậu tố 1/2. Dev 200.000 negatives chọn quantile 0,999 `method="higher"`, test 500.000 negatives áp ngưỡng bằng so sánh ≥. Code có mapping index → image name và EER/AUC. Có thể sinh chỉ số trial xác định khi dùng đúng phiên bản code, cohort và môi trường, chưa thực thi replay.

| Bản ghi K=3, target FAR 0,1% | TAR | FAR thực | EER | ROC-AUC |
|---|---:|---:|---:|---:|
| Git raw centroid mean | 96,52109% | 0,08724% | 2,93020% | 0,9864716 |
| Git heuristic_filtered centroid mean | 97,15602% | 0,09252% | 2,35995% | 0,9892710 |
| Mốc PDF | 97,28973% | 0,08808% | 2,319% | 0,98940 |

Quy tắc dùng mọi ảnh còn lại cho **108.503** genuine tính từ membership filtered và số ảnh khi K=3. PDF ghi **104.639**. Mốc PDF do đó vẫn BLOCKED, dù trial của hai phiên bản trong Git có đủ quy tắc để dựng lại. Cần runner đúng phiên bản hoặc manifest trial ghi rõ enrollment/probe, quy tắc loại ảnh và threshold. Không chạy đánh giá hay mở test thật.

## Kết luận vận hành

Membership heuristic và byte identity PKL đã xác minh. Tạo official cache và train vẫn BLOCKED bởi quyền sử dụng và khâu chốt giao thức ITO-Net. Nếu cần tái lập headline PDF, cần thêm curation cấp ảnh hoặc chính xác danh sách trial, runner và metadata tương ứng. Bản sao artifact ở thư mục kết quả đã Git ignore.


## Commit first-final ngoài các ref

Quét object unreachable tìm được commit `8fe2f5ed7716e872e52e817a5caa0ec31455159f` (first-final), có cha `e5329b1` và `2137d02`. Cây đọc được và chứa đúng thư mục `ket_qua_cleaned_795/`. Nội dung blob ban đầu thiếu trong Git store, pack tải dở và các repo lân cận. T08A tái tạo được một blob bằng kiểm tra hash.

| Artifact trong 8fe2f5e | Git blob ID | Trạng thái |
|---|---|---|
| `ket_qua_cleaned_795/identity_split_cleaned.csv` | `37275ae9e3fc9b4277e929b86d99180e54bcecd8` | FOUND, tái tạo đúng blob. SHA-256 `27facaf34c2580f5f9d9345afa4326a51e820b40dc2ed32063d50efb23deabb4`. |
| `ket_qua_cleaned_795/excluded_identities.csv` | `8edfbd50c7b55ebfe121d411c0b232d39d0cbc4e` | MISSING |
| `ket_qua_cleaned_795/run_metadata.json` | `237bf2a8e7f35402f3ea37d714e7ff71cfaa7197` | MISSING |
| `ket_qua_cleaned_795/probe_scores_repeat0.csv.gz` | `c109800fbf1057914a3e1518b1c0c50ea18f857d` | MISSING |
| `ket_qua_cleaned_795/verification_summary_by_k.csv` | `1c663ea3b54c65bdb636f05e23209958185ebc7e` | MISSING |
| `ket_qua_cleaned_795/operating_point_results.csv` | `fa78b97bac8cd5682f24f4938cdc471453ef13c3` | MISSING |
| `phan_tich_cleaned_795.py` | `55f2a16389817192fd08c94b901e1b1d84a4c5c2` | MISSING |

Thử tiếp `git -C <bare-tạm> fetch --no-tags --filter=blob:none <origin-url> 8fe2f5ed7716e872e52e817a5caa0ec31455159f` và `git -C <bare-tạm> fetch --no-tags <origin-url> 37275ae9e3fc9b4277e929b86d99180e54bcecd8`. Cả hai đều lỗi kết nối GitHub cổng 443. Bản `excluded_identities.csv` gần tên nhất trong ITO-net lân cận là split fixture có ID dạng `id04`.

**Membership sạch bản cuối đã FOUND.** Lọc các dòng mang 126 ID bị gắn cờ khỏi CSV raw, giữ nguyên header, thứ tự và byte từng dòng. Tệp 14.980 byte tái tạo trùng Git blob ID của split trong first-final. Đã lưu tại `results/model1_artifacts/ket_qua_cleaned_795/identity_split_cleaned.csv`. Danh sách ID loại là phần bù chính xác của split cuối trên 921 ID, dù CSV exclusions riêng vẫn thiếu blob. Giữ nguyên 552 test nếu chốt chia 194/49 từ dev. Để xác minh mốc PDF, ưu tiên lấy `run_metadata.json`, `phan_tich_cleaned_795.py` và trial IDs hoặc artifact score/threshold từ first-final.
