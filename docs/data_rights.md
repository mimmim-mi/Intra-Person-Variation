# Provenance và quyền sử dụng embeddings

**Trạng thái hiện hành:** đã nhận xác nhận phạm vi dự án do người dùng cung cấp ngày 03/12/2026. Gate nội bộ cho train/validation phi thương mại được mở. Kaggle ghi License: Unknown, giấy phép nguồn gốc vẫn chưa xác minh.

| Hạng mục | Trạng thái ngày 03/12/2026 |
|---|---|
| Artifact và đối chiếu Model 1 | `casia_webface_arcface_embeddings.pkl`, 373.048.212 byte. SHA-256 `ed7e075f0e584b75d8d72ff5036acb4ff39d1aff48c0ea640d82fdf53ef570b1` khớp tệp workspace, member `Downloads/results.zip` và metadata Model 1. |
| Input và export | Source notebook trong ZIP trỏ đến Kaggle `yakhyokhuja/webface-112x112`, danh sách ảnh `kienkaggle/100image-webface`, và export đề tên `kienkaggle/casia-webface-arcface-embeddings`. Đây là dấu vết tài khoản và nguồn trong notebook. Người thực hiện và phiên bản upload chưa có xác nhận độc lập. |
| Backbone và tiền xử lý | Notebook gọi InsightFace `buffalo_l`, dùng recognition trực tiếp trên ảnh đã crop/aligned 112×112 theo mô tả nguồn, đọc bằng OpenCV, rồi ghi FP32 và L2 normalize với epsilon 1e-12. Metadata Model 1 ghi ResNet50@WebFace600K, 512D. Tài liệu chính hãng xác định file recognition của gói là `w600k_r50.onnx`, còn bytes và SHA-256 checkpoint của lần export này chưa có. [InsightFace Model Zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) · [Hướng dẫn model package](https://github.com/deepinsight/insightface/blob/master/server/docs/user-guide.md) |
| Membership | Manifest gốc khôi phục và kiểm blob hash. 921 ID, 126 loại, 243 dev và 552 test đã xác minh với Git blob của cleaned_795 bản cuối. [Báo cáo và artifact](MODEL1_ARTIFACT_RECOVERY.md) |
| Quyền sử dụng | `usage_rights=unverified`. Notebook chuẩn bị metadata Kaggle khai báo `CC0-1.0` cho export. Cần bằng chứng quyền đối với bản ảnh repack và embedding dẫn xuất, cùng xác nhận phạm vi nghiên cứu. InsightFace mô tả model pretrained công khai cho nghiên cứu phi thương mại. [Điều khoản model InsightFace](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) |
| Norm gốc | PKL giữ embeddings sau chuẩn hóa. `E4=false` vì thiếu raw norm. |

**`training_authorized=false`.** Khi xác minh quyền, ghi chứng cứ nguồn và phiên bản, điều khoản, phạm vi, người xác minh và ngày xác minh. T08A chỉ đọc và đối chiếu artifact, chưa deserialize PKL, tạo official cache, huấn luyện hay đánh giá test.

Split cleaned_795 của Model 1 first-final đã được tái tạo và kiểm Git blob ID. Runner và metadata lần chạy bản cuối còn thiếu. Trang Kaggle của bản repack xác nhận tên listing, chưa đọc được điều khoản từ listing trong lần kiểm tra này. [WebFace 112x112 trên Kaggle](https://www.kaggle.com/datasets/yakhyokhuja/webface-112x112)


## Đối chiếu T08B

| Kiểm tra | Kết quả |
|---|---|
| Dataset integrity | SHA-256 khớp Model 1 và ZIP export. Kiểm tĩnh finite, shape, L2, membership cùng số dòng. |
| Dataset provenance | Notebook và metadata truy ngược export đến bản CASIA-WebFace 112×112 trên Kaggle. Tài liệu bên repack ghi nguồn OpenSphere. Phiên bản input/exact checkpoint hash của lần export vẫn thiếu. [Tài liệu nguồn repack](https://yakhyo.github.io/uniface/datasets/) |
| Trusted serialization | Audit opcode dưới hash đã xác minh. Quyết định tin cậy để deserialize vẫn chờ người chịu trách nhiệm xác nhận cho đúng SHA-256. |
| Pretrained model license | MIT áp dụng cho source InsightFace. Model pretrained công khai dùng cho nghiên cứu phi thương mại theo tài liệu dự án. [InsightFace](https://github.com/deepinsight/insightface#license) · [Python Model Zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md#model-licenses) |
| Source dataset usage rights | Chưa có điều khoản đủ để xác minh việc dùng bản repack và embedding dẫn xuất để train trong Project III. Metadata CC0 của notebook chưa xác lập quyền đối với ảnh nguồn. |
| Training authorization | `training_authorized=false`. |

Cần người phụ trách dữ liệu hoặc GVHD xác nhận nguồn/phiên bản repack dùng để export, bản sao điều khoản hoặc chứng cứ cho phép dùng ảnh và embedding dẫn xuất để train/evaluate trong nghiên cứu phi thương mại, người/ngày xác minh và phạm vi lưu trữ hoặc chia sẻ được phép. Gắn kết luận với SHA-256 PKL và xác nhận riêng độ tin cậy của serialization. [Split và lệnh chuẩn bị](DATASET_FINALIZATION.md)

## Cập nhật cổng đọc PKL

Bước prepare chính thức dùng `load_audited_export` và chỉ đọc buffer của đúng PKL đã ghim SHA-256, không chạy callable trong pickle. Cổng quyền vẫn thực thi trước import. Mục xác nhận serialization riêng trong ghi chú T08B đã được thay bằng kiểm tra kỹ thuật của parser. Chứng cứ còn thiếu là điều khoản nguồn áp dụng cho bản WebFace 112×112 trong notebook, bao phủ việc dùng dữ liệu/embedding dẫn xuất trong bài tập học thuật phi thương mại.

## Xác nhận phạm vi sử dụng còn lại

Project III kế thừa PKL trực tiếp từ Model 1 trong cùng đề tài học thuật phi thương mại. Tệp, provenance, fingerprint và split đã được xác minh. Theo thông tin người dùng cung cấp, listing Kaggle ghi `License: Unknown`. Đây là giới hạn của thông tin giấy phép trên listing.

Điều kiện còn lại để chạy T09-URGENT là xác nhận của người cung cấp dữ liệu hoặc GVHD rằng PKL kế thừa có thể dùng để huấn luyện và đánh giá ITO-Net trên train/validation trong phạm vi bài tập này. Một xác nhận ngắn có tên và ngày là đủ cho bước ghi nhận phạm vi dự án. Hiện chưa nhận được xác nhận, nên trạng thái là `BLOCKED_DATA` và `training_authorized=false`.

## Xác nhận phạm vi dự án ngày 03/12/2026

Người dùng xác nhận ngày 03/12/2026 rằng anh Kiên, người cung cấp PKL và thực hiện Model 1, đã đồng ý cho người dùng tiếp tục sử dụng PKL đã xác minh để huấn luyện và đánh giá ITO-Net trong Project III, phục vụ bài tập học thuật phi thương mại. Xác nhận được ghi theo thông tin người dùng cung cấp. Phạm vi T09-URGENT chỉ dùng train/validation và giữ test khóa. Gate nội bộ dự án được mở cho phạm vi này. Kaggle vẫn ghi License: Unknown và giấy phép dataset gốc vẫn chưa được xác minh.
