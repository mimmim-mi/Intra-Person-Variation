# Báo cáo Project I

Bản thảo LaTeX của đề tài **Biến thiên nội cá nhân trong xác thực danh tính qua khuôn mặt**.

## Cấu trúc

- `main.tex`: tệp gốc của báo cáo.
- `metadata.tex`: thông tin trường, sinh viên và giảng viên cần điền.
- `frontmatter/`: lời cam đoan, lời cảm ơn, tóm tắt và danh mục ký hiệu.
- `chapters/`: năm chương chính và hai phụ lục.
- `figures/`: hình kết quả thực nghiệm.
- `references.bib`: tài liệu tham khảo.
- `build.ps1`: biên dịch XeLaTeX + Biber và chép PDF sang `../output/pdf/`.

## Biên dịch

Trong PowerShell, tại thư mục này chạy:

```powershell
.\build.ps1
```

PDF đầu ra: `../output/pdf/bao_cao_project_i.pdf`.

## Việc cần cá nhân hóa trước khi nộp

Điền các trường còn để placeholder trong `metadata.tex`: tên trường/khoa, họ tên, mã sinh viên,
lớp, giảng viên hướng dẫn và địa danh. Nếu khoa có mẫu bìa riêng, chỉ cần chỉnh `frontmatter/titlepage.tex`.

