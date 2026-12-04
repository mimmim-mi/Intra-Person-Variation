# Notebook ITO-Net

[00_ito_smoke.ipynb](00_ito_smoke.ipynb) chạy smoke test ITO-Net v2.3 trên dữ liệu giả lập, tạm dừng sau một bước, tiếp tục từ checkpoint và đọc kết quả validation.

Từ thư mục gốc, sau khi tạo `.venv` theo [README chính](../README.md):

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
& .\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name m2-learned --display-name "Python (Project III .venv)"
& .\.venv\Scripts\python.exe scripts/check_notebooks.py
```

Trong VS Code, chọn kernel Python của `.venv` và chạy **Run All**. Script kiểm thử lưu bản đã chạy và trạng thái vào `results/notebooks/executed/`. Giữ notebook nguồn sạch output khi lưu thay đổi.
