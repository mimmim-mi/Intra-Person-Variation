"""Kiểm tra và chạy bản sao notebook bằng kernel của .venv.

Chỉ chạy notebook demo tổng hợp (có DEMO = True), notebook nguồn không được
chứa output. Kết quả ghi vào results/notebooks/, không ghi vào notebook gốc.
Chạy từ thư mục gốc: .venv/Scripts/python.exe scripts/check_notebooks.py
"""
import json
import os
import asyncio
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
    raise RuntimeError('Run using the repository .venv interpreter')
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(ROOT / 'results/notebooks/runtime'))
os.environ.setdefault('IPYTHONDIR', str(ROOT / 'results/notebooks/ipython'))
OUTPUT = ROOT / 'results/notebooks/executed'
OUTPUT.mkdir(parents=True, exist_ok=True)
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def execute(path):
    """Kiểm tra notebook hợp lệ và sạch output, chạy toàn bộ, báo lỗi nếu có ô lỗi, lưu bản đã chạy."""
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if not any('DEMO = True' in cell.source for cell in notebook.cells):
        raise ValueError('Validator only runs explicitly synthetic demo notebooks')
    if any(cell.get('outputs') or cell.get('execution_count') is not None
           for cell in notebook.cells if cell.cell_type == 'code'):
        raise ValueError(f'Source notebook contains outputs: {path.name}')
    client = NotebookClient(notebook, timeout=180, kernel_name='m2-learned',
                            resources={'metadata': {'path': str(ROOT / 'notebooks')}},
                            allow_errors=False)
    client.execute()
    for cell in notebook.cells:
        for output in cell.get('outputs', []):
            if output.output_type == 'error':
                raise RuntimeError(f'Notebook output contains an error: {path.name}')
    nbformat.write(notebook, OUTPUT / path.name)
    print(f'PASS: {path.name}', flush=True)
    return {'notebook': path.name, 'case': 'default', 'status': 'passed'}


def main():
    """Chạy notebook 00_ito_smoke.ipynb và ghi validation.json."""
    current = ROOT / 'notebooks' / '00_ito_smoke.ipynb'
    reports = [execute(current)]
    (OUTPUT / 'validation.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
