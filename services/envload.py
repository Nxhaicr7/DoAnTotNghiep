"""Đọc file .env ở thư mục gốc repo cho cả 3 service (chỉ cần python-dotenv).

Giá trị KHÁC RỖNG trong .env đè lên biến shell cùng tên (máy dev có key OpenAI cũ đặt sẵn trong shell); dòng rỗng như `OPENAI_API_KEY=`
của file mẫu KHÔNG xoá giá trị đang có trong shell.
"""
import os

from dotenv import dotenv_values

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env():
    for k, v in dotenv_values(os.path.join(ROOT, ".env")).items():
        if v:
            os.environ[k] = v


def repo_path(p):
    """'~' → home; đường dẫn tương đối tính từ thư mục gốc repo (không phụ thuộc thư mục đang chạy)."""
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
