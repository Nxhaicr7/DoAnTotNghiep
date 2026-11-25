# Đồ án tốt nghiệp — phần AI (thử đồ ảo, tìm kiếm thời trang, chatbot)

Phần AI của website bán quần áo. Backend (Spring Boot) và frontend nằm ở repo riêng `fashion_store`; 3 service AI ở đây
cùng cấu trúc với thư mục `ai-services/` bên đó. Trạng thái và quyết định mới nhất: `PROJECT_STATUS.md`.

```text
ai-services/          3 service FastAPI, mỗi service một thư mục độc lập + Dockerfile; docker-compose.yml chạy cả 3
  tryon-service/      thử đồ ảo (DeCo-VTON, UNet fine-tune), cổng 8001, GPU
  search-service/     tìm bằng chữ/ảnh + gợi ý (SigLIP2 so400m fine-tune song ngữ), cổng 8002, GPU
  chatbot-service/    trợ lý phối đồ (OpenAI + tool gọi search), cổng 8003
scripts/              dữ liệu, huấn luyện, đánh giá, benchmark (xem scripts/README.md); không thuộc service
docs/                 báo cáo baseline, so sánh mô hình, khảo sát, hướng dẫn
data/                 cặp ảnh sản phẩm của catalog (pairs_final_all.jsonl), kết quả chấm mù
train_data/           products.jsonl (6.116 sản phẩm: nguồn seed catalog, index search, chatbot)
results/              số liệu đánh giá dạng chữ (json/csv/md/log); ảnh giữ ở máy
assets/               ảnh thay thế cho vài sản phẩm catalog (catalog_fixes/)
eval_sets/            README + MANIFEST của bộ đánh giá (dữ liệu 10 GB tải lại bằng script)
```

Không nằm trong Git: dataset và ảnh crawl, checkpoint (`runs/`), model bàn giao (`*.zip`, lưu Drive), báo cáo Word/PDF.
Chạy service: `ai-services/README.md`.
