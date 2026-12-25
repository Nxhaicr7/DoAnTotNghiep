 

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

## Chạy toàn bộ web trên máy local

Đường dẫn dưới đây là của laptop phát triển (repo backend ở `~/Downloads/fashion_store`). Tắt game, cắm sạc trước khi chạy.
Mỗi lệnh `uvicorn` / `npm run dev` chiếm terminal của nó, nên **mỗi lệnh một terminal riêng**.

```bash
# 1. Backend (docker): đợi 1–2 phút cho Keycloak sẵn sàng
cd ~/Downloads/fashion_store && docker compose up -d && docker compose ps

# 2. Tìm kiếm + gợi ý (:8002), bật trước chatbot
cd ~/Downloads/fashion_store/ai-services/search-service
~/miniconda3/envs/idvision/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8002

# 3. Chatbot (:8003)
cd ~/Downloads/fashion_store/ai-services/chatbot-service
~/miniconda3/envs/idvision/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8003

# 4. Thử đồ (:8001); dòng cảnh báo "Skipping import of cpp extensions" vô hại
cd ~/Downloads/fashion_store/ai-services/tryon-service
~/vton_bench/.venv_cat/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8001

# 5. Giao diện storefront (:3000)
cd ~/Downloads/fashion_store/apps/storefront && npm run dev
```

Chạy 1 câu lệnh
cd ~/Downloads/DoAnTotNghiep
./scripts/chay_web.sh                # bật hết: docker + 3 service AI + storefront
./scripts/chay_web.sh --backoffice   # thêm giao diện quản trị :5173 (vào ở :8084)
./scripts/tat_web.sh                 # tắt hết, kể cả docker (dùng stop, không xoá dữ liệu)
./scripts/tat_web.sh --giu-docker    # chỉ tắt AI + frontend, docker vẫn chạy

Mở **http://localhost:8083** (không mở :3000, đăng nhập đi qua BFF).
`--host 0.0.0.0` là bắt buộc: gateway trong docker gọi ra máy qua `host.docker.internal`.

### Tài khoản đăng nhập (dev, khai báo trong `fashion_store/platform/keycloak/realm-fashion-store.json`)

| Vai trò           | Tài khoản                                                          | Mật khẩu         | Vào ở đâu                                                      |
| ------------------ | -------------------------------------------------------------------- | ------------------ | ------------------------------------------------------------------ |
| Khách hàng       | `customer@fashion.local`                                           | `Customer@12345` | Storefront http://localhost:8083                                   |
| Khách hàng khác | `nguyen.van.an@fashion.local`, `tran.thi.binh@fashion.local`, … | `User@12345`     | Storefront :8083                                                   |
| Admin              | `admin@fashion.local`                                              | `Admin@12345`    | Backoffice http://localhost:8084 (lần đầu bắt thiết lập OTP) |
| Nhân viên        | `nhanvien@fashion.local`                                           | `Staff@12345`    | Backoffice :8084                                                   |

Backoffice cần chạy thêm giao diện: `cd ~/Downloads/fashion_store/apps/backoffice && npm run dev` (:5173). Phần AI không có màn hình
trong backoffice. Keycloak admin console: http://localhost:8180 (tài khoản lấy từ `KEYCLOAK_ADMIN_USERNAME` /
`KEYCLOAK_ADMIN_PASSWORD` trong `fashion_store/.env`).

Kiểm tra: `curl localhost:8001/health; curl localhost:8002/health; curl localhost:8003/health; curl -sI localhost:3000 | head -1`

| Triệu chứng                                     | Nguyên nhân                                   | Cách sửa                                                                |
| ------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------- |
| Trang trắng "Whitelabel Error Page" 500 ở :8083 | Vite :3000 chưa chạy                          | Chạy bước 5                                                            |
| Tính năng AI báo 504                           | ufw chặn container → máy                     | `sudo ufw status`: cần rule `3000,8001:8003/tcp ALLOW 172.16.0.0/12` |
| Thử đồ 5–7 s thay vì ~2 s                    | GPU kẹt 780 MHz                                | `sudo systemctl restart nvidia-powerd`, rút sạc cắm lại             |
| Pull code backend mới mà web không đổi       | Dockerfile chỉ chép jar cũ trong `target/` | Build jar bằng Maven trước, rồi `docker compose up -d --build`      |
| Chatbot 503                                       | OpenAI và Gemini dự phòng đều lỗi         | Kiểm tra key trong `chatbot-service/.env`                              |

Tắt: Ctrl+C ở các terminal, rồi `docker compose stop`. Không dùng `down -v` (xoá volume, mất dữ liệu 6.116 sản phẩm + ảnh MinIO).
