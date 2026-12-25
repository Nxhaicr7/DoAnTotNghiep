#!/usr/bin/env bash
# Bật toàn bộ web local bằng một lệnh:
#   docker (backend + hạ tầng) → search :8002 → chatbot :8003 + storefront :3000 → tryon :8001
#   thêm --backoffice để bật giao diện quản trị :5173
# Service nào đang chạy rồi thì bỏ qua. Log + PID: ~/.cache/datn_web/. Tắt: scripts/tat_web.sh
set -euo pipefail

FS=${FASHION_STORE:-$HOME/Downloads/fashion_store}
RUN=$HOME/.cache/datn_web
PY_AI=$HOME/miniconda3/envs/idvision/bin/python
PY_TRYON=$HOME/vton_bench/.venv_cat/bin/python
mkdir -p "$RUN"

listening() { ss -ltnH "sport = :$1" | grep -q .; }

# start <tên> <cổng> <thư mục> <lệnh...>: chạy nền trong process group riêng (để tat_web.sh tắt cả tiến trình con)
start() {
  local name=$1 port=$2 dir=$3; shift 3
  if listening "$port"; then echo "  - $name (:$port) đang chạy, bỏ qua"; return; fi
  (cd "$dir" && exec setsid "$@") >"$RUN/$name.log" 2>&1 </dev/null &
  echo $! >"$RUN/$name.pid"
  echo "  > $name (:$port) đang khởi động, log: $RUN/$name.log"
}

# wait_url <url> <tên> <số giây tối đa>
wait_url() {
  local url=$1 name=$2 max=$3 pidf=$RUN/$2.pid
  for ((i = 0; i < max; i += 2)); do
    if curl -s -o /dev/null --max-time 2 -w '%{http_code}' "$url" | grep -q '^[23]'; then echo "  ✓ $name"; return; fi
    if [[ -f $pidf ]] && ! kill -0 "$(cat "$pidf")" 2>/dev/null; then
      echo "  ✗ $name đã thoát. 20 dòng cuối $RUN/$name.log:"; tail -20 "$RUN/$name.log"; exit 1
    fi
    sleep 2
  done
  echo "  ✗ $name chưa sẵn sàng sau ${max}s, xem $RUN/$name.log"; exit 1
}

wait_healthy() { # đợi container có healthcheck báo healthy
  for ((i = 0; i < 180; i += 3)); do
    local bad
    bad=$(cd "$FS" && docker compose ps --format '{{.Service}} {{.Health}}' "$@" | grep -v ' healthy$' || true)
    [[ -z $bad ]] && { echo "  ✓ $*"; return; }
    sleep 3
  done
  echo "  ✗ chưa healthy sau 180s: $bad"; exit 1
}

echo "[1/4] Docker: backend + hạ tầng"
(cd "$FS" && docker compose up -d) >"$RUN/docker.log" 2>&1 || { tail -20 "$RUN/docker.log"; exit 1; }
wait_healthy ai-postgres rabbitmq

echo "[2/4] Tìm kiếm (cần ai-postgres + RabbitMQ)"
start search 8002 "$FS/ai-services/search-service" "$PY_AI" -m uvicorn app:app --host 0.0.0.0 --port 8002
wait_url http://localhost:8002/health search 300

echo "[3/4] Chatbot, storefront, thử đồ"
start chatbot 8003 "$FS/ai-services/chatbot-service" "$PY_AI" -m uvicorn app:app --host 0.0.0.0 --port 8003
start storefront 3000 "$FS/apps/storefront" npm run dev
[[ ${1:-} == --backoffice ]] && start backoffice 5173 "$FS/apps/backoffice" npm run dev
start tryon 8001 "$FS/ai-services/tryon-service" "$PY_TRYON" -m uvicorn app:app --host 0.0.0.0 --port 8001
wait_url http://localhost:8003/health chatbot 120
wait_url http://localhost:3000/ storefront 120
[[ ${1:-} == --backoffice ]] && wait_url http://localhost:5173/ backoffice 180
wait_url http://localhost:8001/health tryon 300

echo "[4/4] Keycloak + cổng web"
wait_url http://localhost:8180/realms/fashion-store keycloak 180
wait_url http://localhost:8083/ storefront-bff 120

echo
echo "XONG. Mở http://localhost:8083  (customer@fashion.local / Customer@12345)"
[[ ${1:-} == --backoffice ]] && echo "Backoffice: http://localhost:8084  (admin@fashion.local / Admin@12345)"
echo "Tính năng AI báo 504 → ufw chặn container → máy: sudo ufw status (cần 3000,8001:8003/tcp ALLOW 172.16.0.0/12)"
echo "Tắt: $(dirname "$0")/tat_web.sh"
