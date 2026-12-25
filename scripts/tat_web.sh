#!/usr/bin/env bash
# Tắt những gì scripts/chay_web.sh đã bật, rồi `docker compose stop` (KHÔNG down -v: giữ dữ liệu sản phẩm, vector, ảnh MinIO).
# Thêm --giu-docker để chỉ tắt service AI + frontend, để docker chạy tiếp.
FS=${FASHION_STORE:-$HOME/Downloads/fashion_store}
RUN=$HOME/.cache/datn_web

for f in "$RUN"/*.pid; do
  [[ -f $f ]] || continue
  name=$(basename "$f" .pid) pid=$(cat "$f")
  if kill -0 "$pid" 2>/dev/null; then
    kill -- "-$pid" 2>/dev/null
    for _ in {1..10}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 -- "-$pid" 2>/dev/null
    echo "  ✓ đã tắt $name"
  fi
  rm -f "$f"
done

[[ ${1:-} == --giu-docker ]] || (cd "$FS" && docker compose stop)
