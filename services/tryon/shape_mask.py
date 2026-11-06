"""Mask theo dáng đồ MỚI cho quần/chân váy/đầm (sửa lỗi chấm mù v2: DeCo giữ dáng đồ đang mặc khi đổi váy↔quần, ngắn↔dài).

AutoMasker (CatVTON/DeCo) chỉ che vùng đồ ĐANG mặc → mask có dáng đồ cũ, model tô đầy theo dáng đó. Ở đây cộng thêm vùng
mà đồ MỚI sẽ chiếm, tính từ DensePose: eo (đáy thân), gối (đỉnh cẳng chân), cổ chân (đáy cẳng chân) → gấu (hem) theo độ dài.
  - quần dài/short: từng ống = đùi + cẳng chân (DensePose) từ eo tới gấu, nới ngang;
  - chân váy/đầm: bao lồi hai chân từ eo tới gấu, xoè thêm ở gấu.
Luôn giữ nguyên vùng mặt/tay/bàn chân (strong protect).
"""
import cv2
import numpy as np

TORSO = (1, 2)
HANDS = (3, 4)
FEET = (5, 6)
THIGHS = (7, 8, 9, 10)
LEGS = (11, 12, 13, 14)
HEMS = ("mini", "knee", "midi", "maxi")


def _rows(m):
    r = np.where(m.any(1))[0]
    return (r.min(), r.max()) if len(r) else (None, None)


def landmarks(dp):
    """Toạ độ dọc eo / gối / cổ chân từ ảnh chỉ số phần cơ thể DensePose (H×W, 0..24). None nếu không thấy."""
    _, waist = _rows(np.isin(dp, TORSO))
    thigh_top, thigh_bot = _rows(np.isin(dp, THIGHS))
    leg_top, leg_bot = _rows(np.isin(dp, LEGS))
    foot_top, _ = _rows(np.isin(dp, FEET))
    if waist is None:
        waist = thigh_top
    knee = leg_top if leg_top is not None else thigh_bot
    ankle = foot_top if foot_top is not None else leg_bot
    return waist, knee, ankle


def hem_row(hem, waist, knee, ankle, h):
    if knee is None:  # không thấy chân (ảnh cắt ngang) → kéo tới đáy ảnh
        return h - 1
    if ankle is None or ankle <= knee:
        ankle = min(h - 1, knee + (knee - waist))
    return int({"mini": waist + 0.55 * (knee - waist), "knee": knee + 0.1 * (ankle - knee),
                "midi": knee + 0.55 * (ankle - knee), "maxi": ankle}[hem])


def target_region(dp, kind, hem):
    """Vùng đồ mới sẽ chiếm. kind: pants | skirt | dress. Trả mask uint8 0/1 (H×W)."""
    h, w = dp.shape
    waist, knee, ankle = landmarks(dp)
    if waist is None:
        return np.zeros_like(dp, dtype=np.uint8)
    y1 = hem_row(hem, waist, knee, ankle, h)
    band = np.zeros_like(dp, dtype=np.uint8)
    band[max(0, waist - h // 40):y1 + 1] = 1
    lower = np.isin(dp, THIGHS + LEGS).astype(np.uint8) & band
    if not lower.any():
        return lower
    k = max(3, w // 30) | 1
    if kind == "pants":
        reg = cv2.dilate(lower, np.ones((k // 2 | 1, k), np.uint8))  # nới ngang cho quần ống rộng
    else:
        pts = cv2.findNonZero(lower)
        reg = np.zeros_like(lower)
        cv2.fillPoly(reg, [cv2.convexHull(pts)], 1)
        # xoè: kéo dài gấu sang hai bên theo độ dài váy
        xs = np.where(lower[min(y1, h - 1) - 2:y1 + 1].any(0))[0] if lower[:y1 + 1].any() else []
        if len(xs):
            flare = int(0.15 * (xs.max() - xs.min() + 1)) + w // 50
            hull = np.vstack([pts.reshape(-1, 2), [[max(0, xs.min() - flare), y1], [min(w - 1, xs.max() + flare), y1]]])
            cv2.fillPoly(reg, [cv2.convexHull(hull.astype(np.int32))], 1)
        reg = cv2.dilate(reg, np.ones((k, k), np.uint8))
    reg[y1 + 1:] = 0
    return reg


def shape_aware_mask(base_mask, dp, category, kind=None, hem=None):
    """base_mask: mask AutoMasker (H×W, 0/255). category: upper | lower | dress. Áo giữ nguyên mask gốc."""
    m = (np.asarray(base_mask) > 127).astype(np.uint8)
    if category == "upper" or hem not in HEMS:
        return m * 255
    dp = cv2.resize(np.asarray(dp).astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
    kind = kind or ("dress" if category == "dress" else "pants")
    m |= target_region(dp, kind, hem)
    protect = cv2.dilate(np.isin(dp, HANDS + FEET).astype(np.uint8), np.ones((5, 5), np.uint8))
    return (m & (1 - protect)) * 255
