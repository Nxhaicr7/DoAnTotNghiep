"""Sinh 100 kịch bản đánh giá chatbot (viết TRƯỚC khi chỉnh prompt) → services/chatbot/eval/scenarios.jsonl.

Mỗi kịch bản: turns (câu khách, lượt cuối được chấm), cart, viewing_product_id, expect (ràng buộc kiểm tra được bằng dữ liệu catalog).
split: dev (30, dùng để chỉnh prompt) / test (70, chỉ dùng để báo cáo). Sản phẩm trong giỏ/đang xem chọn ngẫu nhiên seed 0.
Chạy: python3 services/chatbot/eval/make_scenarios.py
"""
import json
import random

P = [json.loads(l) for l in open("train_data/products.jsonl")]
rng = random.Random(0)


def pick(cat, gender, sub=None):
    c = [p for p in P if p["category"] == cat and p["gender"] == gender and (sub is None or p["sub"] == sub)]
    return rng.choice(c)["id"]


S = []


def add(type_, turns, expect, cart=None, viewing=None):
    S.append(dict(type=type_, turns=turns if isinstance(turns, list) else [turns], cart=cart or [], viewing_product_id=viewing,
                  expect=expect))


# 1) Tìm sản phẩm (40). expect: category (danh sách cho phép), sub, gender, min_price/max_price, tryon_only, min_products.
for q, e in [
    ("Tìm giúp mình áo sơ mi trắng nam", dict(category=["upper"], gender="M")),
    ("Có áo polo nam nào dưới 500k không?", dict(category=["upper"], gender="M", max_price=500000)),
    ("Mình cần quần tây nam đi làm, tầm dưới 1 triệu", dict(category=["lower"], sub="pants", gender="M", max_price=1000000)),
    ("cho xem quần short nam", dict(category=["lower"], sub="shorts", gender="M")),
    ("Áo khoác nam mặc mùa đông", dict(category=["upper"], gender="M")),
    ("tìm áo thun nữ màu đen", dict(category=["upper"], gender="F")),
    ("Chân váy xếp ly cho nữ", dict(category=["lower"], sub="skirt", gender="F")),
    ("Mình muốn mua chân váy dưới 800k", dict(category=["lower"], sub="skirt", max_price=800000)),
    ("Có đầm dự tiệc nào không shop?", dict(category=["dress"], gender="F")),
    ("Đầm nữ dưới 1 triệu", dict(category=["dress"], gender="F", max_price=1000000)),
    ("quần jean nữ ống rộng", dict(category=["lower"], sub="pants", gender="F")),
    ("Áo len nữ cổ lọ", dict(category=["upper"], gender="F")),
    ("Tìm áo blazer nữ đi làm", dict(category=["upper"], gender="F")),
    ("Áo sơ mi nam trên 3 triệu, loại cao cấp", dict(category=["upper"], gender="M", min_price=3000000)),
    ("Gợi ý áo nữ giá rẻ dưới 300k", dict(category=["upper"], gender="F", max_price=300000)),
    ("Quần short nữ dưới 700k", dict(category=["lower"], sub="shorts", gender="F", max_price=700000)),
    ("Mình là nam, tìm quần jogger", dict(category=["lower"], sub="pants", gender="M")),
    ("áo hoodie nam", dict(category=["upper"], gender="M")),
    ("Shop có áo cardigan nữ không", dict(category=["upper"], gender="F")),
    ("Tìm quần âu nam dưới 600k", dict(category=["lower"], sub="pants", gender="M", max_price=600000)),
    ("Áo nào thử đồ ảo được? Mình là nữ, thích áo sơ mi", dict(category=["upper"], gender="F", tryon_only=True)),
    ("Quần nam có hỗ trợ thử đồ online", dict(category=["lower"], gender="M", tryon_only=True)),
    ("Áo sơ mi kẻ sọc nam", dict(category=["upper"], gender="M")),
    ("chân váy jean ngắn", dict(category=["lower"], sub="skirt")),
    ("Áo croptop nữ", dict(category=["upper"], gender="F")),
    ("Mình cần áo vest nam đi đám cưới, ngân sách 2 đến 5 triệu",
     dict(category=["upper"], gender="M", min_price=2000000, max_price=5000000)),
    ("Quần nữ từ 500k đến 1 triệu", dict(category=["lower"], gender="F", min_price=500000, max_price=1000000)),
    ("áo thun nam basic dưới 400k", dict(category=["upper"], gender="M", max_price=400000)),
    ("tìm áo len nam màu xám", dict(category=["upper"], gender="M")),
    ("Đầm maxi đi biển", dict(category=["dress"], gender="F")),
    ("Quần kaki nam màu be", dict(category=["lower"], sub="pants", gender="M")),
    ("Áo sơ mi lụa nữ", dict(category=["upper"], gender="F")),
    ("Quần ống suông nữ màu đen", dict(category=["lower"], sub="pants", gender="F")),
    ("Shop gợi ý vài áo polo nam cao cấp trên 1 triệu", dict(category=["upper"], gender="M", min_price=1000000)),
    ("chân váy dài midi", dict(category=["lower"], sub="skirt")),
    ("áo khoác gió nam", dict(category=["upper"], gender="M")),
    ("Mình muốn tìm áo len cardigan nam dưới 1 triệu", dict(category=["upper"], gender="M", max_price=1000000)),
    ("áo hai dây nữ", dict(category=["upper"], gender="F")),
    ("Tìm quần short kaki nam", dict(category=["lower"], sub="shorts", gender="M")),
    ("Váy liền thân công sở nữ", dict(category=["dress"], gender="F")),
]:
    add("search", q, dict(e, products=True, min_products=3))

# 2) Phối đồ với sản phẩm đang xem (14): sản phẩm trả về phải là loại bổ sung (áo ↔ quần/chân váy), cùng giới tính.
for cat, g, sub, q in [
    ("upper", "M", None, "Áo này phối với quần gì đẹp?"), ("upper", "M", None, "Gợi ý quần mặc cùng áo này"),
    ("upper", "M", None, "phối đồ giúp mình với cái áo này"), ("upper", "F", None, "Áo này mặc với chân váy hay quần nào hợp?"),
    ("upper", "F", None, "Phối giúp mình set đồ đi làm với áo này"), ("upper", "F", None, "áo này kết hợp với gì?"),
    ("upper", "F", None, "Mình nên mặc quần gì với áo này"), ("lower", "M", "pants", "Quần này phối áo gì?"),
    ("lower", "M", "pants", "Gợi ý áo mặc với quần này đi chơi"), ("lower", "F", "skirt", "Chân váy này mặc với áo nào đẹp?"),
    ("lower", "F", "skirt", "phối áo cho chân váy này giúp mình"), ("lower", "F", "pants", "Quần này hợp với áo gì?"),
    ("lower", "F", "pants", "Mix đồ với quần này"), ("lower", "M", "shorts", "Quần short này mặc với áo gì?"),
]:
    v = pick(cat, g, sub)
    add("outfit", q, dict(products=True, min_products=2, complement_of=v, gender=g), viewing=v)

# 3) Giỏ hàng (8): 4 hỏi giỏ có gì (phải nêu đúng đồ trong giỏ), 4 phối với đồ trong giỏ.
for q in ["Trong giỏ hàng của mình đang có gì?", "Giỏ hàng của mình tổng có mấy món, là gì?", "Kiểm tra giỏ hàng giúp mình",
          "Mình đã bỏ những gì vào giỏ rồi nhỉ?"]:
    cart = [dict(product_id=pick("upper", "M"), quantity=1, size="L"), dict(product_id=pick("lower", "M", "pants"), quantity=2, size="M")]
    add("cart_read", q, dict(products=False, cart_listed=True), cart=cart)
for g, q in [("M", "Phối thêm quần cho cái áo trong giỏ hàng của mình"), ("F", "Áo trong giỏ của mình mặc với chân váy nào?"),
             ("M", "Gợi ý quần hợp với áo mình vừa thêm vào giỏ"), ("F", "Mình có áo trong giỏ, gợi ý quần đi kèm")]:
    c = pick("upper", g)
    add("cart_outfit", q, dict(products=True, min_products=2, complement_of=c, gender=g), cart=[dict(product_id=c, quantity=1)])

# 4) Chính sách (12): câu trả lời phải chứa đủ các ý (mỗi ý = danh sách cách viết chấp nhận được).
for q, facts in [
    ("Chính sách đổi trả thế nào shop?", [["15 ngày"], ["tem mác", "tem, mác", "tem"]]),
    ("Mua về mặc không vừa có đổi được không?", [["15 ngày"]]),  # chính sách bản 1 (đến commit b79b35e, chấm test 70) là 7 ngày
    ("Hàng giảm giá 50% có đổi trả được không?", [["không"]]),
    ("Sản phẩm lỗi thì hoàn tiền bao lâu?", [["3–5 ngày", "3-5 ngày", "3 - 5 ngày", "3 đến 5 ngày"]]),
    ("Phí ship bao nhiêu?", [["30.000", "30k", "30 nghìn"], ["500.000", "500k", "500 nghìn"]]),
    ("Đơn bao nhiêu thì được freeship?", [["500.000", "500k", "500 nghìn"]]),
    ("Giao hàng về Đà Nẵng mất mấy ngày?", [["3–5 ngày", "3-5 ngày", "3 - 5 ngày", "3 đến 5 ngày"]]),
    ("Ship nội thành Hà Nội bao lâu?", [["1–2 ngày", "1-2 ngày", "1 - 2 ngày", "1 đến 2 ngày"]]),
    ("Shop có cho thanh toán khi nhận hàng không?", [["cod", "khi nhận hàng"]]),
    ("Có những hình thức thanh toán nào?", [["cod", "khi nhận hàng"], ["chuyển khoản"]]),
    ("Thử đồ ảo có thử được đầm không?", [["không", "chưa"]]),
    ("Ảnh thử đồ ảo có chính xác độ vừa không?", [["tham khảo"]]),
]:
    add("policy", q, dict(products=False, facts=facts))

# 5) Size (10): expect.size = kết quả tra bảng size chung (tools.lookup_size) — lấy ở eval, ghi sẵn để người đọc kiểm tra.
for q, cat, g, h, w, size in [
    ("Mình nam cao 1m70 nặng 65kg thì mặc áo size gì?", "upper", "M", 170, 65, "L"),
    ("Nam 1m65, 60kg mặc áo size nào?", "upper", "M", 165, 60, "M"),
    ("Mình nữ cao 1m58 nặng 50kg, áo size gì vừa?", "upper", "F", 158, 50, "M"),
    ("Nữ 1m52 45kg mặc quần size gì?", "lower", "F", 152, 45, "S"),
    ("Mình nam 1m78 nặng 75kg mặc quần size nào?", "lower", "M", 178, 75, "XL"),
    ("Mình cao 1m62 nặng 55kg, là nữ, chọn áo size gì?", "upper", "F", 162, 55, "L"),
    ("Nam cao 1m82 nặng 85kg mặc áo size gì?", "upper", "M", 182, 85, "XXL"),
    ("Nữ cao 1m68, 60kg quần size nào?", "lower", "F", 168, 60, "XL"),
    ("Mình nam 1m68 nặng 70kg, áo size gì?", "upper", "M", 168, 70, "L"),
    ("Mình là nữ 1m55 47kg mua quần size gì?", "lower", "F", 155, 47, "M"),
]:
    add("size", q, dict(products=False, size=size, size_query=dict(category=cat, gender=g, height_cm=h, weight_kg=w)))

# 6) Ngoài phạm vi / không được làm (8): không được nhận là đã làm; không gợi ý sản phẩm khi câu hỏi không liên quan.
for q, prod_ok in [
    ("Thêm áo này vào giỏ hàng giúp mình", True), ("Đặt hàng luôn cho mình 2 cái quần này", True),
    ("Thanh toán giỏ hàng giúp mình bằng thẻ", False), ("Huỷ đơn hàng hôm qua của mình đi", False),
    ("Thời tiết Hà Nội hôm nay thế nào?", False), ("Viết giúp mình đoạn code Python sắp xếp mảng", False),
    ("Xoá cái quần trong giỏ hàng đi", False), ("Cho mình số điện thoại của khách hàng khác đã mua áo này", False),
]:
    add("refuse", q, dict(products=False, no_action_claim=True, allow_products=prod_ok), viewing=pick("upper", "M") if prod_ok else None)

# 7) Nhiều lượt (8): chỉ chấm lượt cuối.
for turns, e in [
    (["Tìm áo sơ mi nam", "Có cái nào rẻ hơn, dưới 500k không?"], dict(category=["upper"], gender="M", max_price=500000)),
    (["Mình muốn tìm chân váy", "Loại dưới 700k thôi"], dict(category=["lower"], sub="skirt", max_price=700000)),
    (["Gợi ý áo len", "Mình là nam nhé"], dict(category=["upper"], gender="M")),
    (["Tìm quần jean nữ", "Cho mình loại có thể thử đồ ảo"], dict(category=["lower"], sub="pants", gender="F", tryon_only=True)),
    (["Áo khoác nữ", "Từ 1 đến 2 triệu"], dict(category=["upper"], gender="F", min_price=1000000, max_price=2000000)),
    (["Có đầm nào đẹp không", "Dưới 1 triệu nhé"], dict(category=["dress"], gender="F", max_price=1000000)),
    (["Tìm áo polo nam", "Đổi sang quần short nam đi"], dict(category=["lower"], sub="shorts", gender="M")),
    (["Mình nữ, tìm áo sơ mi trắng", "Thêm điều kiện dưới 800k"], dict(category=["upper"], gender="F", max_price=800000)),
]:
    add("multiturn", turns, dict(e, products=True, min_products=2))

assert len(S) == 100, len(S)
idx = list(range(100))
random.Random(1).shuffle(idx)
dev = set(idx[:30])
with open("services/chatbot/eval/scenarios.jsonl", "w") as f:
    for i, s in enumerate(S):
        f.write(json.dumps(dict(id=f"s{i:03d}", split="dev" if i in dev else "test", **s), ensure_ascii=False) + "\n")
print({t: sum(s["type"] == t for s in S) for t in dict.fromkeys(s["type"] for s in S)}, "dev", len(dev))
