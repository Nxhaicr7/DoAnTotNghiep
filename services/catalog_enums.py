"""Enum của catalog-service (backend Java) → nhóm dùng bên trong service AI. Backend gửi đúng giá trị enum của mình."""
GENDER = {"MEN": "M", "WOMEN": "F", "UNISEX": "?", "KIDS": "?"}
PRODUCT_TYPES = ("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET", "JEANS", "PANTS", "SHORTS", "SKIRT", "DRESS",
                 "ACTIVEWEAR", "UNDERWEAR", "SLEEPWEAR")
GROUP = {**dict.fromkeys(("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET"), "upper"),
         **dict.fromkeys(("JEANS", "PANTS", "SHORTS", "SKIRT"), "lower"), "DRESS": "dress"}  # loại còn lại → "other"


def group(product_type):
    return GROUP.get(product_type, "other")
