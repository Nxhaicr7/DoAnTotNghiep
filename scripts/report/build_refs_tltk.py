"""Sinh danh sách TLTK (IEEE, đánh số theo thứ tự trích dẫn đầu tiên) + bảng chỗ chèn [n] cho tab ĐATN_prod.
Đầu vào: body.txt (thân bài ĐATN_prod xuất từ Google Doc). Đầu ra: markdown ra stdout."""
import re
import sys

T = "[Truy cập: 04/12/2026]"
W = lambda org, title, url: f"{org}, “{title}”. [Trực tuyến]. Địa chỉ: {url} {T}"

REFS = {
    # --- Chương 1 ---
    "vecom": W("Hiệp hội Thương mại điện tử Việt Nam (VECOM)", "Báo cáo Chỉ số Thương mại điện tử Việt Nam 2026", "https://vecom.vn/bao-cao-chi-so-thuong-mai-dien-tu-viet-nam-2026"),
    "coresight": W("Coresight Research", "The True Cost of Apparel Returns: Alarming Return Rates Require Loss-Minimization Solutions", "https://coresight.com/research/the-true-cost-of-apparel-returns-alarming-return-rates-require-loss-minimization-solutions/") + " (công bố 04/2023)",
    "coolmate": W("Coolmate", "Chính sách đổi trả", "https://www.coolmate.me/page/chinh-sach-doi-tra"),
    "ivymoda": W("IVY moda", "IVY moda – Thời trang công sở hiện đại", "https://ivymoda.com/"),
    "uniqlo": W("Uniqlo Việt Nam", "Uniqlo – Cửa hàng trực tuyến", "https://www.uniqlo.com/vn/vi/"),
    # --- Chương 2 ---
    "que": "T. Đ. Quế, Giáo trình Kiến trúc và thiết kế phần mềm, 2016.",
    "hung": W("N. M. Hùng", "Software: Art of Design and Programming", "https://softwaredesign.home.blog/tutorials/"),
    # --- Chương 3: thử đồ ---
    "fastapi": W("S. Ramírez", "FastAPI Documentation", "https://fastapi.tiangolo.com/"),
    "viton": "X. Han, Z. Wu, Z. Wu, R. Yu, L. S. Davis, “VITON: An Image-based Virtual Try-on Network,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 7543–7552.",
    "cpvton": "B. Wang, H. Zheng, X. Liang, Y. Chen, L. Lin, M. Yang, “Toward Characteristic-Preserving Image-based Virtual Try-On Network,” in Proc. European Conference on Computer Vision (ECCV), 2018, pp. 589–604.",
    "vitonhd": "S. Choi, S. Park, M. Lee, J. Choo, “VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization,” in Proc. CVPR, 2021, pp. 14131–14140.",
    "ldm": "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer, “High-Resolution Image Synthesis with Latent Diffusion Models,” in Proc. CVPR, 2022, pp. 10684–10695.",
    "idm": "Y. Choi, S. Kwak, K. Lee, H. Choi, J. Shin, “Improving Diffusion Models for Authentic Virtual Try-on in the Wild,” in Proc. ECCV, 2024. arXiv:2403.05139.",
    "catvton": "Z. Chong, X. Dong, H. Li, S. Zhang, W. Zhang, X. Zhang, H. Zhao, D. Jiang, X. Liang, “CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models,” in Proc. International Conference on Learning Representations (ICLR), 2025. arXiv:2407.15886.",
    "deco": "K. Na, J. Choi, I. Kim, “Rethinking Garment Conditioning in Diffusion-based Virtual Try-On: Decouple, Don't Denoise,” in Proc. ECCV, 2026. arXiv:2511.18775. Mã nguồn: https://github.com/Levinna/DeCo-VTON",
    "ddpm": "J. Ho, A. Jain, P. Abbeel, “Denoising Diffusion Probabilistic Models,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 6840–6851.",
    "cfg": "J. Ho, T. Salimans, “Classifier-Free Diffusion Guidance,” in NeurIPS Workshop on Deep Generative Models and Downstream Applications, 2021. arXiv:2207.12598.",
    "densepose": "R. A. Güler, N. Neverova, I. Kokkinos, “DensePose: Dense Human Pose Estimation in the Wild,” in Proc. CVPR, 2018, pp. 7297–7306.",
    "schp": "P. Li, Y. Xu, Y. Wei, Y. Yang, “Self-Correction for Human Parsing,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 44, no. 6, pp. 3260–3271, 2022.",
    "fastfit": "Z. Chong, Y. Lei, S. Zhang, Z. He, Z. Wang, X. Zhang, X. Dong, Y. Wu, D. Jiang, X. Liang, “FastFit: Accelerating Multi-Reference Virtual Try-On via Cacheable Diffusion Models,” arXiv:2508.20586, 2025.",
    "mobilevton": "Z. Wan, C. Chen, R. Lin, J. Huang, T. Chen, Y. Xu, T. Liu, M. Gong, “Mobile-VTON: High-Fidelity On-Device Virtual Try-On,” in Proc. CVPR, 2026. arXiv:2603.00947.",
    "dresscode": "D. Morelli, M. Fincato, M. Cornia, F. Landi, F. Cesari, R. Cucchiara, “Dress Code: High-Resolution Multi-Category Virtual Try-On,” in Proc. ECCV, 2022, pp. 345–362.",
    "maskrcnn": "K. He, G. Gkioxari, P. Dollár, R. Girshick, “Mask R-CNN,” in Proc. IEEE International Conference on Computer Vision (ICCV), 2017, pp. 2961–2969.",
    "siglip": "X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer, “Sigmoid Loss for Language Image Pre-Training,” in Proc. ICCV, 2023, pp. 11975–11986.",
    "dream": "J. Zhou, T. Ding, T. Chen, J. Jiang, I. Zharkov, Z. Zhu, L. Liang, “DREAM: Diffusion Rectification and Estimation-Adaptive Models,” in Proc. CVPR, 2024, pp. 8342–8351.",
    "adamw": "I. Loshchilov, F. Hutter, “Decoupled Weight Decay Regularization,” in Proc. ICLR, 2019.",
    "wiseft": "M. Wortsman et al., “Robust Fine-Tuning of Zero-Shot Models,” in Proc. CVPR, 2022, pp. 7959–7971.",
    "ssim": "Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, “Image Quality Assessment: From Error Visibility to Structural Similarity,” IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600–612, 2004.",
    "lpips": "R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, “The Unreasonable Effectiveness of Deep Features as a Perceptual Metric,” in Proc. CVPR, 2018, pp. 586–595.",
    "wilson": "E. B. Wilson, “Probable Inference, the Law of Succession, and Statistical Inference,” Journal of the American Statistical Association, vol. 22, no. 158, pp. 209–212, 1927.",
    "mcnemar": "Q. McNemar, “Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages,” Psychometrika, vol. 12, no. 2, pp. 153–157, 1947.",
    # --- Chương 3: tìm kiếm, chatbot ---
    "clip": "A. Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” in Proc. International Conference on Machine Learning (ICML), 2021, pp. 8748–8763.",
    "siglip2": "M. Tschannen et al., “SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features,” arXiv:2502.14786, 2025.",
    "vit": "A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” in Proc. ICLR, 2021.",
    "lora": "E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” in Proc. ICLR, 2022.",
    "hm": W("H&M Group, Kaggle", "H&M Personalized Fashion Recommendations", "https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations") + " (2022)",
    "vinai": "T.-D. H. Nguyen, D. Phung, D. T.-C. Nguyen, H. M. Tran, M. Luong, T. D. Vo, H. H. Bui, D. Phung, D. Q. Nguyen, “A Vietnamese-English Neural Machine Translation System,” in Proc. Interspeech, 2022, pp. 5543–5544.",
    "ndcg": "K. Järvelin, J. Kekäläinen, “Cumulated Gain-Based Evaluation of IR Techniques,” ACM Transactions on Information Systems, vol. 20, no. 4, pp. 422–446, 2002.",
    "efron": "B. Efron, “Bootstrap Methods: Another Look at the Jackknife,” The Annals of Statistics, vol. 7, no. 1, pp. 1–26, 1979.",
    "wilcoxon": "F. Wilcoxon, “Individual Comparisons by Ranking Methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.",
    "ji": "Z. Ji et al., “Survey of Hallucination in Natural Language Generation,” ACM Computing Surveys, vol. 55, no. 12, pp. 1–38, 2023.",
    "rag": "P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 9459–9474.",
    "openai_fc": W("OpenAI", "Function calling – OpenAI API Documentation", "https://platform.openai.com/docs/guides/function-calling"),
    "gpt41": W("OpenAI", "Introducing GPT-4.1 in the API", "https://openai.com/index/gpt-4-1/") + " (công bố 14/04/2025)",
    "structured": W("OpenAI", "Structured model outputs – OpenAI API Documentation", "https://developers.openai.com/api/docs/guides/structured-outputs"),
    "gemini": W("Google", "OpenAI compatibility – Gemini API Documentation", "https://ai.google.dev/gemini-api/docs/openai"),
    # --- Chương 4 ---
    "react": W("Meta Open Source", "React Documentation", "https://react.dev/"),
    "next": W("Vercel", "Next.js Documentation", "https://nextjs.org/docs"),
    "vite": W("Vite", "Vite Guide", "https://vite.dev/guide/"),
    "springboot": W("Spring", "Spring Boot Reference Documentation", "https://docs.spring.io/spring-boot/"),
    "newman": "S. Newman, Building Microservices: Designing Fine-Grained Systems, 2nd ed. O'Reilly Media, 2021.",
    "richardson": "C. Richardson, Microservices Patterns: With Examples in Java. Manning Publications, 2018.",
    "scg": W("Spring", "Spring Cloud Gateway Reference", "https://docs.spring.io/spring-cloud-gateway/reference/"),
    "rabbitmq": W("RabbitMQ", "RabbitMQ Documentation", "https://www.rabbitmq.com/docs"),
    "sagas": "H. Garcia-Molina, K. Salem, “Sagas,” in Proc. ACM SIGMOD International Conference on Management of Data, 1987, pp. 249–259.",
    "rfc6749": "D. Hardt, “The OAuth 2.0 Authorization Framework,” RFC 6749, IETF, 2012.",
    "rfc7519": "M. Jones, J. Bradley, N. Sakimura, “JSON Web Token (JWT),” RFC 7519, IETF, 2015.",
    "keycloak": W("Keycloak", "Keycloak Documentation", "https://www.keycloak.org/documentation"),
    "newman_bff": W("S. Newman", "Pattern: Backends For Frontends", "https://samnewman.io/patterns/architectural/bff/"),
    "rfc_browser": "A. Parecki, P. De Ryck, D. Waite, “OAuth 2.0 for Browser-Based Applications,” RFC 10017, IETF, 2026.",
    "pg": W("PostgreSQL Global Development Group", "PostgreSQL 16 Documentation", "https://www.postgresql.org/docs/16/"),
    "flyway": W("Redgate", "Flyway Documentation", "https://documentation.red-gate.com/flyway"),
    "redis": W("Redis", "Redis Documentation", "https://redis.io/docs/latest/"),
    "minio": W("MinIO", "MinIO Object Storage", "https://github.com/minio/minio"),
    "payos": W("payOS", "Tài liệu tích hợp payOS", "https://payos.vn/docs/"),
    "ghn": W("Giao Hàng Nhanh", "Tài liệu API GHN", "https://api.ghn.vn/"),
    "docker": W("Docker", "Docker Documentation", "https://docs.docker.com/"),
    "nginx": W("NGINX", "nginx documentation", "https://nginx.org/en/docs/"),
}

# (mục, cụm tìm kiếm có '|' tại chỗ chèn — không có '|' thì chèn ở cuối cụm, [khóa], cụm cần THAY bằng [n] hoặc None)
CITES = [
    ("1.1", "Thương mại điện tử thời trang đang phát triển mạnh mẽ", ["vecom"], None),
    ("1.1", "tỷ lệ hoàn trả hàng luôn ở mức cao", ["coresight"], None),
    ("1.2.1", "chính sách đổi trả 60 ngày miễn phí", ["coolmate"], None),
    ("1.2.2", "qua chatbox hoặc tổng đài hỗ trợ", ["ivymoda"], None),
    ("1.2.3", "MySize ASSIST dựa trên dữ liệu người dùng", ["uniqlo"], None),
    ("Mở đầu Chương 2", "biểu đồ tuần tự cho các chức năng chính", ["que", "hung"], None),
    ("3.1", "viết bằng Python (FastAPI)", ["fastapi"], None),
    ("3.2.2", "như VITON, CP-VTON và VITON-HD", ["viton", "cpvton", "vitonhd"], None),
    ("3.2.2", "được huấn luyện trước như Stable Diffusion", ["ldm"], None),
    ("3.2.2", "Các mô hình tiêu biểu gồm IDM-VTON, CatVTON và DeCo-VTON", ["idm", "catvton", "deco"], None),
    ("3.2.2", "Mô hình khuếch tán gồm hai quá trình", ["ddpm"], None),
    ("3.2.2", "giúp giảm mạnh chi phí tính toán", ["ldm"], None),
    ("3.2.2", "để tăng mức bám theo điều kiện", ["cfg"], None),
    ("3.2.2", "DeCo-VTON (ECCV 2026)", ["deco"], "(ECCV 2026)"),
    ("3.2.3", "đếm số người trong ảnh bằng DensePose", ["densepose"], None),
    ("3.2.3", "Mô-đun AutoMasker", ["catvton"], None),
    ("3.2.3", "kết hợp DensePose (bản đồ bề mặt cơ thể) và SCHP", ["schp"], None),
    ("3.2.4 (Bảng 3.2)", "DeCo-VTON| (512×384, 10 bước)", ["deco"], None),
    ("3.2.4 (Bảng 3.2)", "FastFit| (1024×768", ["fastfit"], None),
    ("3.2.4 (Bảng 3.2)", "CatVTON| (512×384, 10 bước)", ["catvton"], None),
    ("3.2.4 (Bảng 3.2)", "Mobile-VTON| (1024×768", ["mobilevton"], None),
    ("3.2.5", "Mô hình gốc được huấn luyện trên DressCode", ["dresscode"], None),
    ("3.2.5", "mô hình phát hiện khung xương Keypoint R-CNN", ["maskrcnn"], None),
    ("3.2.5", "Lọc bằng mô hình SigLIP| ở chế độ phân loại", ["siglip"], None),
    ("3.2.6", "theo mô tả trong bài báo gốc", ["deco"], None),
    ("3.2.6", "Áp dụng kỹ thuật DREAM", ["dream"], None),
    ("3.2.6", "Bộ tối ưu AdamW", ["adamw"], None),
    ("3.2.6", "WiSE-FT (Wortsman và cộng sự, CVPR 2022)", ["wiseft"], "(Wortsman và cộng sự, CVPR 2022)"),
    ("3.2.8", "SSIM (độ tương đồng cấu trúc)", ["ssim"], None),
    ("3.2.8", "LPIPS (khoảng cách cảm nhận)", ["lpips"], None),
    ("3.2.8", "kèm khoảng tin cậy Wilson 95%", ["wilson"], None),
    ("3.2.8", "So sánh từng cặp bằng kiểm định McNemar chính xác", ["mcnemar"], None),
    ("3.3.2", "CLIP (Radford và cộng sự, 2021)", ["clip"], "(Radford và cộng sự, 2021)"),
    ("3.3.2", "SigLIP (Zhai và cộng sự, 2023)", ["siglip"], "(Zhai và cộng sự, 2023)"),
    ("3.3.2", "SigLIP2 (2025)", ["siglip2"], "(2025)"),
    ("3.3.2", "bộ mã hoá ảnh dạng Vision Transformer", ["vit"], None),
    ("3.3.2", "LoRA (Low-Rank Adaptation)", ["lora"], None),
    ("3.3.4", "H&M|: 16.405 ảnh huấn luyện", ["hm"], None),
    ("3.3.4", "và mô tả dài dịch máy", ["vinai"], None),
    ("3.3.5", "Độ đo NDCG@10| cho kết quả cùng chiều", ["ndcg"], None),
    ("3.3.5", "dịch truy vấn tiếng Việt sang tiếng Anh rồi tìm", ["vinai"], None),
    ("3.3.5", "khoảng tin cậy bootstrap 95%", ["efron"], None),
    ("3.3.5", "kiểm định Wilcoxon", ["wilcoxon"], None),
    ("3.5.2", "thông tin sai (hiện tượng ảo giác)", ["ji"], None),
    ("3.5.2", "RAG (Retrieval-Augmented Generation)|:", ["rag"], None),
    ("3.5.2", "(tool calling hay function calling)|:", ["openai_fc"], None),
    ("3.5.3", "Chatbot sử dụng mô hình gpt-4.1-mini", ["gpt41"], None),
    ("3.5.3", "theo lược đồ cố định (structured output)", ["structured"], None),
    ("3.5.3", "bằng mô hình dự phòng Gemini Flash-Lite", ["gemini"], None),
    ("4.1.1", "React là thư viện JavaScript mã nguồn mở dùng để xây dựng giao diện người dùng", ["react"], None),
    ("4.1.1", "Next.js là framework xây dựng trên React", ["next"], None),
    ("4.1.1", "Vite là công cụ build cho các dự án frontend", ["vite"], None),
    ("4.1.2", "giúp tạo nhanh các ứng dụng Spring chạy độc lập", ["springboot"], None),
    ("4.1.2", "Microservices là phong cách kiến trúc chia ứng dụng thành nhiều dịch vụ nhỏ", ["newman", "richardson"], None),
    ("4.1.2", "xây dựng cổng API (API Gateway) trên nền Spring", ["scg"], None),
    ("4.1.3", "cài đặt giao thức AMQP", ["rabbitmq"], None),
    ("4.1.3", "mỗi giao dịch chạy trong một dịch vụ", ["sagas", "richardson"], None),
    ("4.1.3", "trong cùng giao dịch với dữ liệu nghiệp vụ", ["richardson"], None),
    ("4.1.3", "Idempotent Consumer [T10]", ["richardson"], "[T10]"),
    ("4.1.4", "mà không cần biết mật khẩu của họ", ["rfc6749"], None),
    ("4.1.4", "để bên nhận kiểm tra token không bị sửa đổi", ["rfc7519"], None),
    ("4.1.4", "quản lý danh tính và truy cập", ["keycloak"], None),
    ("4.1.4", "phục vụ đúng nhu cầu của giao diện đó", ["newman_bff"], None),
    ("4.1.4", "BFF còn được mô tả như một cách bảo vệ token", ["rfc_browser"], None),
    ("4.1.5", "quan hệ đối tượng mã nguồn mở", ["pg"], None),
    ("4.1.5", "muốn thay đổi thì thêm tệp mới", ["flyway"], None),
    ("4.1.5", "theo dạng khóa và giá trị", ["redis"], None),
    ("4.1.5", "tương thích với API Amazon S3", ["minio"], None),
    ("4.1.6", "gửi kết quả giao dịch về hệ thống qua webhook", ["payos"], None),
    ("4.1.6", "tạo vận đơn và nhận trạng thái đơn hàng qua webhook", ["ghn"], None),
    ("4.1.6", "rồi dùng kết quả để trả lời", ["openai_fc"], None),
    ("4.1.7", "rồi khởi chạy tất cả bằng một lệnh", ["docker"], None),
    ("4.1.7", "Nginx là web server mã nguồn mở", ["nginx"], None),
]


def clean(s):
    for _ in range(3):
        s = re.sub(r"\\(.)", r"\1", s)
    s = s.replace("*", "")
    s = re.sub(r"\[([^\]]*)\]\(http[^)]*\)", r"\1", s)  # [text](url) -> text
    return s


def fmt(nums):
    nums = sorted(set(nums))
    runs, out = [], []
    for n in nums:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    for r in runs:
        out.append(f"[{r[0]}]–[{r[-1]}]" if len(r) >= 3 else ", ".join(f"[{x}]" for x in r))
    return ", ".join(out)


body = clean(open(sys.argv[1], encoding="utf-8").read())
items, bad = [], []
for sec, anchor, keys, repl in CITES:
    find = anchor.replace("|", "")
    cnt = body.count(find)
    if cnt != 1:
        bad.append((anchor, cnt))
        continue
    items.append((body.index(find), sec, anchor, keys, repl))
if bad:
    sys.exit("Anchor không duy nhất/không thấy: " + repr(bad))
missing = [k for _, _, _, ks, _ in items for k in ks if k not in REFS]
if missing:
    sys.exit("Thiếu REFS: " + repr(missing))

items.sort()
num = {}
for _, _, _, keys, _ in items:
    for k in keys:
        num.setdefault(k, len(num) + 1)
unused = [k for k in REFS if k not in num]
if unused:
    sys.exit("REFS chưa được trích: " + repr(unused))

print("## Phần A. Danh sách TÀI LIỆU THAM KHẢO mới (thay toàn bộ danh sách cũ)\n")
for k, n in sorted(num.items(), key=lambda x: x[1]):
    print(f"[{n}] {REFS[k]}\n")

print("\n## Phần B. Chỗ chèn số trích dẫn trong bài (theo thứ tự từ đầu đến cuối)\n")
print("Cách làm: Ctrl+F trong Google Doc, dán cụm ở cột 2, rồi làm theo cột 3. Số đặt TRƯỚC dấu chấm/dấu phẩy, cách chữ trước một dấu cách.\n")
print("| # | Mục | Tìm cụm này | Thao tác |")
print("|---|---|---|---|")
for i, (_, sec, anchor, keys, repl) in enumerate(items, 1):
    c = fmt([num[k] for k in keys])
    show = anchor.replace("|", "▮") if "|" in anchor else anchor + "▮"
    if repl:
        act = f"Thay «{repl}» bằng «{c}»"
        show = anchor
    else:
        act = f"Chèn « {c}» vào chỗ ▮"
    print(f"| {i} | {sec} | {show} | {act} |")
print(f"\n<!-- {len(num)} tài liệu, {len(items)} chỗ chèn -->")
print("KEYNUM", {k: v for k, v in num.items()}, file=sys.stderr)
