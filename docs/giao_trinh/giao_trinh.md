# Giáo trình WaRS: từ CNN đến eWaSR-Lite

Nov 25, 2026 · @HauHuy

Tài liệu này dẫn từ kiến thức ANN/CNN cơ bản đến toàn bộ đề tài: một mạng phân đoạn ảnh tìm vật cản trên mặt nước cho thuyền không người lái, chạy 22,7 ảnh/giây trên Raspberry Pi 5 + Hailo-8L. Mỗi phần gồm lý thuyết, công thức, lý do và cách tự làm lại; đọc theo thứ tự từ trên xuống.

## 1. Bài toán và vì sao chọn phân đoạn ảnh

Thuyền không người lái (USV) cần biết **vật cản nằm ở đâu trên mặt nước** từ ảnh camera, đủ nhanh để né (≥ 20 ảnh/giây), trên phần cứng rẻ và ít điện (Raspberry Pi 5 + chip AI Hailo-8L, khoảng 150 USD).

Có hai cách "nhìn" ảnh:

| Cách | Đầu ra | Ưu điểm | Nhược điểm với USV |
| --- | --- | --- | --- |
| Phát hiện vật (object detection, ví dụ YOLO) | hộp bao + tên lớp (thuyền, phao…) | nhanh, phổ biến | chỉ thấy những lớp đã học; một khúc gỗ hay túi rác lạ sẽ bị bỏ qua |
| **Phân đoạn ảnh** (semantic segmentation) | mỗi pixel một nhãn | tìm được **mọi** vật cản, cả loại chưa từng thấy; cho luôn mép nước | không biết tên vật |

Mẹo của bài toán mặt nước: chỉ cần **3 lớp** — *nước*, *trời*, *vật cản*. Mọi thứ không phải nước hay trời đều là vật cản. Vì vậy mô hình không cần biết "đây là gì", chỉ cần biết "đây có phải nước không". Đây là lý do cả dòng nghiên cứu WaSR (Đại học Ljubljana) và đề tài này chọn phân đoạn.

Chuỗi xử lý trên thuyền: ảnh camera → mạng phân đoạn (trên chip Hailo) → mask 3 lớp → tìm mép nước → các vùng vật cản dưới mép nước → danh sách vật cản kèm hướng → bộ lập kế hoạch đường đi (ngoài phạm vi đề tài).

## 2. Nền tảng: từ ANN, CNN đến phân đoạn ảnh

Phần này nhắc lại vừa đủ kiến thức để đọc kiến trúc ở phần 4.

**Nơ-ron và lớp kết nối đầy đủ (ANN).** Một nơ-ron nhân đầu vào với trọng số, cộng bias, rồi qua hàm kích hoạt φ (ReLU: giữ số dương, số âm thành 0):

```latex
y = \varphi\Big(\sum_i w_i x_i + b\Big), \qquad \mathrm{ReLU}(z) = \max(0, z)
```

**Tích chập (CNN).** Thay vì nối mọi pixel, một bộ lọc nhỏ k×k (thường 3×3) trượt trên ảnh; cùng bộ trọng số dùng lại ở mọi vị trí. Với ảnh có C kênh vào (RGB: C = 3), kênh ra thứ o tại vị trí (i, j):

```latex
y_{o}(i,j) = b_o + \sum_{c=1}^{C} \sum_{u,v} w_{o,c}(u,v)\, x_c(i+u,\, j+v)
```

Xếp nhiều lớp tích chập + ReLU: lớp đầu thấy cạnh, lớp sau thấy hình dạng, lớp sâu thấy "thuyền", "mặt nước". **Stride 2** (bước nhảy 2) hoặc **pooling** làm ảnh đặc trưng nhỏ đi một nửa mỗi chiều, để mỗi ô "nhìn" được vùng rộng hơn. Ký hiệu "1/4, 1/8, 1/16, 1/32" nghiĩa là đặc trưng nhỏ hơn ảnh gốc 4–32 lần mỗi chiều.

**Hai biến thể tích chập dùng trong đề tài:**

- **1×1:** mỗi vị trí trộn các kênh với nhau, không nhìn hàng xóm (như một lớp ANN áp dụng tại từng pixel).
- **Depthwise 3×3:** mỗi kênh có bộ lọc riêng, không trộn kênh; chỉ cần C×9 tham số thay vì C×C×9.

**BatchNorm (BN):** chuẩn hóa giá trị mỗi kênh về trung bình 0, phương sai 1 (theo lô ảnh khi huấn luyện), rồi nhân γ cộng β học được; giúp huấn luyện ổn định. Khi chạy, BN gộp được vào tích chập nên không tốn thêm.

```latex
\mathrm{BN}(x) = \gamma \, \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
```

**ResNet và đường tắt (residual).** Mạng sâu khó huấn luyện; ResNet cộng đầu vào vào đầu ra của mỗi khối: y = x + F(x). Khối chỉ cần học phần "điều chỉnh" F(x). **ResNet-18** (18 lớp) là mạng trích đặc trưng (backbone) của eWaSR, đã được huấn luyện sẵn trên ImageNet (1,2 triệu ảnh) nên chỉ cần tinh chỉnh cho mặt nước.

**Từ phân loại đến phân đoạn.** CNN phân loại cho một vector điểm cho cả ảnh. Mạng phân đoạn cho **một vector 3 điểm (logits) tại mỗi pixel**, theo sơ đồ *encoder–decoder*: encoder (ResNet) thu nhỏ ảnh để hiểu nội dung, decoder phóng to lại để đặt nhãn đúng chỗ. Softmax đổi logits z thành xác suất, argmax chọn lớp:

```latex
p_k = \frac{e^{z_k}}{\sum_{j} e^{z_j}}, \qquad \hat{y} = \arg\max_k \; p_k, \quad k \in \{\text{vật cản},\ \text{nước},\ \text{trời}\}
```

Trong đề tài, mạng trả logits ở kích thước 1/4 ảnh (96×128 cho ảnh 384×512); việc phóng to (nội suy song tuyến) và argmax làm trên CPU của Pi để giảm tải cho chip.

## 3. Token, attention và MetaFormer

CNN chỉ nhìn vùng nhỏ quanh mỗi pixel. Nhưng để biết một đốm sáng là phao hay chỉ là bóng phản chiếu, mô hình cần **ngữ cảnh cả ảnh**. Các khối kiểu Transformer giải quyết việc này.

**Token.** Cắt đặc trưng thành lưới ô; mỗi ô là một *token* — một vector mô tả vùng đó. Trong eWaSR, lưới là 6×8 = 48 token, mỗi token 960 số, đại diện một vùng 64×64 pixel. (Token ở đây khác token chữ trong mô hình ngôn ngữ; chỉ mượn tên.)

**Attention.** Mỗi token "hỏi" mọi token khác xem nên lấy thông tin từ đâu (Q = câu hỏi, K = nhãn, V = nội dung, d = số chiều). Chi phí tăng theo bình phương số token, nên chỉ rẻ khi lưới nhỏ:

```latex
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\Big(\frac{QK^{\top}}{\sqrt{d}}\Big)\,V
```

**MetaFormer** (Yu và cộng sự, 2022) nhận ra sức mạnh của Transformer nằm ở *cấu trúc khối* hơn là ở attention, nên có thể thay attention bằng phép rẻ hơn (*token mixer*). Mỗi khối gồm hai bước, mỗi bước có đường tắt:

```latex
x \leftarrow x + \gamma_1 \odot \mathrm{Mixer}(\mathrm{BN}(x)) \\
x \leftarrow x + \gamma_2 \odot \mathrm{MLP}(\mathrm{BN}(x))
```

| Thành phần | Làm gì | Ví dụ trực quan |
| --- | --- | --- |
| Token mixer | trao đổi thông tin **giữa các vị trí** | thấy cả vùng dưới là nước thì làm mờ đốm sáng giữa nước |
| MLP | biến đổi thông tin **trong từng token** (960 → 3840 → 960 kênh) | kết hợp "tối" + "cạnh đứng" + "trên mép nước" thành "thân thuyền" |
| γ₁, γ₂ (layer scale) | 960 hệ số học được, quyết định mỗi nhánh đóng góp bao nhiêu | γ₂ ≈ 0 thì nhánh MLP coi như tắt |

Dấu ⊙ là **nhân từng phần tử**: \[2, 3, 4\] ⊙ \[0,5; 1; 0\] = \[1, 3, 0\]. MLP trong từng token là hai tích chập 1×1 với một hàm kích hoạt ở giữa:

```latex
\mathrm{MLP}(x) = W_2 \,\mathrm{ReLU}(W_1 x + b_1) + b_2, \quad W_1 \in \mathbb{R}^{3840\times 960},\ W_2 \in \mathbb{R}^{960\times 3840}
```

Mỗi MLP có khoảng 7,4 triệu tham số. Đây là con số then chốt của đề tài (phần 6).

## 4. Kiến trúc eWaSR và eWaSR-Lite từng khối

eWaSR (Teršek và cộng sự, 2023) là bản nhẹ của WaSR: thay ResNet-101 bằng ResNet-18 và dùng bộ giải mã kiểu TopFormer. Đầu vào là ảnh RGB 384×512; dưới đây là đường đi của dữ liệu và kích thước ở từng bước (kênh × cao × rộng).

1. **Chuẩn hóa ảnh** theo ImageNet (trừ trung bình, chia độ lệch của từng màu). Trên Hailo bước này chạy ngay trên chip.
2. **ResNet-18 (encoder)** cho 4 mức đặc trưng: 64×96×128 (1/4), 128×48×64 (1/8), 256×24×32 (1/16), 512×12×16 (1/32). Mức nông giữ chi tiết, mức sâu hiểu nội dung.
3. **Pyramid pooling (PPA):** lấy trung bình cả 4 mức về cùng lưới 6×8 rồi nối kênh → **48 token × 960 kênh** (64 + 128 + 256 + 512 = 960).
4. **Feature mixer: 6 khối MetaFormer** trên 48 token, chuỗi mixer C C C C S S. Đây là phần "hiểu toàn cảnh"; chỉ có 48 token nên rất rẻ về phép tính.
5. **Enricher:** 2 khối MetaFormer (S S) trên đặc trưng mức 1/8 để làm giàu chi tiết trung bình.
6. **4 khối SIM** (semantic injection module): phóng lưới token lên đúng kích thước từng mức và trộn vào đặc trưng chi tiết, để mỗi pixel vừa có chi tiết vừa "biết" toàn cảnh. 4 nhánh được phóng về 1/4 và cộng lại.
7. **Đầu phân đoạn:** tích chập 1×1 → BN → ReLU → 1×1 → **logits 3×96×128**.
8. **Trên CPU:** phóng logits lên kích thước ảnh, argmax → mask 3 lớp.

**Ba loại token mixer**, đều có dạng "cổng × đầu vào": y = A(x) ⊙ x, trong đó A(x) nằm trong khoảng 0–1 (σ là hàm sigmoid).

```latex
\text{C (theo kênh):}\quad A_C(x) = \sigma\big(\mathrm{BN}(W \cdot \mathrm{GAP}(x))\big) \in \mathbb{R}^{C\times 1\times 1}
```

```latex
\text{S (theo vị trí, gốc):}\quad A_S(x) = \sigma\big(k_{3\times3} * [\,\mathrm{mean}_c\, x;\ \max_c\, x\,]\big) \in \mathbb{R}^{1\times H\times W}
```

```latex
\text{D (theo vị trí, đề tài):}\quad A_D(x) = \sigma\Big(\sum_c w_c\, \mathrm{BN}(k_c * x_c) + b\Big) \in \mathbb{R}^{1\times H\times W}
```

- **C** chọn *kênh nào* quan trọng (GAP = lấy trung bình cả ảnh cho mỗi kênh); biết "cái gì" nhưng không biết "ở đâu".
- **S** chọn *vị trí nào* quan trọng bằng trung bình và giá trị lớn nhất qua mọi kênh. Phép "lớn nhất qua kênh" (ReduceMax) hay bị bộ tăng tốc hỗ trợ kém.
- **D** (khối của đề tài) làm cùng việc với S nhưng chỉ bằng tích chập: lọc depthwise 3×3 từng kênh, rồi gộp các kênh bằng trọng số học được w\_c. Nếu w\_c = 1/C, D chính là nhánh "trung bình" của S. Chỉ thêm khoảng 11 nghìn tham số.

**Hai thay đổi của eWaSR-Lite so với eWaSR:** (1) bỏ MLP ở khối 1–5 của feature mixer, chỉ giữ MLP ở khối 0; (2) đổi mixer S thành D (chuỗi C C C C D D, enricher D D). Kết quả: 60,3 → 23,4 triệu tham số (−61%), 12,0 → 10,2 tỷ phép nhân–cộng (−15%).

Ngoài ra, mọi phép phóng to/thu nhỏ trong mạng dùng hệ số nguyên cố định để đồ thị có kích thước tĩnh, vì trình biên dịch của Hailo yêu cầu điều đó. Code: `wars/models/ewasr.py`, `wars/models/layers.py`.

Sơ đồ kiến trúc (hình dùng trong bài báo) ở ngay dưới:

&#91;image: Sơ đồ eWaSR-Lite trên Raspberry Pi 5 + Hailo-8L: ResNet-18, pyramid pooling, 6 khối feature mixer (chỉ khối 0 có MLP), enricher D D, 4 khối SIM, đầu phân đoạn; phóng to và argmax trên CPU. Ô vàng = thay đổi so với eWaSR, ô nét đứt = MLP đã bỏ.\]

## 5. Hàm mất mát và cách huấn luyện

Huấn luyện là lặp lại: đưa lô ảnh vào → tính **hàm mất mát** đo độ sai so với nhãn → tính đạo hàm (lan truyền ngược) → chỉnh trọng số một chút theo hướng giảm mất mát. Đề tài giữ nguyên công thức của WaSR/eWaSR.

**Tổng mất mát** = focal loss + 0,01 × separation loss:

```latex
\mathcal{L} = \mathcal{L}_{\mathrm{focal}} + \lambda\, \mathcal{L}_{\mathrm{sep}}, \qquad \lambda = 0{,}01
```

**Focal loss** (Lin và cộng sự, 2017). Cross-entropy thường là −log p\_t (p\_t = xác suất mô hình gán cho lớp đúng). Vì ảnh chủ yếu là nước và trời dễ đoán, focal loss nhân thêm (1 − p\_t)^γ để **giảm trọng số pixel đã đoán dễ** và tập trung vào pixel khó (vật nhỏ, mép nước):

```latex
\mathcal{L}_{\mathrm{focal}} = -\frac{1}{N}\sum_{\text{pixel}} (1-p_t)^{\gamma}\, \log p_t, \qquad \gamma = 2
```

Ví dụ: pixel đoán đúng với p\_t = 0,9 chỉ góp (0,1)² = 1% so với cross-entropy thường; pixel khó với p\_t = 0,3 góp 49%. Pixel có nhãn "không xác định" trong MaSTr1325 bị bỏ qua.

**Separation loss** (đặc trưng của WaSR), áp lên đặc trưng mức 1/16 f: kéo đặc trưng của các pixel nước lại gần nhau (phương sai σ²\_w nhỏ) và đẩy đặc trưng vật cản ra xa trung bình của nước μ\_w (O = tập pixel vật cản, N\_o = số pixel đó):

```latex
\mathcal{L}_{\mathrm{sep}} = \mathrm{mean}_c\; \frac{N_o\, \sigma^2_{w,c}}{\sum_{i\in O} (f_{i,c} - \mu_{w,c})^2 + \varepsilon}
```

Ý nghĩa: mô hình học một "kiểu nước" gọn gàng, mọi thứ lệch khỏi nó đều nghi là vật cản — giúp tìm vật lạ.

**Bộ tối ưu RMSprop** (momentum 0,9): chia bước cập nhật cho căn của trung bình bình phương đạo hàm v, nên tham số nào có đạo hàm lớn thì bước nhỏ lại:

```latex
v \leftarrow 0{,}9\, v + 0{,}1\, g^2, \qquad \theta \leftarrow \theta - \eta\, \frac{g}{\sqrt{v} + \epsilon}
```

- **Tốc độ học η theo nhóm:** encoder 10⁻⁶ (đã học sẵn trên ImageNet, chỉ tinh chỉnh nhẹ), trọng số decoder 10⁻⁵ (×10), bias và γ của decoder 2×10⁻⁵ (×20). Weight decay 10⁻⁶.
- **Giảm dần theo epoch** (poly): η\_e = η\_0 (1 − e/E)^0,9.
- **Tăng cường dữ liệu:** lật ngang, dịch/xoay/phóng nhẹ, đổi màu, thêm nhiễu — để mô hình không học thuộc.
- **Công thức của đề tài:** 100 epoch, lô 4 ảnh, tính toán nửa độ chính xác (AMP) cho nhanh trên GPU T4 của Kaggle; giữ checkpoint có mIoU cao nhất trên tập kiểm định. Bài eWaSR gốc dùng lô 16, tối đa 200 epoch, dừng sớm khi val loss không giảm 20 epoch; đề tài đã thử lại đúng công thức này (thí nghiệm T03) và không thấy tốt hơn.
- **Khởi tạo:** encoder từ ResNet-18 ImageNet; decoder ngẫu nhiên. Mọi biến thể dùng cùng công thức để so sánh công bằng; E1 và E7 huấn luyện 3 lần (seed 0, 1, 2) để đo độ dao động giữa các lần.

## 6. Đóng góp của đề tài và lý do chọn hướng

**Vì sao bắt đầu từ eWaSR:** nó là mạng phân đoạn mặt nước nhẹ nhất đã được kiểm chứng trên benchmark chuẩn (MODS), có code và trọng số công khai, được thiết kế cho thiết bị nhúng (OAK-D, 5,5 ảnh/giây). Câu hỏi còn bỏ ngỏ: nó chạy thế nào trên chip Hailo-8L của Raspberry Pi 5, và lượng tử hóa INT8 có làm hỏng nó không.

**Phát hiện 1: tốc độ do số "context" quyết định, không phải do số phép tính.** Chip Hailo-8L có bộ nhớ trên chip giới hạn. Nếu trọng số không vừa, trình biên dịch cắt mạng thành nhiều phần (context) và nạp lần lượt cho mỗi ảnh; mỗi lần nạp tốn thời gian. eWaSR tự huấn luyện cần **8 context** (17,5 ảnh/giây trên chip). 6 MLP chỉ chiếm 15% phép tính nhưng chiếm 44 trong 60 triệu tham số — chính chúng làm mạng không vừa chip.

**Phát hiện 2: trong trọng số công bố của eWaSR, 5/6 MLP đã "chết".** Hệ số γ₂ của khối 1–5 chỉ còn khoảng 3,6×10⁻⁴⁰ (bằng 0 về thực tế), nên đầu ra của chúng bị nhân với 0. Kiểm chứng: bỏ hẳn 5 MLP rồi nạp trọng số công bố thì kết quả giống hệt (sai số 0; sau INT8 còn trùng từng bit trên 8.175 ảnh MODS). Nhưng khi **tự huấn luyện lại** (bắt buộc khi cần thích nghi với sông Việt Nam), các MLP **không chết** (γ₂ ≈ 10⁻²) — kể cả khi dùng đúng công thức của bài gốc. Vậy tốc độ của trọng số công bố là do "may mắn" của một lần huấn luyện không tái hiện được.

**Đóng góp 1 — eWaSR-Lite:** bỏ MLP khối 1–5 *bằng thiết kế* (cộng khối D thay S). Kết quả trên Pi 5 + Hailo-8L:

|  | eWaSR (tự huấn luyện) | **eWaSR-Lite** |
| --- | --- | --- |
| Tham số | 60,3 M | **23,4 M** |
| Context trên chip | 7–8 | **4** |
| Ảnh/giây trên chip | 17,5–18,8 | **29,7** |
| Ảnh/giây cả hệ thống (ảnh MODS) | 14,6–15,8 | **22,7** |
| F1 trên MODS (3 lần huấn luyện) | 91,8 ± 0,7 | 92,1 ± 0,3 |

**Đóng góp 2 — độ bền khi lượng tử INT8:** với 3 bộ ảnh hiệu chỉnh khác nhau, F1 vùng nguy hiểm của eWaSR dao động 37–86% (có lúc sập, báo vật cản giả sát mũi thuyền), còn eWaSR-Lite ổn định 85,1–85,7%. Kiểm tra bằng độ trùng pixel với bản FP32 (97%) **không** phát hiện được lỗi này.

**Đóng góp 3 — cảnh sông (LaRS):** huấn luyện lại trên LaRS giảm tỉ lệ nước sông bị báo nhầm là vật cản từ 19% xuống 1,6%; khi đó eWaSR lại cần 8 context (14,7 ảnh/giây) còn eWaSR-Lite vẫn 4 context (29,1 ảnh/giây).

**Vì sao không dùng thẳng trọng số công bố?** Chúng nhanh và chính xác hơn ở vùng nguy hiểm (90,3 so với khoảng 85), nhưng chỉ dùng được cho biển Slovenia. Mọi việc thích nghi với môi trường mới đều cần huấn luyện lại, và khi đó chỉ eWaSR-Lite giữ được tốc độ và độ bền. Khoảng cách 5 điểm vùng nguy hiểm đến từ một chi tiết huấn luyện không được công bố, ảnh hưởng như nhau lên cả eWaSR và eWaSR-Lite.

## 7. Lượng tử hóa INT8 và chip Hailo-8L

**Vì sao cần lượng tử hóa.** Mô hình huấn luyện dùng số thực 32 bit (FP32). Chip Hailo-8L (13 TOPS) chỉ tính bằng số nguyên 8 bit (INT8, từ −128 đến 127, hoặc 0–255): nhỏ hơn 4 lần, nhanh và ít điện hơn nhiều. Phải đổi mỗi giá trị x thành số nguyên q bằng một **thang đo s** và **điểm 0 z**:

```latex
q = \mathrm{clip}\big(\mathrm{round}(x / s) + z,\ 0,\ 255\big), \qquad \hat{x} = s\,(q - z), \qquad s = \frac{x_{\max} - x_{\min}}{255}
```

Sai số lượng tử tối đa khoảng s/2. **Khoảng \[x\_min, x\_max\] càng rộng thì s càng lớn, mọi giá trị càng thô.** Ví dụ: nếu giá trị thật chỉ nằm trong \[0; 1\] nhưng khoảng bị đặt là \[−50; 196\], thì cả vùng \[0; 1\] chỉ còn khoảng 1 mức số nguyên — thông tin mất gần hết.

**Lượng tử sau huấn luyện (PTQ) và ảnh hiệu chỉnh.** Không huấn luyện lại; chỉ chạy mô hình FP32 trên một ít ảnh mẫu (**64 ảnh calib** từ MaSTr1325) để đo x\_min, x\_max của từng lớp. Chọn bộ ảnh khác thì khoảng đo khác — đây là chỗ eWaSR "sập" tùy bộ ảnh.

**Cross-layer equalization:** kỹ thuật của trình biên dịch, chia lại hệ số giữa hai lớp liền nhau để trọng số dễ lượng tử hơn. Với MLP "gần chết" (trọng số rất nhỏ), nó làm khoảng lượng tử phình tới 22,6 lần. Giao thức của đề tài vì vậy **tắt equalization**.

**Các bước biên dịch với Hailo Dataflow Compiler (DFC 3.34):**

1. **Xuất ONNX** từ PyTorch (định dạng mô hình chung, kích thước tĩnh 384×512).
2. **Parse** ONNX → file HAR (mô hình ở dạng Hailo hiểu được), thêm bước chuẩn hóa ảnh vào đầu mạng.
3. **Optimize** = lượng tử INT8 với 64 ảnh calib, tắt equalization → HAR đã lượng tử (5–15 phút).
4. **Compile** → file **HEF** chạy trên chip, mức tối ưu `max` (1–4 giờ). Trình biên dịch quyết định chia mạng thành bao nhiêu context.
5. **Giả lập INT8 trên laptop** (emulator, trùng với chip thật khoảng 99,6%) để kiểm tra trước khi lên Pi.
6. **Chạy trên Pi** bằng HailoRT: chip trả logits 1/4; CPU đọc ảnh, phóng to, tìm mép nước và vật cản song song trong nhiều luồng.

**Vì sao bỏ MLP giúp cả hai:** ít tham số → vừa chip hơn → ít context → nhanh; và không còn nhánh "gần chết" có khoảng giá trị bất thường → INT8 ổn định. Code: `hailo/compile.py`, `hailo/infer_emulator.py`, `pi/run.py`.

## 8. Dữ liệu

| Bộ dữ liệu | Nội dung | Dùng để |
| --- | --- | --- |
| [MaSTr1325](https://www.vicos.si/resources/mastr1325/) | 1.325 ảnh biển Slovenia, nhãn từng pixel (nước / trời / vật cản / không xác định) | huấn luyện (1.299 ảnh) và kiểm định (26 ảnh) |
| [MODS](https://github.com/bborja/mods_evaluation) | 94 đoạn video biển, 8.175 khung có nhãn: hộp bao vật cản + đường mép nước | **đánh giá chính** (benchmark chuẩn của WaSR/eWaSR) |
| [LaRS](https://lojzezust.github.io/lars-dataset/) | hồ, sông, biển; 2.605 ảnh train, 198 ảnh val; nhãn từng pixel và từng vật (thuyền, phao, người bơi, động vật…) | thử cảnh sông và huấn luyện lại |
| USV-VN (tự thu) | 751 khung sông đô thị Việt Nam, một can nhựa nổi | thử nghiệm ban đầu; đã bỏ khỏi bài báo (lỗi không gian màu, chỉ một loại vật) |

Quy tắc quan trọng: **không bao giờ đánh giá trên ảnh đã dùng để huấn luyện hoặc chọn mô hình.** MODS không dùng khi huấn luyện, nên số trên MODS là khách quan. Riêng mô hình huấn luyện trên LaRS được chọn checkpoint trên LaRS val, nên số đó hơi lạc quan (bài báo có ghi rõ). Với video, các khung liên tiếp gần giống hệt nhau, nên phải chia train/test theo thời gian chứ không chia ngẫu nhiên.

## 9. Đánh giá: MODS, LaRS, tốc độ

**MODS đánh giá như thế nào.** Mô hình xuất mask 3 lớp cho từng khung; **toolkit chính thức** của MODS so với nhãn:

1. **Tìm thấy (TP):** một vật cản trong nhãn được tính là tìm thấy nếu ≥ 50% diện tích hộp của nó bị tô là vật cản (tiêu chí **độ phủ**, không dùng IoU vì vật cản hay dính liền bờ).
2. **Bỏ sót (FN):** vật cản có trong nhãn nhưng bị phủ dưới 50%.
3. **Báo sai (FP):** một vùng bị tô vật cản nằm trên mặt nước (dưới đường mép nước nhãn), không trùng vật thật nào, diện tích ≥ 25 pixel.
4. **Vùng nguy hiểm:** chỉ xét vật cản trong bán kính 15 m quanh thuyền (tính từ thông số camera và IMU có sẵn trong MODS). Đây là **chỉ số chính**, vì vật cản gần mới phải né.
5. **Mép nước:** sai số trung bình bình phương (RMSE, pixel) giữa mép nước dự đoán và mép nước nhãn.

```latex
\mathrm{Precision} = \frac{TP}{TP + FP}, \qquad \mathrm{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2\, TP}{2\, TP + FP + FN}
```

Precision thấp = báo động giả nhiều (thuyền phanh vô cớ); recall thấp = bỏ sót vật cản (nguy hiểm). F1 cân bằng hai thứ. Toolkit còn tách recall theo kích thước vật (rất nhỏ → rất lớn).

**Cách dùng trong repo:** `tools/predict.py --mods` ghi mask màu theo đúng định dạng MODS; `tools/eval_mods.py` tự tải toolkit, vá lỗi tương thích NumPy 2, chạy chấm và ghi kết quả JSON (khoảng 25 phút cho 8.175 khung).

**LaRS (đánh giá nội bộ, `tools/eval_lars.py`):** IoU từng lớp và trung bình (mIoU), recall từng vật (cùng tiêu chí phủ 50%), tỉ lệ pixel nước bị báo nhầm là vật cản, số vùng báo sai mỗi ảnh; tách cảnh sông/hồ và biển.

```latex
\mathrm{IoU}_k = \frac{|\,\text{dự đoán}_k \cap \text{nhãn}_k\,|}{|\,\text{dự đoán}_k \cup \text{nhãn}_k\,|}, \qquad \mathrm{mIoU} = \frac{1}{3}\sum_{k} \mathrm{IoU}_k
```

**Tốc độ (đo trên Pi):** (1) **trên chip** bằng `hailortcli benchmark`: chỉ tính chip, kèm độ trễ phần cứng và số context; (2) **đầu-cuối** bằng `pi/run.py`: từ đọc ảnh đến danh sách vật cản, 1 lượt làm nóng + 3 lượt đo, lấy trung vị, trên 303 ảnh MODS 1278×958. Hai con số khác nhau (29,7 so với 22,7 ảnh/giây) vì CPU cần thời gian đọc, thu nhỏ và hậu xử lý ảnh lớn.

**So INT8 với FP32:** chấm cả hai bản bằng MODS, với nhiều bộ ảnh calib. Không chỉ so độ trùng pixel, vì độ trùng 97% vẫn có thể ứng với vùng nguy hiểm sập từ 86% xuống 37%.

## 10. Pipeline huấn luyện và thực nghiệm

Toàn bộ luồng: **huấn luyện (Kaggle, GPU) → xuất ONNX (laptop) → lượng tử và biên dịch HEF (laptop, Hailo DFC) → chạy trên Pi → chấm điểm (laptop)**. Mọi lệnh chi tiết có trong `docs/HUONG_DAN_CHAY.md` của repo; dưới đây là khung chính.

1. **Chuẩn bị môi trường trên laptop:** `source .venv/bin/activate` rồi `python tools/smoke_test.py` (khoảng 1 phút, thử cả chuỗi trên dữ liệu giả). Smoke test phải báo PASS trước mọi lần huấn luyện.
2. **Khai báo thí nghiệm** trong `configs/kaggle_run.yaml`, mỗi run một mục: tên, cấu hình, các tham số ghi đè. Ví dụ huấn luyện eWaSR-Lite với seed 3: `set: ["model.name=ewasr_h_lite", "model.init_weights=null", "train.seed=3"]`.
3. **Đẩy code lên GitHub** (nhánh `main`), rồi trên Kaggle mở notebook `wars-train` → kiểm tra Input (MaSTr1325, LaRS…) → **Save Version → Save & Run All**. Hai GPU T4 chạy song song hai run; mỗi run 100 epoch mất khoảng 1–4 giờ.
4. **Tải kết quả** (tab Output → Download): mỗi run có `best.pth`, file ONNX, `metrics.csv` (loss, mIoU từng epoch), `train.log`, `run_info.json` (commit, cấu hình, GPU).
5. **Chấm FP32 trên laptop:** `python tools/predict.py --onnx <file.onnx> --mods ~/datasets/mods --out preds/mods/<tên>` rồi `python tools/eval_mods.py --pred preds/mods/<tên> --mods-root ~/datasets/mods --out-json results/mods/<tên>.json`.
6. **Lượng tử và biên dịch:** `~/hailo-dfc/.venv/bin/python hailo/compile.py ... --calib-n 64 --no-equalization --no-compile` rồi chạy lại với `--from-quantized ... --alls-extra hailo/perf_max.alls` để ra HEF.
7. **Chạy trên Pi:** chép HEF sang Pi; `hailortcli benchmark` đo tốc độ chip; `pi/run.py --mods` ghi mask INT8; chép mask về laptop và chấm bằng MODS như bước 5.
8. **Ghi lại:** `python3 tools/mods_table.py` gộp mọi kết quả vào `docs/data/mods_results.csv`; chỉ đưa vào bài những số có file nguồn.

**Nguyên tắc thiết kế thí nghiệm đã dùng:**

- **Thay đổi một yếu tố một lần.** Thiết kế 2×2: mixer S hoặc D × có hoặc bỏ MLP → 4 mô hình E1 (eWaSR), E2, E6, E7 (eWaSR-Lite), cùng công thức huấn luyện, cùng giao thức lượng tử. Nhờ đó biết hiệu quả đến từ đâu.
- **Lặp lại để đo độ dao động:** 3 seed huấn luyện cho E1 và E7, 3 bộ ảnh calib cho INT8. Chênh lệch nhỏ hơn độ dao động thì không kết luận là "tốt hơn".
- **Có mốc tham chiếu:** trọng số công bố của eWaSR, chấm lại bằng cùng toolkit.

## 11. So sánh với các mô hình khác

| Mô hình | Loại | Ưu điểm | Nhược điểm với đề tài |
| --- | --- | --- | --- |
| WaSR (2022) | phân đoạn mặt nước, ResNet-101 | chính xác | quá nặng cho thiết bị nhúng (\~11 ảnh/giây trên GPU desktop) |
| eWaSR (2023) | phân đoạn mặt nước, ResNet-18 + TopFormer | nhẹ, nhanh gấp 10 WaSR, đã kiểm chứng MODS | tự huấn luyện thì MLP sống → 8 context trên Hailo, INT8 dễ sập |
| **eWaSR-Lite** (đề tài) | eWaSR bỏ MLP thừa + khối D | 4 context, 22,7 ảnh/giây trên Pi, INT8 ổn định | không gọi tên vật; vùng nguy hiểm kém trọng số công bố \~5 điểm |
| YOLO (phát hiện vật) | hộp bao + tên lớp | rất nhanh, có sẵn cho Hailo | chỉ thấy lớp đã học, không cho mép nước |
| Mạng phân đoạn nhẹ chung (STDC, DDRNet, SegFormer-B0, YOLO26n-sem) | phân đoạn đa lớp | có sẵn trong Hailo Model Zoo, nhanh | chưa thiết kế cho mặt nước; trên LaRS, STDC kém 9–10 điểm F1 so với mạng mạnh |
| Mạng lớn (Mask2Former + DINOv2/Swin-L) | phân đoạn mạnh nhất hiện nay | vô địch MaCVi 2025 (điểm Q 83,2) | hàng trăm triệu tham số, không chạy được trên Pi |
| VLM (OWLv2, PaliGemma 2, Qwen2.5-VL) | thị giác + ngôn ngữ | gọi tên từng vật, không cần huấn luyện | chậm hơn 13–290 lần, không chạy trên Hailo-8L (phần 12) |

**ResNet có cũ không?** Cũ về năm ra đời, nhưng vẫn phù hợp với chip INT8: nó chỉ gồm tích chập 3×3, BatchNorm và ReLU, đúng loại phép tính chip chạy tốt nhất. Cả 3 đội đứng đầu hạng mục "thiết bị nhúng" của cuộc thi MaCVi 2025 đều dùng ResNet. Mạng kiểu ViT có nhiều attention thường bị chip nhúng hỗ trợ kém hơn. Hướng mở rộng hợp lý là thử backbone thuần tích chập mới hơn (MobileNetV4, RepViT) cho eWaSR-Lite.

## 12. So sánh với mô hình thị giác–ngôn ngữ (VLM)

**VLM là gì.** Một ViT biến ảnh thành hàng trăm đến hàng nghìn token, đưa vào một mô hình ngôn ngữ lớn (hàng tỷ tham số) cùng câu hỏi; mô hình sinh câu trả lời từng token, ví dụ tọa độ hộp và tên vật. OWLv2 khác một chút: ViT + bộ mã hóa văn bản, cho điểm khớp giữa từng vùng ảnh và từng tên ("a photo of a boat"), không phải sinh chữ nên nhanh hơn.

**Cách đã so sánh** (công cụ `tools/vlm_detect.py`, `tools/boxes_to_mods.py`):

1. Chạy 3 VLM trên Kaggle (GPU T4) với cùng danh sách vật: boat, ship, sailboat, kayak, buoy, person, swimmer, floating object.
2. Dữ liệu: tập con MODS (12 sequence, 1.161 khung) và LaRS val (198 ảnh).
3. Tô mọi hộp của VLM thành vùng vật cản, chấm bằng **cùng toolkit MODS** với eWaSR-Lite (tiêu chí phủ 50% nên hộp không bị thiệt so với mask).
4. Công bằng cho VLM: thử nhiều ngưỡng điểm cho OWLv2, lọc hộp hỏng cho PaliGemma/Qwen, lấy kết quả tốt nhất.
5. Đo thời gian xử lý từng ảnh; dựng video so sánh 4 ô.

**Kết quả trên MODS (tập con, %):**

| Mô hình | F1 | F1 vùng nguy hiểm | Giây/ảnh |
| --- | --- | --- | --- |
| **eWaSR-Lite** (Pi 5 + Hailo-8L) | **92,9** | **87,5** | **0,044** |
| OWLv2, ngưỡng 0,2 | 92,0 | 59,6 | 0,59 (GPU T4) |
| PaliGemma 2 | 74,6 | 67,3 | 3,0 (GPU T4) |
| Qwen2.5-VL-3B | 71,2 | 49,6 | 12,9 (GPU T4) |

**Đọc kết quả:** VLM gọi được tên từng vật (điều eWaSR-Lite không làm); OWLv2 tìm vật rất tốt và trên cảnh sông LaRS còn ít báo sai hơn eWaSR-Lite chưa huấn luyện cho sông. Nhưng sát thuyền nó khoanh nhầm vệt nắng và sóng, và mọi VLM đều chậm hơn 13–290 lần ngay trên GPU, không chạy được trên Hailo-8L. Hợp lý nhất: eWaSR-Lite lo vòng an toàn thời gian thực, VLM chạy chậm vài giây một lần để gọi tên vật hoặc gợi ý nhãn dữ liệu. Chi tiết trong tài liệu "So sánh eWaSR-Lite với mô hình thị giác–ngôn ngữ (VLM)".

## 13. Bài tập tự thực hành

Làm theo thứ tự; mỗi bài dùng code sẵn trong repo `WaRS` và hướng dẫn `docs/HUONG_DAN_CHAY.md`.

- [ ] **Chạy smoke test** (`python tools/smoke_test.py`) và đọc log: thấy đủ chuỗi huấn luyện → xuất ONNX → dự đoán → chấm.
- [ ] **Xem kích thước từng khối:** nạp `get_model("ewasr_h_lite")` trong Python, cho một ảnh giả 1×3×384×512 đi qua, in kích thước đầu ra; đếm tham số của `ewasr` và `ewasr_h_lite` (60,3 M và 23,4 M).
- [ ] **Tự kiểm chứng MLP chết:** mở `weights/ewasr_resnet18.pth`, in trung bình |γ₂| (`layer_scale_2`) của 6 khối feature mixer.
- [ ] **Dự đoán và xem mask:** `tools/predict.py --onnx <file> --images <thư mục ảnh> --out preds/thu --vis` trên vài ảnh sông tự chụp.
- [ ] **Chấm MODS trên một sequence** (`tools/eval_mods.py --sequences 35`) để làm quen với TP/FP/FN và vùng nguy hiểm.
- [ ] **Huấn luyện một run trên Kaggle**, ví dụ eWaSR-Lite seed 3, rồi so F1 với 3 seed đã có: nằm trong khoảng dao động hay không?
- [ ] **Lượng tử với bộ calib khác** (`--calib-seed 3`) và chấm bằng emulator: eWaSR-Lite có còn ổn định không?
- [ ] **Thử một ý tưởng mới:** đổi ngưỡng OWLv2 sang 0,25, hoặc thêm từ "debris" vào danh sách vật, rồi chấm lại bằng `tools/score_vlm.sh`.

**Tài liệu nên đọc thêm:** bài WaSR (IEEE Transactions on Cybernetics, 2022), eWaSR (Sensors, 2023), MODS (IEEE T-ITS), LaRS (ICCV 2023), MetaFormer (CVPR 2022), Focal loss (ICCV 2017), và bài tổng quan lượng tử hóa của Nagel và cộng sự (2021). Khi đọc, áp dụng cách đọc 3 lượt của Keshav: lượt 1 xem tiêu đề, tóm tắt, hình; lượt 2 đọc kỹ hình và bảng; lượt 3 thử tự làm lại.
