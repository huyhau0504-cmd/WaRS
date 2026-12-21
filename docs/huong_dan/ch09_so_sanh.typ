#import "lib.typ": *

= So sánh với các hướng khác

== Các mô hình phân đoạn / phát hiện khác

#figure(
  table(columns: (auto, auto, 1fr, 1fr),
    [Mô hình], [Loại], [Ưu điểm], [Nhược điểm với đề tài],
    [WaSR (2022)], [phân đoạn mặt nước, ResNet-101], [chính xác], [~11 ảnh/s trên GPU máy bàn; quá nặng cho Pi],
    [eWaSR (2023)], [phân đoạn mặt nước, ResNet-18 + TopFormer], [nhẹ, kiểm chứng trên MODS], [tự huấn luyện thì MLP sống → 8 context, INT8 dễ sập],
    hl[*eWaSR-Lite*], hl[eWaSR bỏ MLP thừa + khối D], hl[4 context, 22,7 ảnh/s trên Pi, INT8 ổn định], hl[không gọi tên vật; vẫn ResNet-18],
    [YOLOv8n / YOLO11n], [phát hiện vật thể], [rất nhanh, có sẵn trong Hailo Model Zoo], [chỉ thấy lớp đã học; không cho mép nước; cần nhãn hộp riêng],
    [STDC, DDRNet, SegFormer-B0], [phân đoạn đa lớp nhẹ], [có sẵn cho Hailo, nhanh], [chưa thiết kế cho mặt nước; trên LaRS kém mạng chuyên dụng 9–10 điểm F1],
    [Mask2Former + DINOv2/Swin-L], [phân đoạn mạnh nhất], [đứng đầu cuộc thi MaCVi 2025], [hàng trăm triệu tham số, không chạy trên Pi],
    [VLM: OWLv2, PaliGemma 2, Qwen2.5-VL], [thị giác + ngôn ngữ], [gọi tên mọi thứ, không cần huấn luyện], [chậm 13–290 lần, kém ở vùng nguy hiểm],
  ),
  caption: [Bức tranh các phương án.],
)

*ResNet có cũ không?* Cũ về năm ra đời, nhưng vẫn *phù hợp nhất với chip INT8*: chỉ gồm tích chập $3 times 3$, BN, ReLU — đúng
loại phép chip chạy tốt nhất và lượng tử ít sai. Ba đội đứng đầu hạng mục "thiết bị nhúng" của MaCVi 2025 đều dùng ResNet.
Mạng ViT nhiều softmax/LayerNorm khó lượng tử và chạy chậm trên chip nhỏ. Hướng mở rộng hợp lý là thử backbone
*tích chập* mới hơn (MobileNetV4, RepViT) cho eWaSR-Lite.

== OAK-D (eWaSR gốc) so với Pi 5 + Hailo-8L (đề tài)

#figure(
  table(columns: (auto, 1fr, 1fr),
    [], [OAK-D (Intel Myriad X)], [Raspberry Pi 5 + Hailo-8L],
    [Hiệu năng AI], [~1,4 TOPS (FP16)], [13 TOPS (INT8)],
    [Kiểu số], [FP16 — không cần lượng tử INT8], [INT8 — phải lượng tử, rủi ro sập (chương 6)],
    [eWaSR], [~5,5 ảnh/s (bài gốc)], [17,5 ảnh/s (chip, tự huấn luyện) · 28,7 (trọng số công bố)],
    [eWaSR-Lite], [—], [29,7 ảnh/s (chip) · 22,7 (đầu–cuối)],
    [Ưu điểm khác], [có camera stereo tích hợp], [máy tính đầy đủ (Linux), dễ mở rộng, cộng đồng lớn],
  ),
  caption: [Hai nền tảng nhúng.],
)

== Mô hình thị giác–ngôn ngữ (VLM): kiểm chứng ý kiến của thầy

*Ý kiến cần kiểm chứng:* "ViT của Google + mô hình ngôn ngữ lớn như Qwen chính xác hơn, phát hiện được từng vật thể mà
không ảnh hưởng nhiều tới FPS".

=== VLM hoạt động thế nào

+ *ViT* (Vision Transformer) cắt ảnh thành ô $14 times 14$ hoặc $16 times 16$ pixel, mỗi ô thành một token, chạy nhiều khối
  Transformer → hàng trăm token ảnh.
+ Token ảnh được đưa vào *mô hình ngôn ngữ* (hàng tỉ tham số) cùng câu hỏi ("phát hiện thuyền, phao, người…").
+ Mô hình *sinh câu trả lời từng token một* — ví dụ tọa độ hộp bao dạng chữ `<loc0123>` hoặc JSON. Mỗi token sinh ra là một
  lượt chạy toàn bộ mô hình ngôn ngữ → chậm.

#figure(
  table(columns: (auto, auto, 1fr),
    [Mô hình], [Thành phần], [Cách hỏi],
    [OWLv2 (Google, 2023)], [ViT + bộ mã hóa văn bản (không sinh chữ)], [so khớp từng vùng ảnh với câu "a photo of a boat"… → điểm số; nhanh nhất],
    [PaliGemma 2 3B mix-448 (Google, 2024)], [ViT SigLIP + Gemma 2B], [lệnh `detect boat ; ship ; ...` → chuỗi `<loc....>` + tên],
    [Qwen2.5-VL 3B (Alibaba, 2025)], [ViT + Qwen2.5 3B], [yêu cầu trả JSON `{"bbox_2d": [...], "label": ...}`],
  ),
  caption: [Ba VLM được so sánh (đều ≤ 3 tỉ tham số để thử như phương án "nhúng").],
)

=== Cách so sánh công bằng

+ *Cùng dữ liệu:* tập con MODS 12 sequence (cứ 8 sequence lấy 1 — `configs/mods_vlm_subset.txt`), 1 161 khung.
+ *Cùng danh sách vật:* boat, ship, sailboat, kayak, buoy, person, swimmer, floating object.
+ *Chạy VLM trên Kaggle* (GPU T4), ghi hộp + thời gian từng ảnh (`tools/vlm_detect.py` → `boxes.json`).
+ *Đổi hộp thành mask:* tô mọi hộp thành vùng "vật cản", phần còn lại là nước (`tools/boxes_to_mods.py`). Với tiêu chí
  phủ 50% của MODS, hộp bao *không bị thiệt* so với mask (hộp phủ trọn vật).
+ *Chấm bằng cùng toolkit MODS* như eWaSR-Lite. Thử nhiều ngưỡng điểm cho OWLv2; lọc hộp phủ gần cả ảnh hoặc nhãn "water"
  cho PaliGemma/Qwen (phiên bản "đã lọc").

=== Kết quả và diễn giải

Bảng ở mục 8.4. Tóm lại:
- *"Phát hiện từng vật thể":* đúng — VLM gọi được tên vật. Đây là thế mạnh thật.
- *"Chính xác hơn":* *sai* ở chỗ quan trọng nhất. F1 toàn bộ của OWLv2 (92,0) gần eWaSR-Lite (92,9), nhưng vùng nguy hiểm
  59,6 so với 87,5. PaliGemma, Qwen kém ở mọi chỉ số; Qwen hay trả hộp phủ cả ảnh hoặc gọi "water" là vật.
- *"Không ảnh hưởng nhiều tới FPS":* *sai*. OWLv2 0,59 s/ảnh, PaliGemma 3,0 s, Qwen 12,9 s trên GPU T4 (máy chủ) —
  chậm hơn eWaSR-Lite trên Pi 13–290 lần; Hailo-8L không chạy được các mô hình này (quá lớn, nhiều phép không hỗ trợ).

=== Video "thời gian thực"

`tools/make_compare_video.py --realtime` mô phỏng thuyền đang chạy: camera đưa ảnh mới mỗi 1 giây; mô hình đang bận thì
bỏ qua ảnh mới; mỗi ô luôn vẽ *kết quả mới nhất đã xong* lên ảnh hiện tại, kèm dòng "khung bao của X s trước". eWaSR-Lite
(0,045 s) luôn kịp; Qwen (12,9 s) cứ 13 giây mới cập nhật một lần — hộp bao "đứng yên" trong khi cảnh đã thay đổi.

#note(title: "Hướng kết hợp hợp lý")[Dùng eWaSR-Lite cho *an toàn thời gian thực* (tránh va chạm, mọi khung) và VLM như
*trợ lý chậm* (vài giây một lần, trên máy mạnh hơn hoặc trên bờ) để gọi tên vật, ghi nhật ký hay báo cáo. Hai việc bổ
sung cho nhau, không thay thế nhau.]

== "World model" và LLM

*World model* là mô hình học cách thế giới thay đổi theo thời gian và hành động (dự đoán khung tiếp theo, quỹ đạo vật).
LLM có "kiến thức thế giới" dạng chữ nhưng không dự đoán chính xác hình học/vật lý từng khung, và rất chậm. Với USV, phần
dự đoán chuyển động thường do *bộ theo dõi* (Kalman, SORT) đặt sau mô hình phân đoạn đảm nhận — nhẹ và kiểm chứng được.
Đây là hướng phát triển, nằm ngoài phạm vi đề tài.
