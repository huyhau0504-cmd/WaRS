#import "lib.typ": *

= Tổng quan đề tài

== Bài toán trong một câu

Một *thuyền không người lái* (USV, _unmanned surface vehicle_) chạy trên sông, hồ hay biển phải biết *chỗ nào là
mặt nước đi được* và *chỗ nào có vật cản* (thuyền khác, phao, người bơi, rác, bờ, cầu…), dựa trên ảnh từ một camera
đặt ở mũi thuyền. Đề tài xây dựng một mạng nơ-ron *phân đoạn ảnh* (gán nhãn cho từng pixel) đủ nhanh và đủ chính xác
để chạy *thời gian thực* trên phần cứng rẻ: *Raspberry Pi 5* (máy tính nhúng khoảng 80 USD) gắn *Hailo-8L* (chip
tăng tốc AI 13 TOPS, khoảng 70 USD).

#figure(
  table(columns: (auto, 1fr, 1fr),
    [Thành phần], [Vai trò], [Ghi chú],
    [Camera], [chụp ảnh phía trước thuyền], [một camera RGB, không dùng IMU hay stereo],
    [Raspberry Pi 5], [đọc ảnh, tiền/hậu xử lý, ra quyết định], [CPU ARM 4 nhân, 8 GB RAM],
    [Hailo-8L (M.2)], [chạy mạng nơ-ron ở dạng số nguyên 8 bit (INT8)], [13 TOPS; bộ nhớ trên chip hạn chế],
    [Mô hình eWaSR-Lite], [ảnh → mask 3 lớp: vật cản / nước / trời], [đóng góp chính của đề tài],
  ),
  caption: [Hệ thống phần cứng và phần mềm.],
)

== Vì sao chọn *phân đoạn* chứ không *phát hiện vật thể*?

Có hai cách để máy "nhìn" ảnh:

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr),
    [Cách], [Đầu ra], [Ưu điểm], [Nhược điểm với USV],
    [Phát hiện vật thể (YOLO, OWLv2…)], [hộp bao + tên lớp], [nhanh, gọi được tên vật],
      [chỉ thấy *những lớp đã học*; khúc gỗ, mảnh xốp, lưới… không có trong danh sách sẽ bị bỏ qua; không cho biết mép nước],
    [*Phân đoạn ngữ nghĩa*], [mỗi pixel một nhãn], [thấy *mọi* vật không phải nước/trời; cho biết vùng nước đi được và mép bờ],
      [không gọi tên vật; khó với bóng phản chiếu, sóng],
  ),
  caption: [Hai cách nhìn ảnh và hệ quả cho thuyền tự hành.],
)

Mẹo quan trọng của họ mô hình WaSR là chỉ dùng *3 lớp*: *nước*, *trời*, *vật cản*. Mọi thứ *không phải nước hay trời*
đều là vật cản. Vì thế mô hình không cần biết "đây là gì", chỉ cần biết "đây có phải nước không". Nhờ vậy nó phát
hiện được cả loại vật chưa từng thấy khi huấn luyện. Với một thuyền tự hành, câu hỏi đúng là "*có đi qua được không*",
chứ không phải "*vật đó tên là gì*".

#why[Detector chỉ trả lời câu hỏi "trong ảnh có những vật nào thuộc danh sách của tôi". Một khúc gỗ trôi không có
trong danh sách sẽ không được báo, và thuyền đâm vào nó. Mô hình phân đoạn coi khúc gỗ là "không phải nước" nên vẫn báo.]

== Luồng xử lý từ ảnh đến quyết định

#figure(
  block(width: 100%, inset: 8pt, stroke: 0.5pt + luma(170), radius: 4pt, text(9.5pt)[
    #grid(columns: 7, gutter: 4pt, align: center + horizon,
      box(fill: rgb("#e7f1fb"), inset: 6pt, radius: 3pt)[Ảnh camera\ 1278×958],
      sym.arrow.r,
      box(fill: rgb("#eef6ec"), inset: 6pt, radius: 3pt)[Pi: thu nhỏ\ 384×512, uint8],
      sym.arrow.r,
      box(fill: rgb("#fdf3c7"), inset: 6pt, radius: 3pt)[Hailo-8L: eWaSR-Lite\ INT8 → logits 3×96×128],
      sym.arrow.r,
      box(fill: rgb("#eef6ec"), inset: 6pt, radius: 3pt)[Pi: phóng to\ + argmax → mask],
    )
    #v(4pt)
    #align(center)[#sym.arrow.b]
    #align(center)[#box(fill: rgb("#fbf0e4"), inset: 6pt, radius: 3pt)[Tìm mép nước, các vùng vật cản dưới mép nước → khoảng cách/hướng → bộ lập kế hoạch đường đi (ngoài phạm vi đề tài)]]
  ]),
  caption: [Luồng xử lý một khung hình. Phần nặng nhất (mạng nơ-ron) chạy trên chip Hailo; Pi chỉ làm việc nhẹ.],
)

== Đóng góp của đề tài

+ *eWaSR-Lite (mã `ewasr_h_lite`, gọi tắt E7).* Bỏ 5 trong 6 khối MLP của bộ trộn đặc trưng (feature mixer) và thay
  khối chú ý không gian `S` bằng khối depthwise `D`. Kết quả: số tham số giảm 61% (60,3 M → 23,4 M), số "context" trên
  Hailo-8L giảm từ 8 xuống 4, nhanh hơn 59–70% trên chip, *độ chính xác trên MODS không đổi* (kiểm tra với 3 lần
  huấn luyện độc lập).
+ *Độ bền khi lượng tử hóa INT8.* eWaSR tự huấn luyện (E1) có thể "sập" tùy bộ ảnh dùng để hiệu chỉnh lượng tử
  (F1 vùng nguy hiểm dao động 37–86%), trong khi eWaSR-Lite ổn định (85,1–85,7%). Độ trùng pixel giữa bản INT8 và
  FP32 *không* phát hiện được lỗi này; phải chấm bằng benchmark.
+ *Phân tích vì sao trọng số công bố của eWaSR nhanh.* Trong trọng số công bố, 5/6 MLP đã "chết" (hệ số
  $gamma_2 approx 10^(-40)$). Khi huấn luyện lại, kể cả theo đúng công thức của tác giả, các MLP này *sống*, làm mô hình
  chậm gấp đôi và dễ hỏng khi lượng tử. Bỏ chúng *bằng thiết kế* là cách chắc chắn.
+ *Huấn luyện lại trên LaRS cho cảnh sông.* Mô hình huấn luyện trên MaSTr1325 (chỉ có biển) báo nhầm bóng phản chiếu
  và nước đục thành vật cản; huấn luyện trên LaRS giảm lỗi này từ 19% xuống 1,6% (LaRS val), từ 45% xuống 2,2%
  (ROSEBUD), mà eWaSR-Lite vẫn giữ 4 context (29,1 FPS).

== Kết quả chính (để nhớ)

#figure(
  table(columns: (1.6fr, 1fr, 1fr, 1fr),
    [Chỉ số], [eWaSR (E1)], hl[*eWaSR-Lite (E7)*], [Trọng số công bố],
    [Số tham số], [60,3 M], hl[23,4 M], [60,3 M],
    [Context trên Hailo-8L], [8], hl[4], [5],
    [FPS trên chip / độ trễ], [17,5 / 56,1 ms], hl[29,7 / 31,0 ms], [28,7 / 34,2 ms],
    [FPS đầu–cuối trên Pi (ảnh MODS)], [14,6], hl[22,7], [21,8],
    [MODS F1 (FP32, 3 seed)], [91,8 ± 0,7], hl[92,1 ± 0,3], [92,5],
    [MODS F1 vùng nguy hiểm (FP32)], [85,3 ± 0,5], hl[85,5 ± 1,1], [90,3],
    [Vùng nguy hiểm, INT8 trên Pi (3 bộ calib)], [37,3–86,0], hl[85,1–85,7], [90,3–90,4],
  ),
  caption: [Số liệu chính trên MODS và Raspberry Pi 5 + Hailo-8L.],
)

#note[Khoảng 5 điểm chênh ở "vùng nguy hiểm" giữa mô hình tự huấn luyện và trọng số công bố đến từ *công thức huấn
luyện* (ảnh hưởng E1 và E7 như nhau): nạp trọng số công bố vào kiến trúc Lite cho đúng 90,3. Điều đó chứng tỏ kiến trúc
Lite không làm mất độ chính xác.]

== Cách đọc tài liệu này

- *Người mới:* đọc lần lượt chương 2 → 9. Mỗi công thức đều có ví dụ số; các hộp *"Vì sao?"* giải thích lý do thiết kế.
- *Muốn làm lại thí nghiệm:* chương 10 (mọi lệnh, theo đúng thứ tự), chương 7 (chấm điểm).
- *Chuẩn bị bảo vệ / trả lời phản biện:* chương 1, 8, 9 và mục "Câu hỏi thường gặp" ở chương 11.

Ký hiệu dùng chung: $H, W$ là chiều cao, rộng ảnh; $C$ là số kênh; tensor viết theo thứ tự $C times H times W$
(PyTorch, không kể chiều batch). *FP32* là số thực 32 bit (khi huấn luyện, trên laptop); *INT8* là số nguyên 8 bit
(trên chip Hailo). *E1, E2, E6, E7* là mã các biến thể (xem bảng ở chương 4).
