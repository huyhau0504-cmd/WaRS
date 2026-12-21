#import "lib.typ": *

= Kết quả và cách đọc

== MODS: độ chính xác như nhau, nhanh gần gấp đôi

#figure(
  table(columns: (auto, auto, auto, auto, auto),
    [Mô hình (FP32)], [F1], [F1 vùng nguy hiểm], [Mép nước RMSE (px)], [Context Hailo],
    [E1 eWaSR, 3 seed], [91,8 ± 0,7], [85,3 ± 0,5], [19–20], [8],
    [E2 (S→D)], [91,3], [85,5], [19], [8],
    [E6 (bỏ MLP, giữ S)], [92,3], [85,0], [20], [4],
    hl[*E7 eWaSR-Lite, 3 seed*], hl[*92,1 ± 0,3*], hl[*85,5 ± 1,1*], hl[19–21], hl[*4*],
    [E1 công thức gốc (T03)], [91,9], [83,6], [20], [—],
    [E7 công thức gốc (T03)], [91,9], [82,5], [21], [—],
    [Trọng số công bố eWaSR], [92,5], [90,3], [21], [5],
  ),
  caption: [MODS, 8 175 khung, toolkit chính thức. Số in đậm: mô hình chính.],
)

#figure(image("/paper/figs/tradeoff.png", width: 80%),
  caption: [Đánh đổi độ chính xác (F1 vùng nguy hiểm) và tốc độ trên Hailo-8L.])

*Đọc bảng:* chênh lệch giữa E1 và E7 (0,2–0,3 điểm) nhỏ hơn độ lệch chuẩn giữa các seed (0,5–1,1) → *không có khác biệt
thống kê*. Trong khi đó số context giảm một nửa. Kết luận: 5 MLP bị bỏ *không đóng góp gì* cho độ chính xác.

== INT8 trên Pi

Xem bảng ở mục 6.6: E7 ổn định 85,1–85,7 với mọi bộ calib; E1 dao động 37,3–86,0. Hình định tính:

#figure(image("/paper/figs/qual.png", width: 100%),
  caption: [Hàng trên: MODS INT8 trên Pi — eWaSR-Lite (giữa) so với eWaSR ở bộ calib bị sập (phải), nhiều vùng báo sai trên nước. Hàng dưới: cảnh sông LaRS — huấn luyện trên MaSTr1325 (giữa) so với LaRS (phải).])

== Cảnh sông: huấn luyện lại trên LaRS

=== LaRS val

#figure(
  table(columns: (auto, auto, auto),
    [Mô hình (recall / % nước bị báo vật cản / vùng báo sai mỗi ảnh)], [Sông, hồ (`river_like`)], [Biển (`sea_like`)],
    [E7 huấn luyện MaSTr1325], [96,5 / 19,2 / 5,37], [80,0 / 3,6 / 2,34],
    hl[E7 huấn luyện LaRS], hl[85,2 / *1,6* / *0,65*], hl[77,2 / *0,8* / *0,29*],
  ),
  caption: [LaRS val (198 ảnh). Lưu ý: bản LaRS chọn checkpoint trên chính tập này nên số hơi lạc quan.],
)

=== Tampere-WaterSeg (dữ liệu ngoài, Phần Lan)

#figure(
  table(columns: (auto, auto, auto, auto, auto, auto),
    [Mô hình (chấm phía trên mũi thuyền)], [IoU nước], [Precision], [Recall], [Không-nước → nước], [Đường bờ RMSE (px)],
    [eWaSR công bố], [92,8], [96,4], [96,1], [1,67%], [69],
    [E1, MaSTr1325], [86,6], [99,0], [87,3], [0,41%], [126],
    [E7, MaSTr1325], [81,9], [99,3], [82,4], [0,27%], [113],
    [E7, MaSTr1325, *INT8*], [81,6], [99,3], [82,1], [0,29%], [115],
    [E1, LaRS], [96,6], [98,5], [98,1], [0,72%], [67],
    hl[*E7, LaRS*], hl[*96,7*], hl[98,2], hl[*98,4*], hl[0,87%], hl[*49*],
    hl[E7, LaRS, *INT8*], hl[96,6], hl[98,1], hl[98,4], hl[0,91%], hl[48],
  ),
  caption: [Tampere-WaterSeg, 600 ảnh, chỉ phần ảnh trên hàng 390 (bỏ sàn thuyền).],
)

#figure(image("/results/tampere/tampere_examples.jpg", width: 100%),
  caption: [Tampere: ảnh gốc · E7 huấn luyện MaSTr1325 · E7 huấn luyện LaRS. Cả hai nhầm sàn thuyền ướt là nước (dữ liệu huấn luyện không có cảnh camera đặt trong thuyền); bản LaRS nhận mặt nước xa tốt hơn hẳn.])

*Đọc bảng:* bản MaSTr rất *thận trọng* (gần như không bao giờ gọi bờ là nước: 0,27%) nhưng bỏ sót 18% mặt nước xa — gây
báo động sai. Bản LaRS nhận đúng 98% mặt nước. INT8 gần như không đổi so với FP32 (0,1–0,3 điểm).

=== ROSEBUD (dữ liệu ngoài, sông Mỹ)

#figure(
  table(columns: (auto, auto, auto, auto, auto, auto),
    [Mô hình], [mIoU], [IoU nước], [Recall vật cản (898)], [Nước → vật cản], [Vùng báo sai / ảnh],
    [eWaSR công bố], [76,2], [70,1], [90,5%], [25,8%], [4,34],
    [E1, MaSTr1325], [65,7], [49,0], [94,5%], [50,0%], [4,72],
    [E7, MaSTr1325], [67,3], [52,3], [95,0%], [45,4%], [7,87],
    [E1, LaRS], [95,1], [95,5], [82,5%], [3,1%], [0,94],
    hl[*E7, LaRS*], hl[*95,8*], hl[*96,3*], hl[82,3%], hl[*2,2%*], hl[*0,77*],
    [E7, MaSTr1325, *INT8*], [66,3], [49,9], [95,4%], [48,0%], [6,69],
    hl[E7, LaRS, *INT8*], hl[95,7], hl[96,1], hl[82,3%], hl[2,3%], hl[0,72],
  ),
  caption: [ROSEBUD HD, 549 ảnh sông Wabash và suối Sugar Creek (Indiana).],
)

#figure(image("/results/rosebud/rosebud_examples.jpg", width: 100%),
  caption: [ROSEBUD: ảnh gốc · eWaSR công bố · E7 huấn luyện MaSTr1325 · E7 huấn luyện LaRS. Nước sông đục và bóng cây phản chiếu bị các bản MaSTr gọi là vật cản.])

#warn(title: "Recall cao chưa chắc đã tốt")[Bản MaSTr có recall 95% vì nó tô vàng *gần một nửa mặt nước* — vật nào cũng
"trúng". Thuyền dùng mô hình này sẽ phanh liên tục. Phải đọc recall *cùng với* tỉ lệ báo sai.]

*Kết luận phần dữ liệu ngoài:* (1) mô hình chỉ học trên biển trong (MaSTr1325) không dùng được trên sông; (2) huấn luyện
trên LaRS sửa được điều này; (3) eWaSR-Lite ngang hoặc nhỉnh hơn eWaSR trên cả hai bộ dữ liệu chưa từng thấy, trong khi
nhẹ hơn 61% và nhanh gấp 1,7–2 lần; (4) INT8 trên Hailo giữ nguyên chất lượng với eWaSR-Lite.

== So với mô hình thị giác–ngôn ngữ (VLM)

#figure(
  table(columns: (auto, auto, auto, auto, auto),
    [Mô hình], [F1], [F1 vùng nguy hiểm], [Thời gian / ảnh], [Chạy trên Hailo-8L?],
    hl[*eWaSR-Lite INT8* (Pi 5 + Hailo-8L)], hl[*92,9* (P 98,3, R 88,2)], hl[*87,5*], hl[*0,044 s*], hl[có],
    [OWLv2, ngưỡng 0,2 (Google)], [92,0 (P 89,8, R 94,3)], [59,6], [0,59 s (GPU T4)], [không],
    [OWLv2, ngưỡng 0,3], [81,8], [76,6], [0,59 s], [không],
    [PaliGemma 2 3B (Google ViT + Gemma)], [74,6], [67,3], [3,0 s], [không],
    [Qwen2.5-VL 3B], [71,2], [49,6], [12,9 s], [không],
  ),
  caption: [Tập con MODS: 12 sequence, 1 161 khung, 8 183 vật cản; chấm bằng cùng toolkit MODS (hộp của VLM được tô thành mask vật cản).],
)

*Đọc bảng:* VLM *gọi được tên* vật (thuyền, phao, người) — eWaSR-Lite không làm được. Nhưng ở *vùng nguy hiểm* VLM kém xa
(OWLv2 59,6 so với 87,5) vì hộp bao vật gần thuyền thường lệch/thiếu, và VLM *chậm hơn 13–290 lần* ngay cả trên GPU máy
chủ; không cái nào chạy được trên Hailo-8L. Với tốc độ thuyền 2 m/s, Qwen mất 12,9 s là thuyền đã đi 26 m — vượt quá vùng
nguy hiểm 15 m. Chi tiết cách so sánh ở chương 9.
