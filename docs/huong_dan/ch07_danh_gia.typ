#import "lib.typ": *

= Đánh giá: đo thế nào cho đúng

#note(title: "Nguyên tắc vàng")[*Không bao giờ* báo kết quả trên ảnh đã dùng để huấn luyện *hoặc để chọn mô hình*
(chọn checkpoint, chọn ngưỡng). Đề tài dùng: MODS (không dùng khi huấn luyện), Tampere-WaterSeg và ROSEBUD (dữ liệu
ngoài, tải từ internet), LaRS test (nhãn ẩn). LaRS val chỉ dùng để chọn checkpoint cho bản huấn luyện trên LaRS, nên số
trên LaRS val của bản đó hơi lạc quan.]

== Các chỉ số cơ bản

#grid(columns: (1fr, 1fr), gutter: 10pt,
  [
    - *TP* (đúng dương): vật cản có thật và được phát hiện.
    - *FP* (báo sai): báo vật cản nhưng thật ra là nước.
    - *FN* (bỏ sót): vật cản có thật nhưng không phát hiện.
  ],
  [
    $ "Precision" = "TP" / ("TP" + "FP"), quad "Recall" = "TP" / ("TP" + "FN"), $
    $ F_1 = (2 "TP") / (2 "TP" + "FP" + "FN"). $
  ],
)
- *Precision cao* = ít báo động giả (thuyền không phanh vô cớ). *Recall cao* = ít bỏ sót (thuyền không đâm). $F_1$ cân bằng
  hai thứ.
- *IoU* của lớp $k$ (độ trùng vùng) và *mIoU* (trung bình 3 lớp), với $hat(M)_k$ là vùng dự đoán, $M_k$ là vùng nhãn:
  $ "IoU"_k = (|hat(M)_k inter M_k|) / (|hat(M)_k union M_k|), quad "mIoU" = 1/3 sum_k "IoU"_k. $

*Ví dụ:* 100 vật thật, mô hình phát hiện 88, báo thêm 2 vùng sai → TP 88, FN 12, FP 2 → P = 97,8%, R = 88%, F1 = 92,6%.

#why[Không dùng mIoU làm chỉ số chính vì nó bị chi phối bởi vùng lớn (nước, trời). Một mô hình bỏ sót mọi chiếc phao nhỏ
vẫn có mIoU rất cao. Benchmark hàng hải vì vậy đếm *từng vật cản*.]

== MODS: benchmark chính

*MODS* (Bovcon và cộng sự, IEEE T-ITS 2022) gồm *94 đoạn video* từ USV ở biển Slovenia, *8 175 khung có nhãn* (mỗi khung
cách nhau 10 khung gốc), với hộp bao cho từng vật cản động và đường mép nước cho vật cản tĩnh (bờ).

Toolkit chính thức (`github.com/bborja/mods_evaluation`, chạy qua `tools/eval_mods.py`) chấm như sau:
+ *Phát hiện (TP):* một vật cản có nhãn được tính là tìm thấy nếu *≥ 50% diện tích hộp* của nó bị dự đoán là vật cản
  (*tiêu chí phủ*, coverage — không dùng IoU vì vật cản thường dính liền với bờ trong mask).
+ *Bỏ sót (FN):* vật có hộp nhưng phủ dưới 50%.
+ *Báo sai (FP):* một vùng dự đoán vật cản nằm trên mặt nước (dưới mép nước nhãn), không trùng vật thật nào, diện tích
  ≥ 25 pixel.
+ *Vùng nguy hiểm:* chỉ tính vật cản trong bán kính *15 m* quanh thuyền (tính từ thông số camera và IMU có sẵn trong
  MODS). Đây là *chỉ số chính* của đề tài, vì vật ở gần mới cần tránh ngay.
+ *Mép nước:* sai số (RMSE, pixel) giữa mép nước dự đoán và mép nước nhãn — đo chất lượng phân đoạn bờ.

Định dạng mask nộp cho toolkit: ảnh màu, *đen = vật cản, đỏ = nước, xanh lá = trời* (`tools/predict.py --mods` tự ghi
đúng định dạng, `pi/run.py --mods` cũng vậy).

== LaRS val và LaRS test

- *LaRS val* (198 ảnh, chia `river_like` / `sea_like`): `tools/eval_lars.py` (giao thức nội bộ, không phải toolkit chính
  thức). Chỉ số: IoU từng lớp, recall vật cản theo loại (cùng tiêu chí phủ 50%), *% pixel nước bị báo là vật cản*, số vùng
  báo sai mỗi ảnh.
- *LaRS test* (1 203 ảnh): nhãn được giữ kín, phải nộp kết quả lên máy chấm macvi.org. Đề tài chỉ dùng ảnh để làm *video
  demo* trên dữ liệu mô hình chưa từng thấy.

== Dữ liệu ngoài: Tampere-WaterSeg và ROSEBUD

Hai bộ tải từ internet (12/2026), *không* dùng ở bất kỳ bước huấn luyện hay chọn mô hình nào:

#figure(
  table(columns: (auto, 1fr, 1fr),
    [], [Tampere-WaterSeg (Taipalmaa 2019)], [ROSEBUD (Lambert 2022)],
    [Cảnh], [hồ Pyhäjärvi, kênh Tammerkoski, bến cảng (Phần Lan), mùa đông], [sông Wabash và suối Sugar Creek (Indiana, Mỹ), mùa hè],
    [Số ảnh / kích thước], [600 / 1920×1080 (GoPro, mắt cá)], [549 / 1920×1440 (bản HD)],
    [Nhãn], [*2 lớp*: nước / không phải nước], [*7 lớp*: nước, bờ, cầu, thuyền/xe/người, cây, trời, rác],
    [Lấy ở đâu], [Fairdata Etsin (CC BY 4.0), 159 MB], [Purdue PURR (CC BY-NC 4.0), 3,5 GB],
    [Công cụ chấm], [`tools/eval_water.py`], [`tools/eval_rosebud.py`],
  ),
  caption: [Hai bộ dữ liệu kiểm tra ngoài.],
)

*Đặc điểm cần xử lý:*
- *Tampere:* camera đặt *trong thuyền*, sàn và mũi thuyền chiếm 1/3 dưới ảnh (dữ liệu huấn luyện không có cảnh nào như
  vậy). Chấm hai cách: toàn ảnh, và chỉ phía trên mũi thuyền (`--below-row 390`; mũi thuyền nằm ở hàng 397–411 trong mọi
  ảnh). Chỉ có nhãn nước nên chấm được *IoU nước, % không-phải-nước bị gọi là nước* (lỗi nguy hiểm: đâm vào bờ),
  *sai số đường bờ xa*; không chấm được VLM.
- *ROSEBUD:* gộp 7 lớp về 3 (nước → nước, trời → trời, còn lại → vật cản). Nhãn có nhiễu nén nên mỗi giá trị được gán về
  mã gần nhất. Vật cản động = vùng liền thuộc lớp *thuyền/xe/người* hoặc *rác*, ≥ 100 pixel, chạm mặt nước, và *không chạm
  đáy ảnh* (loại phao của chính thuyền chở camera — 508 vùng). Còn lại *898 vật cản*. Báo sai: vùng dự đoán vật cản nằm
  trọn trên mặt nước, không chạm vật nhãn nào.

== Tốc độ

Luôn ghi rõ đo *cái gì*, *trên máy nào*:
#figure(
  table(columns: (auto, 1fr, auto),
    [Cách đo], [Bao gồm], [Công cụ],
    [FPS chip], [chỉ thời gian chip Hailo chạy mạng], [`hailortcli benchmark`],
    [FPS đầu–cuối], [đọc ảnh + thu nhỏ + chip + phóng to + argmax + tìm vật cản], [`pi/run.py`],
    [Giây/ảnh VLM], [chỉ thời gian mô hình (không tính nạp mô hình), GPU T4 trên Kaggle], [`tools/vlm_detect.py`],
  ),
  caption: [Ba loại số đo tốc độ trong đề tài.],
)
