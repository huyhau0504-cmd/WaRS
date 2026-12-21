#import "lib.typ": *

= Phụ lục

== Câu hỏi thường gặp (chuẩn bị bảo vệ và phản biện)

*Sao không dùng thẳng trọng số eWaSR đã công bố — nó vừa nhanh vừa chính xác hơn?*\
Nó nhanh (5 context) chỉ vì 5 MLP tình cờ đã chết trong lần huấn luyện gốc. Mọi ứng dụng mới (sông Việt Nam, LaRS…) đều
phải huấn luyện lại, và khi huấn luyện lại — kể cả đúng công thức của tác giả — MLP sống lại: 8 context, INT8 dễ sập.
eWaSR-Lite bỏ MLP *bằng thiết kế*, nên nhanh và ổn định *với mọi lần huấn luyện*. Nạp trọng số công bố vào kiến trúc Lite
cho đúng độ chính xác cũ (90,3), chứng tỏ kiến trúc Lite không mất gì.

*Khoảng 5 điểm vùng nguy hiểm thấp hơn trọng số công bố là do đâu?*\
Do *công thức huấn luyện* (tác giả có thể dùng chi tiết không công bố), ảnh hưởng E1 và E7 như nhau. Không phải do kiến trúc.

*Bỏ 61% tham số mà độ chính xác không đổi — có đáng tin?*\
Có 3 seed cho mỗi mô hình; chênh lệch nhỏ hơn độ lệch chuẩn. Kiểm tra trên 3 bộ dữ liệu ngoài (LaRS, Tampere, ROSEBUD):
E7 ngang hoặc nhỉnh hơn E1.

*Vì sao độ trùng pixel INT8–FP32 97% mà kết quả lại sập?*\
Sai lệch dồn vào các vùng nhỏ nhưng quan trọng (vật cản gần, mép nước). 3% pixel sai ở đúng chỗ đó làm F1 vùng nguy hiểm
từ 86 xuống 37. Bài học: luôn chấm INT8 bằng benchmark.

*Sao không dùng YOLO / VLM?*\
YOLO chỉ thấy lớp đã học, không cho mép nước. VLM gọi tên vật tốt nhưng chậm 13–290 lần, kém ở vùng nguy hiểm, không chạy
trên Hailo-8L (chương 9). Hai hướng này bổ sung, không thay thế phân đoạn.

*Kết quả trên sông Việt Nam?*\
Phạm vi bài báo đã chốt chỉ dùng benchmark công khai (MODS). Dữ liệu sông Việt Nam tự thu (USV-VN) quá ít và chỉ một loại
vật, nên để làm hướng phát triển. Thay vào đó, các bộ dữ liệu sông công khai (LaRS, ROSEBUD, Tampere) cho thấy cần huấn
luyện lại trên dữ liệu có cảnh sông — và eWaSR-Lite làm được việc đó mà giữ nguyên tốc độ.

*Công suất tiêu thụ?*\
Không có thiết bị đo nên không báo cáo; Hailo-8L định mức vài watt. Để ở hướng phát triển.

== Thuật ngữ

#figure(
  table(columns: (auto, 1fr),
    [Thuật ngữ], [Nghĩa],
    [USV], [thuyền không người lái (unmanned surface vehicle)],
    [Phân đoạn ngữ nghĩa], [gán nhãn lớp cho từng pixel],
    [Backbone / encoder], [mạng trích đặc trưng (ở đây ResNet-18)],
    [Decoder], [phần phóng đặc trưng và gán nhãn],
    [Logits], [điểm thô trước softmax],
    [Token], [vector đặc trưng của một ô lưới (eWaSR: 48 token × 960 kênh)],
    [Token mixer (C, S, D)], [khối trộn thông tin giữa vị trí/kênh trong MetaFormer],
    [MLP], [mạng 2 lớp áp dụng tại từng token (960→3840→960)],
    [Layer scale $gamma$], [hệ số nhân từng kênh vào một nhánh; $gamma approx 0$ = nhánh tắt],
    [FP32 / INT8], [số thực 32 bit / số nguyên 8 bit],
    [PTQ, calibration], [lượng tử sau huấn luyện, dùng vài ảnh mẫu để ước lượng khoảng giá trị],
    [Equalization], [cân bằng thang đo giữa các lớp trước khi lượng tử (tắt trong đề tài)],
    [HAR / HEF], [mô hình dạng Hailo trước biên dịch / file chạy trên chip],
    [Context], [một đoạn mạng vừa bộ nhớ chip; nhiều context = chậm hơn],
    [DFC / HailoRT], [trình biên dịch Hailo (laptop) / thư viện chạy (Pi)],
    [TP, FP, FN], [phát hiện đúng / báo sai / bỏ sót],
    [Coverage 50%], [vật được tính là phát hiện khi ≥ 50% diện tích bị dự đoán là vật cản],
    [Vùng nguy hiểm], [bán kính 15 m quanh thuyền (MODS)],
    [mIoU], [trung bình độ trùng vùng của 3 lớp],
    [VLM], [mô hình thị giác–ngôn ngữ (OWLv2, PaliGemma, Qwen-VL)],
    [Seed], [số khởi tạo ngẫu nhiên; nhiều seed để đo độ ổn định],
  ),
  caption: [Bảng thuật ngữ.],
)

== Bài tập tự thực hành

+ Chạy `python tools/smoke_test.py`, đọc log: thấy đủ chuỗi huấn luyện → xuất ONNX → dự đoán → chấm.
+ Gõ lại bài tập `TinySeg` (mục 10.3); đổi stride, số kênh, xem độ chính xác thay đổi.
+ Đếm tham số `ewasr` và `ewasr_h_lite`; in $|gamma_2|$ của trọng số công bố (mục 10.6).
+ Dự đoán vài ảnh sông tự chụp bằng ONNX (mục 10.9), xem mask; thử bản huấn luyện trên MaSTr và trên LaRS.
+ Chấm MODS một sequence (`tools/eval_mods.py --sequences 35`), đếm TP/FP/FN bằng tay trên vài khung.
+ Huấn luyện một seed mới trên Kaggle; so F1 với 3 seed đã có: nằm trong khoảng dao động không?
+ Lượng tử với bộ calib khác (`--calib-seed 3`), chấm bằng emulator: eWaSR-Lite còn ổn định không?
+ Đổi ngưỡng OWLv2 (0,25), chấm lại bằng `tools/score_vlm.sh`.

== Tài liệu tham khảo chính

- B. Bovcon, M. Kristan. WaSR — A water segmentation and refinement maritime obstacle detection network. IEEE Trans.
  Cybernetics, 2022.
- M. Teršek, L. Žust, M. Kristan. eWaSR — An embedded-compute-ready maritime obstacle detection network. Sensors, 2023.
- B. Bovcon, J. Muhovič, D. Vranac, D. Mozetič, J. Perš, M. Kristan. MODS — A USV-oriented object detection and obstacle
  segmentation benchmark. IEEE T-ITS, 2022.
- B. Bovcon, J. Muhovič, J. Perš, M. Kristan. The MaSTr1325 dataset for training deep USV obstacle detection models.
  IROS, 2019.
- L. Žust, J. Perš, M. Kristan. LaRS: A diverse panoptic maritime obstacle detection dataset and benchmark. ICCV, 2023.
- J. Taipalmaa và cs. High-resolution water segmentation for unmanned surface vehicles: a novel dataset and evaluation.
  MLSP, 2019 (Tampere-WaterSeg).
- R. Lambert và cs. ROSEBUD: A deep fluvial segmentation dataset for monocular vision-based river navigation and obstacle
  avoidance. Sensors, 2022.
- W. Yu và cs. MetaFormer is actually what you need for vision. CVPR, 2022.
- W. Zhang và cs. TopFormer: Token pyramid transformer for mobile semantic segmentation. CVPR, 2022.
- T.-Y. Lin và cs. Focal loss for dense object detection. ICCV, 2017.
- K. He và cs. Deep residual learning for image recognition. CVPR, 2016.
- M. Nagel và cs. A white paper on neural network quantization. arXiv:2106.08295, 2021.
- M. Minderer và cs. Scaling open-vocabulary object detection (OWLv2). NeurIPS, 2023.
- A. Steiner và cs. PaliGemma 2. arXiv:2412.03555, 2024. · Qwen Team. Qwen2.5-VL technical report, 2025.
