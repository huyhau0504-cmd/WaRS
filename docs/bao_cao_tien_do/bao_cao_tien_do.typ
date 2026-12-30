// Báo cáo tiến độ đồ án WaRS, cập nhật 31/12/2026 (bản trước: 05/11/2026).
// Dựng: third_party/.venv-typst/bin/python -c "import typst; typst.compile('docs/bao_cao_tien_do/bao_cao_tien_do.typ', output='docs/bao_cao_tien_do/Bao_cao_tien_do_WaRS.pdf', root='.')"
#set document(title: "Báo cáo tiến độ đồ án WaRS")
#set page(paper: "a4", margin: (x: 2.2cm, top: 2.3cm, bottom: 2.2cm), numbering: "1 / 1",
  header: context { if counter(page).get().first() > 1 [
    #set text(8.5pt, fill: luma(110))
    Báo cáo tiến độ đồ án WaRS #h(1fr) cập nhật 31/12/2026
    #v(-4pt) #line(length: 100%, stroke: 0.4pt + luma(190)) ] })
#set text(font: ("Liberation Serif", "DejaVu Serif"), size: 11pt, lang: "vi")
#set par(justify: true, leading: 0.66em, spacing: 0.9em)
#set heading(numbering: "1.1.")
#show heading: set text(font: ("Noto Sans", "DejaVu Sans"), fill: rgb("#0b4f6c"))
#show heading.where(level: 1): set text(15pt)
#show heading.where(level: 2): set text(12.5pt)
#show raw.where(block: false): it => box(fill: rgb("#f1efe9"), inset: (x: 2pt), outset: (y: 2pt), radius: 2pt, text(9.2pt, it))
#show figure.caption: set text(9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: 0.5pt + luma(170), inset: 5pt)
#show table: set text(9.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#import "lib.typ": *

#align(center)[
  #text(20pt, weight: "bold", font: "Noto Sans", fill: rgb("#0b4f6c"))[Báo cáo tiến độ đồ án WaRS]
  #v(2pt)
  #text(11pt, fill: luma(80))[Cập nhật 31/12/2026 · bản trước: 05/11/2026 · Trần Huy Hậu]
]
#v(6pt)

#block(fill: rgb("#f4f8fb"), inset: 10pt, radius: 4pt, width: 100%)[
  *Tóm tắt.* eWaSR-Lite chạy 29,7 FPS trên chip Hailo-8L và 22,7 FPS cả hệ thống với khung MODS 1278 × 958 (mục tiêu
  ≥ 20 FPS). F1 trên MODS là 92,1 ± 0,3 (FP32, 3 lần huấn luyện) và 91,8 sau INT8. Với 3 bộ ảnh calibration khác nhau, F1
  vùng nguy hiểm của eWaSR-Lite INT8 nằm trong 85,1–85,7, còn eWaSR tự huấn luyện dao động 37,3–86,0. Huấn luyện thêm trên
  LaRS giảm phần nước sông bị báo nhầm là vật cản từ 19,2 % xuống 1,6 %. Từ 05/11 đã làm thêm: chốt phạm vi bài báo EEJ và
  dựng bản thảo v2, đánh giá trên hai bộ dữ liệu ngoài (Tampere-WaterSeg, ROSEBUD), so sánh với ba mô hình thị giác–ngôn
  ngữ (VLM) chưa tinh chỉnh, và thử tinh chỉnh Qwen3-VL-8B để VLM tự xuất mask (phần đồ án môn học). Trên tập con MODS,
  F1 vùng nguy hiểm của VLM chưa tinh chỉnh tốt nhất là 76,6, so với 87,5 của eWaSR-Lite, và VLM chậm hơn 13–290 lần.
]

= Mục tiêu và trạng thái

#figure(
  table(columns: (auto, 1fr, 1.25fr), align: (center, left, left),
    [\#], [Mục tiêu (đề cương)], [Trạng thái 31/12],
    [1], [Chạy trên Hailo-8L, ≥ 20 FPS], [Đạt: 29,7 FPS trên chip; cả hệ thống 27,3 FPS (ảnh 384 × 512) và 22,7 FPS (khung MODS 1278 × 958)],
    [2], [INT8 làm F1 MODS giảm ≤ 2–3 điểm], [Đạt: eWaSR-Lite 92,1 → 91,8; eWaSR tự huấn luyện 92,6 → 91,2],
    [3], [Định lượng suy giảm INT8, đề xuất cách giảm], [Xong: nguyên nhân là bước equalization của DFC; eWaSR-Lite ổn định theo bộ calib, eWaSR thì không (mục 3.3)],
    [4], [Đánh giá cảnh sông (USV-VN), cải thiện], [Đổi hướng: USV-VN tạm gác; huấn luyện thêm trên LaRS (mục 4) và chấm trên Tampere-WaterSeg, ROSEBUD (mục 5)],
    [5], [So sánh với YOLOv8n trên Hailo-8L], [Bỏ khỏi phạm vi bài báo (06/11). Thay bằng so sánh với VLM chưa tinh chỉnh theo đề nghị của thầy (mục 6)],
    [6], [Pipeline trên Pi 5, đo độ trễ và công suất], [Pipeline và độ trễ xong; công suất bỏ vì không có đồng hồ đo, ghi là hướng phát triển],
    [7], [Bài báo], [Bản thảo EEJ v2 đã dựng (21/12): bố cục mới, mục VLM, 37 tài liệu, hình bổ sung (mục 8)],
    [8], [VLM tự xuất mask (đồ án môn học)], [Đang làm: 4 lần chạy (V4–V7) chưa đạt; V8 theo cấu hình Text4Seg đã chuẩn bị, chờ kết quả (mục 7)],
  ),
  caption: [Mục tiêu và trạng thái.],
)

= Việc đã làm từ 05/11

#figure(
  table(columns: (auto, 1fr, 1fr), align: (left, left, left),
    [Ngày], [Việc], [Kết quả],
    [05/11], [Huấn luyện E1, E7 trên LaRS (Kaggle V9); công cụ chấm LaRS val], [Nước sông bị báo nhầm 19,2 % → 1,6 % (E7)],
    [06/11], [Chốt phạm vi bài báo; T03: chạy lại theo đúng công thức bài eWaSR], [MLP vẫn sống (γ₂ 1,1–1,7 × 10⁻²); không thu hẹp khoảng cách vùng nguy hiểm],
    [07–08/11], [Gộp kết quả MODS, đo FPS đầu-cuối trên khung MODS cho 7 HEF, vẽ hình bài báo, công cụ dựng Word theo mẫu EEJ], [`docs/data/*.csv`, `paper/figs/`],
    [10/11], [Bản thảo EEJ lần đầu; từ đây file Word là bản gốc], [`paper/eej/WaRS_EEJ_manuscript.docx`],
    [12/11], [Huấn luyện lặp E2, E6 (seed 1, 2)], [],
    [17–24/11], [So sánh với OWLv2, PaliGemma 2, Qwen2.5-VL trên tập con MODS và LaRS val; video so sánh; hướng dẫn tự chạy], [Mục 6],
    [01/12], [Chấm trên Tampere-WaterSeg và ROSEBUD], [Mục 5],
    [21/12], [Bài báo EEJ v2; hình bổ sung (cảnh MODS, sông LaRS, đường hội tụ); tài liệu tự học], [Mục 8],
    [23–25/12], [Chuyển phần VLM tự xuất mask sang repo riêng WaRS-VLM; chạy V4, V5, V6], [Mục 7],
    [30–31/12], [V7 (hết bộ nhớ GPU); so với Text4Seg, sửa cấu hình; V8], [Mục 7],
  ),
  caption: [Nhật ký từ 05/11 (theo git log của WaRS và WaRS-VLM).],
)

Tên thí nghiệm: E1 = eWaSR (mixer S, đủ MLP), E2 = mixer D, đủ MLP, E6 = Lite mixer S, E7 = eWaSR-Lite (mixer D, mô hình
chính).

= Kết quả chính của eWaSR-Lite

== Kiến trúc

#figure(image("img/arch.png", width: 100%),
  caption: [eWaSR-Lite: giữ khung eWaSR, chỉ giữ MLP ở khối 0 của feature mixer và thay mixer S bằng cổng depthwise D. 23,4 M tham số so với 60,3 M của eWaSR.])

== Tốc độ trên Raspberry Pi 5 + Hailo-8L

#figure(
  table(columns: (1.6fr, auto, auto, auto, auto, auto),
    [Mô hình (INT8, 64 ảnh calib, compiler max)], [Tham số], [Context], [FPS chip], [Độ trễ chip], [FPS đầu-cuối (MODS)],
    [E1 eWaSR], [60,3 M], [8], [17,5], [56,1 ms], [14,6],
    [eWaSR trọng số công bố], [60,3 M], [5], [28,7], [34,2 ms], [21,8],
    hl[E7 eWaSR-Lite], hl[23,4 M], hl[4], hl[29,7], hl[31,0 ms], hl[22,7],
    [E1 huấn luyện trên LaRS], [60,3 M], [8], [14,7], [], [12,8],
    [E7 huấn luyện trên LaRS], [23,4 M], [4], [29,1], [], [22,3],
  ),
  caption: [Tốc độ. FPS đầu-cuối gồm đọc ảnh, suy luận và hậu xử lý, đo trên 303 khung MODS 1278 × 958 (trung vị 3 lượt).
    Với khung USV-VN nhỏ hơn, E7 đạt 27,3 FPS đầu-cuối.],
)

Trọng số eWaSR công bố chạy gần nhanh bằng eWaSR-Lite vì 5 MLP của nó đã "chết" (γ₂ ≈ 0) trong lần huấn luyện gốc, nên
compiler Hailo tự lược. Khi huấn luyện lại, kể cả đúng công thức đã công bố (T03), các MLP này sống và eWaSR cần 8 context.
Huấn luyện trên LaRS cũng vậy: E1 vẫn 8 context, E7 vẫn 4.

== Độ chính xác trên MODS

#figure(
  table(columns: (1.6fr, auto, auto, auto, auto),
    [Mô hình], [F1 FP32], [F1 vùng nguy hiểm FP32], [F1 INT8], [F1 vùng nguy hiểm INT8],
    [eWaSR trọng số công bố], [92,5], [90,3], [92,5], [90,4],
    [E1 eWaSR (3 lần huấn luyện)], [91,8 ± 0,7], [85,3 ± 0,5], [91,2], [86,0],
    hl[E7 eWaSR-Lite (3 lần huấn luyện)], hl[92,1 ± 0,3], hl[85,5 ± 1,1], hl[91,8], hl[85,7],
    [E1 / E7 theo công thức bài eWaSR (T03)], [91,9 / 91,9], [83,6 / 82,5], [], [],
    [E1 / E7 huấn luyện trên LaRS], [91,4 / 91,1], [85,1 / 85,2], [], [],
  ),
  caption: [MODS đầy đủ (94 đoạn, 8175 khung), toolkit chính thức. INT8 = chạy thật trên Pi với bộ calib theo giao thức.],
)

#figure(
  table(columns: (1.4fr, 1fr, 1fr),
    [Mô hình (MODS INT8)], [F1 vùng nguy hiểm, 3 bộ calib], [Trung bình],
    [E1 eWaSR], [86,0 / 52,3 / 37,3], [58,5],
    hl[E7 eWaSR-Lite], hl[85,7 / 85,1 / 85,6], hl[85,5],
    [eWaSR trọng số công bố], [90,4 / 90,3 / 90,3], [90,3],
  ),
  caption: [Độ bền INT8 khi đổi bộ 64 ảnh calibration.],
)

#figure(image("img/calib.png", width: 82%),
  caption: [F1 vùng nguy hiểm INT8 theo bộ calib (hình của bài báo).])

Hai điều rút ra. Thứ nhất, độ trùng pixel giữa INT8 và FP32 không phát hiện được kiểu lỗi trên: E1 vẫn trùng pixel cao
nhưng báo vật cản giả ngay trước mũi thuyền. Thứ hai, khoảng 5 điểm F1 vùng nguy hiểm giữa mô hình tự huấn luyện và trọng
số công bố là do công thức huấn luyện: nạp trọng số công bố vào kiến trúc Lite cho đúng 90,3.

== Hội tụ khi huấn luyện

#figure(image("img/fig_convergence.png", width: 100%),
  caption: [Focal loss và mIoU kiểm định của E1 và E7 (dải = 3 lần huấn luyện).])

mIoU kiểm định lần đầu vượt 99 % ở epoch 29–42 (6 lần chạy), giữ liên tục trên 99 % từ epoch 58–77. Tốt nhất: E1 99,17 %
(epoch 91), E7 99,20 % (epoch 92). Mỗi lần huấn luyện 100 epoch mất 1,0–1,3 giờ trên T4.

= Cảnh sông: huấn luyện thêm trên LaRS

#figure(
  table(columns: (1.5fr, auto, auto, auto, auto),
    [Mô hình (LaRS val)], [Cảnh], [IoU nước], [% nước bị báo vật cản], [Recall vật cản],
    [eWaSR công bố (MaSTr)], [sông/hồ, 79 ảnh], [0,75], [17,3], [89,4 %],
    [E7 (MaSTr)], [sông/hồ], [0,75], [19,2], [96,5 %],
    hl[E7 (LaRS)], hl[sông/hồ], hl[0,97], hl[1,6], hl[85,2 %],
    [E7 (MaSTr)], [biển, 119 ảnh], [0,94], [3,6], [80,0 %],
    hl[E7 (LaRS)], hl[biển], hl[0,98], hl[0,8], hl[77,2 %],
  ),
  caption: [LaRS val, FP32, giao thức chấm nội bộ (không phải toolkit LaRS chính thức).],
)

#figure(image("img/fig_lars_river.png", width: 100%),
  caption: [Cảnh sông LaRS: mô hình học trên MaSTr1325 tô bóng cây phản chiếu thành vật cản; mô hình học thêm LaRS thì không.])

Huấn luyện trên LaRS giảm báo nhầm trên mặt nước sông khoảng 12 lần, đổi lại recall vật cản trên sông giảm từ 96,5 %
xuống 85,2 %. Trên MODS, F1 gần như giữ nguyên (91,1 so với 92,1).

= Dữ liệu ngoài

Hai bộ dữ liệu không dùng khi huấn luyện, chấm bằng công cụ viết riêng (`tools/eval_water.py`, `tools/eval_rosebud.py`).

#figure(
  table(columns: (1.5fr, auto, auto, auto, auto),
    [Mô hình], [IoU nước], [Precision nước], [Recall nước], [RMSE mép nước (px)],
    [eWaSR công bố (MaSTr)], [92,8], [96,4], [96,1], [68,9],
    [E1 (MaSTr)], [86,6], [99,0], [87,3], [125,6],
    [E7 (MaSTr)], [81,9], [99,3], [82,4], [112,8],
    [E7 (MaSTr), INT8], [81,6], [99,3], [82,1], [114,8],
    [E1 (LaRS)], [96,6], [98,5], [98,1], [67,4],
    hl[E7 (LaRS)], hl[96,7], hl[98,2], hl[98,4], hl[48,5],
    hl[E7 (LaRS), INT8], hl[96,6], hl[98,1], hl[98,4], hl[48,0],
  ),
  caption: [Tampere-WaterSeg (camera đặt trong thuyền, 2 lớp nước / không phải nước), chỉ tính phần ảnh phía trên hàng 390 để bỏ boong thuyền.],
)

#figure(
  table(columns: (1.5fr, auto, auto, auto, auto),
    [Mô hình], [mIoU], [IoU nước], [Recall vật cản (898 vật)], [Vùng báo sai / ảnh],
    [eWaSR công bố (MaSTr)], [76,2], [70,1], [90,5 %], [4,34],
    [E1 (MaSTr)], [65,7], [49,0], [94,5 %], [4,72],
    [E7 (MaSTr)], [67,3], [52,3], [95,0 %], [7,87],
    [E7 (MaSTr), INT8], [66,3], [49,9], [95,4 %], [6,69],
    [E1 (LaRS)], [95,1], [95,5], [82,5 %], [0,94],
    hl[E7 (LaRS)], hl[95,8], hl[96,3], hl[82,3 %], hl[0,77],
    hl[E7 (LaRS), INT8], hl[95,7], hl[96,1], hl[82,3 %], hl[0,72],
  ),
  caption: [ROSEBUD (7 lớp gộp về 3 lớp; bỏ phần thuyền của chính mình chạm mép dưới ảnh).],
)

Trên cả hai bộ, mô hình học thêm LaRS tốt hơn rõ ở phần nước, và INT8 gần như không làm thay đổi kết quả của E7.

= So sánh với VLM chưa tinh chỉnh

== Cách so sánh

Theo đề nghị của thầy, ba VLM dùng nguyên bản (không huấn luyện thêm) được chạy trên GPU T4 (Kaggle): OWLv2 (Google, ViT +
bộ mã hóa văn bản), PaliGemma 2 3B (Google, ViT SigLIP + Gemma 2B) và Qwen2.5-VL 3B (Alibaba). Mỗi mô hình nhận cùng một
danh sách vật cản (boat, ship, sailboat, kayak, buoy, person, swimmer, floating object) và trả hộp bao. Pixel trong hộp
được tô là vật cản, phần còn lại là nước. Mask này được chấm bằng toolkit MODS chính thức, cùng giao thức với eWaSR-Lite,
trên tập con 12 đoạn (1161 khung, 6584 vật cản, 424 vật trong vùng nguy hiểm).

== Kết quả trên tập con MODS

#figure(
  table(columns: (1.7fr, auto, auto, auto, auto, auto, auto),
    [Phương pháp], [Precision], [Recall], [F1], [Báo sai], [F1 vùng nguy hiểm], [Thời gian / khung],
    [Oracle: hộp nhãn tô kín], [100], [100], [100], [0], [100], [],
    hl[eWaSR-Lite INT8 (Pi 5 + Hailo-8L)], hl[98,3], hl[88,2], hl[92,9], hl[102], hl[87,5], hl[0,044 s],
    [eWaSR công bố INT8 (Pi 5 + Hailo-8L)], [98,7], [85,9], [91,9], [73], [90,4], [0,046 s],
    [OWLv2, ngưỡng 0,1], [73,1], [99,1], [84,1], [2404], [27,4], [0,59 s (T4)],
    [OWLv2, ngưỡng 0,2], [89,8], [94,3], [92,0], [706], [59,6], [0,59 s (T4)],
    [OWLv2, ngưỡng 0,3], [94,9], [71,9], [81,8], [253], [76,6], [0,59 s (T4)],
    [PaliGemma 2 3B], [91,2], [63,1], [74,6], [401], [67,3], [3,0 s (T4)],
    [Qwen2.5-VL 3B], [88,0], [59,8], [71,2], [538], [49,6], [12,9 s (T4)],
  ),
  caption: [Tập con MODS, toolkit chính thức. Thời gian VLM không tính thời gian nạp mô hình.],
)

#figure(
  table(columns: (1.7fr, auto, auto, auto, auto),
    [Vùng nguy hiểm (424 vật)], [Đúng (TP)], [Báo sai (FP)], [Bỏ sót (FN)], [F1],
    hl[eWaSR-Lite INT8], hl[390], hl[77], hl[34], hl[87,5],
    [OWLv2, ngưỡng 0,2], [412], [547], [12], [59,6],
    [OWLv2, ngưỡng 0,3], [384], [195], [40], [76,6],
    [PaliGemma 2 3B], [305], [177], [119], [67,3],
    [Qwen2.5-VL 3B], [280], [426], [144], [49,6],
  ),
  caption: [Chi tiết vùng nguy hiểm (trong 15 m quanh thuyền).],
)

OWLv2 ngưỡng 0,2 có F1 toàn ảnh 92,0, gần eWaSR-Lite, nhờ recall 94,3 %. Trong vùng nguy hiểm, OWLv2 báo sai 547 lần so
với 77 lần của eWaSR-Lite. Các báo sai này là bóng phản chiếu và sóng ngay trước mũi thuyền. Đổi ngưỡng không cho kết
quả tốt ở cả hai chỉ số: ngưỡng 0,3 đưa F1 vùng nguy hiểm lên 76,6 nhưng F1 toàn ảnh xuống 81,8. PaliGemma 2 và Qwen2.5-VL
bỏ sót 37–40 % số vật cản. Về tốc độ, eWaSR-Lite trên Pi nhanh hơn OWLv2 13 lần, PaliGemma 2 68 lần và Qwen2.5-VL 290 lần,
trong khi các VLM chạy trên GPU máy chủ T4. Không VLM nào trong ba mô hình này chạy được trên Hailo-8L.

#figure(image("img/mods.jpg", width: 78%),
  caption: [Cùng một khung MODS: eWaSR-Lite (mask: vàng vật cản, xanh nước) và hộp của OWLv2, PaliGemma 2, Qwen2.5-VL.])

#figure(image("img/mods_realtime.jpg", width: 78%),
  caption: [Mô phỏng thời gian thực, ảnh mới mỗi 1 s: hộp của PaliGemma 2 là của 4 s trước, của Qwen2.5-VL là của 15 s trước.])

== So sánh có công bằng không

eWaSR-Lite trả mask, còn ba VLM trả hộp bao. Phép so sánh vẫn công bằng ở phần phát hiện vật cản động (F1), vì toolkit MODS
tự chấm vật cản theo hộp: một vật được tính là phát hiện khi ít nhất 50 % diện tích hộp nhãn được tô là vật cản. Phép kiểm
tra oracle (dòng đầu bảng trên) tô chính các hộp nhãn thành mask rồi chấm bằng cùng công cụ, và đạt F1 100 %. Vì vậy
phương pháp chỉ trả hộp vẫn đạt được điểm tối đa; điểm thấp của VLM là do hộp sai hoặc thiếu.

Phần không công bằng nghiêng về phía VLM, ở ba điểm:
- Mép nước với bờ không được so: hộp bao không biểu diễn được bờ (oracle có RMSE mép nước 512 px so với 19 px của
  eWaSR-Lite), nên bảng chỉ so F1. eWaSR-Lite làm thêm việc tìm bờ mà VLM được miễn.
- VLM được cho trước danh sách tên vật; eWaSR-Lite phải tự nhận ra mọi thứ không phải nước hay trời.
- Ngưỡng 0,2 và 0,3 của OWLv2 được chọn sau khi xem kết quả trên chính tập chấm; đúng ra phải chọn trên tập khác.

Trên LaRS val, nơi ảnh có thuyền lớn và rõ, OWLv2 ngưỡng 0,2 đạt recall 85,9 % trên sông và 92,9 % trên biển, với 5,5 % và
3,1 % mặt nước bị báo nhầm. Kết quả này tốt hơn eWaSR-Lite học trên MaSTr1325 ở phần báo nhầm, nhưng OWLv2 vẫn chậm hơn 13
lần.

= VLM tự xuất mask: Qwen3-VL-8B + LoRA (đồ án môn học)

Phần này bỏ hai điểm chênh của mục 6: VLM được tinh chỉnh trên cùng MaSTr1325 và phải trả mask vật cản / nước / trời. Mã
nguồn ở repo riêng `github.com/huyhau0504-cmd/WaRS-VLM`; chi tiết ở báo cáo riêng `docs/Bao_cao_WaRS-VLM.pdf` của repo đó.

Cách làm: Qwen3-VL-8B (ViT SigLIP-2 + mô hình ngôn ngữ Qwen3-8B, 36 lớp) nạp 4-bit để vừa GPU T4. Mask được thu về lưới ô,
mỗi hàng viết thành chữ theo đoạn, ví dụ `sky 12, obstacle 3, water 17`; mô hình học sinh chuỗi này. LoRA là các ma trận
hạng thấp gắn thêm vào lớp đóng băng; chỉ các ma trận này được học.

#figure(
  table(columns: (auto, 1.6fr, auto, auto, 1.2fr),
    [Lần chạy], [Cấu hình], [mIoU lưới val], [F1 MODS (tập con)], [Ghi chú],
    [V4], [lưới chữ số 24 × 32, LoRA 2 lớp cuối, lr 2e-4], [], [], [phân kỳ],
    [V5], [như V4, lr 5e-5], [16,8 %], [], [sụp về toàn "trời"],
    [V6], [ghi theo đoạn, LoRA 4 lớp cuối], [28,2 %], [2,4 (vùng nguy hiểm 3,7)], [19,5 s / ảnh],
    [V7], [LoRA 36 lớp + bộ gộp token ảnh], [], [], [hết bộ nhớ GPU],
    [V8], [theo Text4Seg: LoRA mọi lớp, r 64, lr 2e-4, ViT FP16, lưới 12 × 16, ≤ 8 epoch], [], [], [chờ kết quả],
  ),
  caption: [Các lần chạy Qwen3-VL-8B + LoRA trên Kaggle.],
)

#figure(image("img/mods_v6.jpg", width: 78%),
  caption: [Khung giữa của ba đoạn MODS. Trái: ảnh gốc. Giữa: eWaSR-Lite INT8. Phải: V6 (mặt nước và bờ bị gán là trời).])

Mức trần do lưới: thu mask eWaSR-Lite INT8 về lưới rồi chấm bằng MODS cho F1 76,6 (lưới 24 × 32) và 70,2 (lưới 12 × 16).
Đây là điểm cao nhất một VLM đoán đúng mọi ô có thể đạt. V6 đạt 2,4, nên thất bại nằm ở mô hình chứ không ở lưới.

So với Text4Seg (ICLR 2025), công trình cũng cho VLM sinh mask dạng chữ và đạt cIoU khoảng 69–71 % trên RefCOCO khi không
dùng SAM, cấu hình V4–V6 sai ở bốn chỗ. LoRA chỉ ở 2–4 lớp cuối (Text4Seg: mọi lớp, r 64). Lượng huấn luyện ít hơn khoảng
1000 lần (1299 ảnh × 3 epoch so với 800 nghìn mẫu × 5 epoch). Tốc độ học bị giảm 8 lần sau V4. ViT bị nén 4-bit. V8 sửa
các chỗ cấu hình này; lượng dữ liệu thì vẫn chỉ có MaSTr1325.

= Bài báo

Bài nộp tạp chí AUT Journal of Electrical Engineering (EEJ), file Word, chỉ đánh giá trên MODS cùng một mục ngắn về cảnh
sông LaRS. Hai đóng góp: (C1) eWaSR-Lite: −61 % tham số, 8 → 4 context, nhanh hơn 59–70 % trên chip với độ chính xác MODS
như nhau qua 3 lần huấn luyện; (C2) độ bền INT8 theo bộ calib, và việc độ trùng pixel INT8–FP32 không phát hiện được lỗi
này. Bản v2 (`paper/eej/WaRS_EEJ_v2.docx`, 21/12) sắp lại bố cục: 1 Mở đầu (gộp tổng quan), 2 Phương pháp, 3 Thí nghiệm và
kết quả (có mục so sánh với VLM), 4 Kết luận. Phần mở đầu thêm câu nối với điều khiển model-free kèm 2 bài của thầy (JMST
2026, JAMRIS 2025). Hình bổ sung: cảnh MODS, sông LaRS, so với mô hình tham khảo, đường hội tụ; tất cả có bản TIF 600 dpi.

= Phát hiện chính và hạn chế

Phát hiện:
+ Trên Hailo-8L, thứ làm chậm eWaSR là các MLP thừa khiến mô hình bị chia nhiều context. Bỏ chúng: 8 → 4 context, nhanh hơn
  59–70 % trên chip.
+ MLP chỉ "chết" trong lần huấn luyện gốc của eWaSR. Huấn luyện lại, kể cả đúng công thức công bố, MLP sống. Bỏ chúng bằng
  thiết kế là cách chắc chắn.
+ eWaSR-Lite bền với lượng tử hóa: F1 vùng nguy hiểm 85,1–85,7 qua 3 bộ calib, so với 37,3–86,0 của eWaSR.
+ Học thêm LaRS giải quyết phần lớn báo nhầm trên sông (19,2 % → 1,6 %) và cải thiện rõ trên Tampere-WaterSeg và ROSEBUD.
+ VLM chưa tinh chỉnh gọi được tên vật nhưng thua eWaSR-Lite ở vùng nguy hiểm (tốt nhất 76,6 so với 87,5) và chậm hơn
  13–290 lần. Hướng hợp lý là kết hợp: eWaSR-Lite xử lý mọi khung để tránh va chạm, VLM chạy vài giây một lần để gọi tên vật.

Hạn chế:
- Mô hình tự huấn luyện kém trọng số công bố khoảng 5 điểm F1 vùng nguy hiểm; chạy lại đúng công thức đã công bố (T03) vẫn
  không thu hẹp khoảng cách này.
- USV-VN tạm gác vì nghi ảnh bị lệch màu; chưa có đánh giá trên sông Việt Nam.
- Chưa đo công suất, chưa thử trên thuyền thật; mọi số đo từ phát lại ảnh đã thu.
- LaRS, Tampere-WaterSeg và ROSEBUD chấm bằng giao thức tự viết, chưa dùng toolkit chính thức của các bộ này.
- So sánh VLM: chỉ thử VLM ≤ 3 tỉ tham số chưa tinh chỉnh; thời gian VLM đo trên T4, không trên Pi.

= Việc tiếp theo

+ V8 (Qwen3-VL-8B theo cấu hình Text4Seg): tải kết quả, chấm MODS, so với mức trần do lưới và cập nhật báo cáo WaRS-VLM.
+ Bài báo EEJ v2: thầy rà nội dung; điền tác giả, đơn vị; gõ lại phương trình bằng MathType; kiểm tra số trang (7–20); nộp
  kèm mẫu xung đột lợi ích và bản quyền.
+ Thuyết minh đồ án và slide.
+ Nếu còn thời gian: kiểm tra lại ảnh USV-VN; chạy MODS INT8 cho mô hình học trên LaRS.

= Giải thích thuật ngữ

#figure(
  table(columns: (auto, 1fr), align: (left, left),
    [Thuật ngữ], [Nghĩa],
    [Phân đoạn ngữ nghĩa], [Gán mỗi pixel vào một lớp: nước, trời hoặc vật cản],
    [MLP, layer scale γ₂], [Nhánh biến đổi theo kênh trong khối MetaFormer; γ₂ ≈ 0 nghĩa là MLP "chết", không đóng góp],
    [INT8, calibration], [Số nguyên 8-bit mà Hailo tính; calibration chạy 64 ảnh mẫu để đo khoảng giá trị mỗi lớp],
    [Equalization], [Bước của Hailo DFC chia lại hệ số giữa hai lớp liền nhau trước khi lượng tử hóa],
    [Context], [Phần mô hình nạp luân phiên lên chip khi không vừa bộ nhớ; càng nhiều context càng chậm],
    [Precision, Recall, F1], [Tỉ lệ báo đúng; tỉ lệ vật thật tìm được; trung bình điều hòa của hai số],
    [Vùng nguy hiểm], [Mặt nước trong 15 m quanh thuyền trong MODS],
    [IoU, mIoU], [Phần giao chia phần hợp giữa vùng dự đoán và vùng đúng của một lớp; mIoU là trung bình qua các lớp],
    [Oracle], [Dùng chính nhãn đúng làm "dự đoán" để kiểm tra công cụ chấm; đạt 100 % nghĩa là cách chấm không thiệt cho định dạng đó],
    [VLM], [Mô hình thị giác–ngôn ngữ: ViT đọc ảnh, mô hình ngôn ngữ sinh câu trả lời dạng chữ],
    [LoRA, QLoRA], [Tinh chỉnh bằng ma trận hạng thấp gắn thêm vào lớp đóng băng; QLoRA = mô hình gốc nạp 4-bit],
    [Mức trần do lưới], [F1 của mask đúng sau khi thu về lưới ô; điểm tối đa của VLM đoán đúng mọi ô],
  ),
  caption: [Thuật ngữ.],
)
