// Báo cáo so sánh eWaSR-Lite với mô hình thị giác–ngôn ngữ (VLM).
// Dựng: python -c "import typst; typst.compile('docs/bao_cao_vlm/bao_cao_vlm.typ', output='docs/bao_cao_vlm/Bao_cao_VLM.pdf', root='.')"
#set document(title: "Báo cáo: so sánh eWaSR-Lite với mô hình thị giác–ngôn ngữ (VLM)")
#set page(paper: "a4", margin: (x: 2.2cm, top: 2.3cm, bottom: 2.2cm), numbering: "1",
  header: context { if counter(page).get().first() > 1 [
    #set text(8.5pt, fill: luma(110))
    Báo cáo VLM — đề tài WaRS #h(1fr) eWaSR-Lite so với OWLv2, PaliGemma 2, Qwen2.5-VL
    #v(-4pt) #line(length: 100%, stroke: 0.4pt + luma(190)) ] })
#set text(font: ("Liberation Serif", "DejaVu Serif"), size: 11pt, lang: "vi")
#set par(justify: true, leading: 0.66em, spacing: 0.9em)
#set heading(numbering: "1.1.")
#show heading: set text(font: ("Noto Sans", "DejaVu Sans"), fill: rgb("#0b4f6c"))
#show heading.where(level: 1): set text(15pt)
#show heading.where(level: 2): set text(12.5pt)
#show raw.where(block: true): it => block(fill: rgb("#f4f2ee"), inset: 8pt, radius: 4pt, width: 100%, text(8.4pt, it))
#show raw.where(block: false): it => box(fill: rgb("#f1efe9"), inset: (x: 2pt), outset: (y: 2pt), radius: 2pt, text(9.2pt, it))
#show figure.caption: set text(9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: 0.5pt + luma(170), inset: 5pt)
#show table: set text(9.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#import "lib.typ": *
#let bx(fill, body) = box(fill: fill, inset: 6pt, radius: 3pt, stroke: 0.4pt + luma(150), text(9pt, body))

#align(center)[
  #text(19pt, weight: "bold", font: "Noto Sans", fill: rgb("#0b4f6c"))[So sánh eWaSR-Lite với các mô hình\ thị giác–ngôn ngữ (VLM)]
  #v(2pt)
  #text(11pt, fill: luma(80))[Báo cáo tiến độ đề tài WaRS · cách làm, cấu trúc mô hình, kết quả, cách chạy lại]
]
#v(6pt)

#block(fill: rgb("#f4f8fb"), inset: 10pt, radius: 4pt, width: 100%)[
  *Tóm tắt.* Kiểm chứng nhận định "ViT của Google + mô hình ngôn ngữ lớn (như Qwen) chính xác hơn, phát hiện được từng vật
  thể mà không ảnh hưởng nhiều tới FPS". Ba VLM ≤ 3 tỉ tham số (OWLv2, PaliGemma 2 3B, Qwen2.5-VL 3B) được chạy trên GPU
  T4 (Kaggle) với cùng danh sách vật cản, rồi chấm bằng *cùng toolkit chính thức của benchmark MODS* như eWaSR-Lite. Kết
  quả: VLM *gọi được tên vật*, nhưng ở *vùng nguy hiểm* (vật trong 15 m) F1 tốt nhất chỉ 76,6 so với 87,5 của eWaSR-Lite,
  và VLM *chậm hơn 13–290 lần* ngay cả trên GPU máy chủ (0,59–12,9 s/ảnh so với 0,044 s/ảnh của eWaSR-Lite trên
  Raspberry Pi 5 + Hailo-8L); không VLM nào chạy được trên Hailo-8L. Đề xuất: eWaSR-Lite lo an toàn thời gian thực,
  VLM làm trợ lý chậm để gọi tên vật.
]

= Câu hỏi cần trả lời

#figure(
  table(columns: (1.3fr, 1fr, 1.4fr),
    [Nhận định], [Cách kiểm chứng], [Kết luận (chi tiết ở mục 5)],
    [VLM *phát hiện được từng vật thể*], [xem hộp bao + tên lớp trên ảnh], [*Đúng.* Đây là điểm mạnh thật của VLM],
    [VLM *chính xác hơn*], [chấm trên benchmark MODS bằng toolkit chính thức, cùng giao thức], [*Sai ở chỗ quan trọng nhất* (vùng nguy hiểm); chỉ OWLv2 ngang ở F1 toàn bộ],
    [VLM *không ảnh hưởng nhiều tới FPS*], [đo thời gian/ảnh, mô phỏng thuyền đang chạy], [*Sai.* Chậm 13–290 lần, không chạy trên Hailo-8L],
  ),
  caption: [Ba nhận định và cách kiểm chứng.],
)

= VLM là gì và cấu trúc ba mô hình đã thử

== Ý chung

VLM (vision–language model) ghép một *bộ mã hóa ảnh* (thường là ViT — Vision Transformer) với một *mô hình ngôn ngữ*:
+ ViT cắt ảnh thành các ô vuông nhỏ (14×14 hoặc 16×16 pixel); mỗi ô thành một vector (*token ảnh*), qua nhiều lớp Transformer.
+ Token ảnh được chiếu sang không gian của mô hình ngôn ngữ và ghép với câu lệnh dạng chữ.
+ Mô hình ngôn ngữ *sinh câu trả lời từng token một* (tự hồi quy). Mỗi token sinh ra = một lượt chạy toàn bộ mô hình ngôn
  ngữ hàng tỉ tham số → đây là lý do VLM chậm. Hộp bao được trả *dưới dạng chữ* (tọa độ), rồi phải đọc lại bằng code.

#figure(
  grid(columns: 7, gutter: 5pt, align: center + horizon,
    bx(rgb("#e7f1fb"))[Ảnh], sym.arrow.r,
    bx(rgb("#eef6ec"))[ViT\ (token ảnh)], sym.arrow.r,
    bx(rgb("#fdf3c7"))[Mô hình ngôn ngữ\ + câu lệnh], sym.arrow.r,
    bx(rgb("#fbf0e4"))[Chữ: "boat\ [x1,y1,x2,y2]…"]),
  caption: [Sơ đồ chung của VLM dạng sinh chữ (PaliGemma 2, Qwen2.5-VL).],
)

== Ba mô hình

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr),
    [], [*OWLv2* (Google, 2023)], [*PaliGemma 2 3B mix-448* (Google, 2024)], [*Qwen2.5-VL 3B Instruct* (Alibaba, 2025)],
    [Mã trên Hugging Face], [`google/owlv2-base-patch16-ensemble`], [`google/paligemma2-3b-mix-448`], [`Qwen/Qwen2.5-VL-3B-Instruct`],
    [Bộ mã hóa ảnh], [ViT-B/16 (CLIP), ảnh đệm vuông 960×960], [ViT SigLIP-So400m, ảnh co về 448×448 → 1 024 token], [ViT riêng (patch 14, gộp 2×2), giữ tỉ lệ ảnh; giới hạn ≈ 1280×960 → ≈ 1 500 token],
    [Phần ngôn ngữ], [*bộ mã hóa văn bản* CLIP (không sinh chữ)], [Gemma 2 2B (sinh chữ)], [Qwen2.5 3B (sinh chữ)],
    [Tổng tham số], [≈ 0,15 tỉ], [≈ 3 tỉ], [≈ 3,8 tỉ],
    [Cách ra hộp], [mỗi token ảnh dự đoán 1 hộp + độ khớp với từng câu mô tả → điểm số, lọc ngưỡng], [sinh chuỗi dạng "loc0123 loc0456 loc0789 loc1000 boat" — 4 số 0–1023 theo thứ tự y1, x1, y2, x2], [sinh danh sách JSON, mỗi phần tử có "bbox_2d" = [x1, y1, x2, y2] (pixel theo ảnh đã co) và "label"],
    [Có điểm tin cậy?], [có (0–1) → chọn được ngưỡng], [không], [không],
  ),
  caption: [Cấu trúc ba VLM. OWLv2 thực chất là "detector mở từ vựng" — nhanh nhất vì không sinh chữ.],
)

#note(title: "Vì sao chọn ba mô hình này")[Đúng tinh thần nhận định: "ViT của Google" (OWLv2, PaliGemma 2 dùng ViT của
Google) và "LLM như Qwen" (Qwen2.5-VL). Đều ≤ 3–4 tỉ tham số — cỡ nhỏ nhất có khả năng phát hiện vật, tức phương án
"nhúng" thuận lợi nhất cho VLM. Mô hình lớn hơn sẽ còn chậm hơn.]

= Cách làm

== Dữ liệu

#figure(
  table(columns: (auto, 1fr, auto, 1fr),
    [Tập], [Nội dung], [Số ảnh], [Dùng để],
    [*Tập con MODS*], [12 sequence (lấy đều 1/8 trong 94 sequence: 3, 11, 19, …, 91), có nhãn chuẩn], [1 161 khung, 8 183 vật cản], [*chấm điểm chính* (bằng toolkit MODS)],
    [LaRS val], [79 ảnh sông/hồ + 119 ảnh biển], [198], [chấm phụ: recall, báo sai],
    [Demo (12/2026)], [ROSEBUD (sông Mỹ) 138 + Tampere (hồ Phần Lan) 120 + LaRS test sông 61], [319], [video minh họa, không chấm],
  ),
  caption: [Dữ liệu dùng để so sánh.],
)

== Câu lệnh cho VLM (giống nhau cho mọi ảnh)

Danh sách vật: *boat, ship, sailboat, kayak, buoy, person, swimmer, floating object* — đúng các loại vật cản động của MODS.
- *OWLv2:* 8 câu `"a photo of a boat"`, `"a photo of a ship"`, …; giữ mọi hộp có điểm ≥ 0,05, khi chấm thử ngưỡng 0,1 / 0,2 / 0,3.
- *PaliGemma 2:* lệnh "detect boat ; ship ; sailboat ; kayak ; buoy ; person ; swimmer ; floating object" (cú pháp phát
  hiện chuẩn của PaliGemma).
- *Qwen2.5-VL:* "Detect every obstacle on or in the water that a small boat must avoid: boats, ships, sailboats, kayaks,
  buoys, people, swimmers and any other floating object. Ignore the shore, piers, buildings and the sky. Output a JSON list
  where each item is {"bbox_2d": [x1, y1, x2, y2], "label": name}."

Giải mã: không lấy mẫu ngẫu nhiên (greedy), tối đa 256 token (PaliGemma) / 1 024 token (Qwen).

== Quy trình

#figure(
  grid(columns: 9, gutter: 4pt, align: center + horizon,
    bx(rgb("#e7f1fb"))[1. Ảnh\ (Kaggle dataset)], sym.arrow.r,
    bx(rgb("#eef6ec"))[2. `vlm_detect.py`\ trên GPU T4], sym.arrow.r,
    bx(rgb("#fdf3c7"))[3. `boxes.json`\ hộp + thời gian], sym.arrow.r,
    bx(rgb("#fbf0e4"))[4. `boxes_to_mods.py`\ hộp → mask], sym.arrow.r,
    bx(rgb("#efedff"))[5. toolkit MODS\ `eval_mods.py`]),
  caption: [Quy trình so sánh. Bước 2 chạy trên Kaggle; bước 4–5 trên laptop.],
)

+ *Chạy VLM* (`tools/vlm_detect.py`): đọc từng ảnh, gọi mô hình, *đọc lại câu trả lời dạng chữ* thành hộp (PaliGemma: 4 số
  `<loc>` chia 1024 rồi nhân kích thước ảnh; Qwen: tọa độ theo ảnh đã co về bội số 28 → quy đổi về ảnh gốc). Đo *thời gian
  từng ảnh* (đồng bộ GPU trước và sau, không tính thời gian nạp mô hình). Ghi `boxes.json` (hộp + điểm + nhãn) và `raw.jsonl`
  (câu trả lời thô để kiểm tra).
+ *Đổi hộp thành mask:* mọi pixel trong hộp = vật cản, còn lại = nước. Ghi đúng định dạng mask mà toolkit MODS nhận.
+ *Chấm bằng toolkit MODS chính thức* — cùng giao thức đã dùng cho eWaSR-Lite trong bài báo:
  - vật được tính *phát hiện* khi ≥ 50% diện tích hộp nhãn bị dự đoán là vật cản (tiêu chí *phủ*, không phải IoU);
  - *báo sai* = vùng dự đoán vật cản trên mặt nước, không trùng vật nào;
  - *vùng nguy hiểm* = chỉ tính vật trong bán kính 15 m quanh thuyền.
+ *Hai phiên bản* cho PaliGemma/Qwen: *thô* và *đã lọc* (bỏ hộp phủ > 50% ảnh và hộp có nhãn "water/sky/shore/land", vì
  hai mô hình này đôi khi khoanh cả ảnh hoặc gọi mặt nước là vật).

#why[*Có thiệt cho VLM khi đổi hộp thành mask không?* Không. Tiêu chí phủ 50% *có lợi* cho hộp (hộp phủ trọn vật). Kiểm tra
"oracle": tô chính các *hộp nhãn đúng* thành mask rồi chấm bằng cùng công cụ → F1 = 100%, báo sai = 0. Vậy mọi điểm trừ của
VLM là do hộp sai/thiếu, không do cách chấm. Sai số mép nước thì không áp dụng cho VLM (chúng không cho mép nước).]

== Mô phỏng thời gian thực

`tools/make_compare_video.py --realtime`: camera đưa ảnh mới mỗi 1 giây; một mô hình đang bận thì bỏ qua ảnh mới, xong ảnh
cũ mới lấy ảnh mới nhất; mỗi ô luôn vẽ *kết quả mới nhất đã xong* lên ảnh hiện tại, kèm dòng đỏ "khung bao của X s trước".
Thời gian lấy đúng số đo: VLM trên GPU T4, eWaSR-Lite trên Pi 5 + Hailo-8L.

= Kết quả

== Tập con MODS — chỉ số chính

#figure(
  table(columns: (auto, auto, auto, auto, auto, auto, auto),
    [Mô hình], [Precision], [Recall], [*F1*], [F1 vùng nguy hiểm], [Báo sai], [Thời gian/ảnh],
    hl[*eWaSR-Lite INT8* (Pi 5 + Hailo-8L)], hl[98,3], hl[88,2], hl[*92,9*], hl[*87,5*], hl[102], hl[*0,044 s*],
    [OWLv2, ngưỡng 0,1], [73,1], [99,1], [84,1], [27,4], [2 404], [0,59 s (T4)],
    [OWLv2, ngưỡng 0,2], [89,8], [94,3], [92,0], [59,6], [706], [0,59 s],
    [OWLv2, ngưỡng 0,3], [94,9], [71,9], [81,8], [76,6], [253], [0,59 s],
    [PaliGemma 2 (thô / lọc)], [91,2 / 93,2], [63,1 / 55,2], [74,6 / 69,3], [67,3 / 69,8], [401 / 263], [3,0 s],
    [Qwen2.5-VL (thô / lọc)], [88,0 / 96,3], [59,8 / 45,7], [71,2 / 61,9], [49,6 / 60,8], [538 / 116], [12,9 s],
    [_Tham khảo: eWaSR trọng số công bố, INT8_], [98,7], [85,9], [91,9], [90,4], [73], [0,046 s],
  ),
  caption: [MODS, 12 sequence, 1 161 khung, 8 183 vật cản; toolkit chính thức. Thời gian VLM không tính nạp mô hình.],
)

*Đọc bảng:*
- *OWLv2 ngưỡng 0,2* có F1 toàn bộ gần eWaSR-Lite (92,0 so với 92,9) nhờ recall cao, nhưng *báo sai gấp 7 lần* (706 so với
  102) và ở *vùng nguy hiểm* chỉ 59,6 (so với 87,5): vật gần thuyền to, bị cắt ở mép ảnh, hoặc dính bờ — hộp của OWLv2
  lệch/thiếu; còn các hộp nhầm (bóng phản chiếu, sóng) lại rơi đúng vùng gần thuyền. Không có ngưỡng nào tốt đồng thời
  cả hai: tăng ngưỡng lên 0,3 thì vùng nguy hiểm 76,6 nhưng F1 toàn bộ tụt 81,8.
- *PaliGemma 2, Qwen2.5-VL* kém ở mọi chỉ số: bỏ sót 37–54% vật (recall 46–63%); Qwen hay trả "không có vật" hoặc khoanh
  cả bờ.
- *Tốc độ:* eWaSR-Lite trên Pi nhanh hơn OWLv2 *13 lần*, PaliGemma *68 lần*, Qwen *290 lần* — trong khi VLM chạy trên GPU
  máy chủ (T4, 70 W) còn eWaSR-Lite chạy trên máy nhúng ~150 USD.

== LaRS val

#figure(
  table(columns: (auto, auto, auto),
    [Mô hình (recall / % nước bị báo vật cản / vùng báo sai mỗi ảnh)], [Sông, hồ (79 ảnh)], [Biển (119 ảnh)],
    [eWaSR-Lite, huấn luyện MaSTr1325], [96,5 / 19,2 / 5,37], [80,0 / 3,6 / 2,34],
    hl[eWaSR-Lite, huấn luyện LaRS], hl[85,2 / 1,6 / 0,65], hl[77,2 / 0,8 / 0,29],
    [OWLv2, ngưỡng 0,2], [85,9 / 5,5 / 0,38], [92,9 / 3,1 / 0,20],
    [PaliGemma 2], [44,4 / 6,6 / 0,00], [48,1 / 6,5 / 0,03],
  ),
  caption: [LaRS val (giao thức nội bộ). Qwen2.5-VL không chạy được ở lượt đầu (hết bộ nhớ GPU với ảnh LaRS lớn) nên không có số.],
)
OWLv2 làm tốt trên LaRS (ảnh có thuyền to, rõ). Đây là điểm cần nói thẳng: *trên ảnh "dễ", OWLv2 phát hiện vật tốt*. Nhưng
vẫn chậm 13 lần và không chạy trên Hailo; ở MODS (camera thấp, vật gần, nhiều sóng) thì kém hẳn ở vùng nguy hiểm.

== Hình minh họa

#figure(image("img/mods.jpg", width: 100%),
  caption: [MODS, cùng một khung: eWaSR-Lite (mask: vàng vật cản, xanh nước) so với hộp của OWLv2, PaliGemma 2, Qwen2.5-VL.])

#figure(image("img/mods_realtime.jpg", width: 100%),
  caption: [Mô phỏng thời gian thực (ảnh mới mỗi 1 s). eWaSR-Lite luôn cập nhật; hộp của PaliGemma 2 là của *4 s trước*, của Qwen2.5-VL là của *15 s trước* — vẽ lên cảnh đã thay đổi.])

#figure(image("img/tampere.jpg", width: 100%),
  caption: [Dữ liệu ngoài Tampere (camera trong thuyền): OWLv2 và PaliGemma 2 khoanh cả thân thuyền của chính mình; Qwen2.5-VL không thấy vật nào ở 231/319 ảnh demo.])

Video đầy đủ (thư mục `results/demo/`): `compare_vlm_mods.mp4`, `compare_vlm_mods_realtime.mp4` (MODS),
`compare_vlm_tampere.mp4`, `compare_vlm_rosebud.mp4`, `compare_vlm_larstest.mp4` (dữ liệu ngoài).

= Kết luận và đề xuất

+ *VLM gọi được tên vật* — điểm mạnh thật, eWaSR-Lite không có.
+ *Không chính xác hơn ở chỗ quan trọng cho tránh va chạm:* vùng nguy hiểm 49,6–76,6 so với 87,5.
+ *Ảnh hưởng FPS rất lớn:* 0,59–12,9 s/ảnh trên GPU máy chủ, so với 0,044 s/ảnh của eWaSR-Lite trên Pi. Với thuyền 2 m/s,
  Qwen xử lý xong một ảnh thì thuyền đã đi 26 m — quá vùng nguy hiểm 15 m. Hailo-8L không chạy được các VLM này (quá lớn,
  dùng phép sinh chữ tự hồi quy và attention lớn mà chip INT8 không hỗ trợ); chạy trên CPU Pi còn chậm hơn GPU hàng chục lần.
+ *Đề xuất kiến trúc kết hợp:* eWaSR-Lite trên Hailo-8L xử lý *mọi khung* để tránh va chạm; VLM chạy *vài giây một lần* (trên
  máy mạnh hơn hoặc trên bờ) để gọi tên vật, ghi nhật ký, báo cáo. Hai mô hình bổ sung nhau, không thay thế nhau.

*Hạn chế của so sánh:* chỉ thử VLM ≤ 4 tỉ tham số và không tinh chỉnh (zero-shot); câu lệnh có thể tối ưu thêm; thời gian VLM
đo trên GPU T4 chứ không trên Pi. Tất cả các hạn chế này đều *nghiêng về có lợi cho VLM* (mô hình lớn hơn chậm hơn; Pi
chậm hơn T4), nên kết luận về tốc độ không đổi.

= Cách tự chạy lại

== Chạy VLM trên Kaggle

+ Tạo dataset Kaggle (Private) chứa ảnh: tập con MODS (`mods-vlm-subset`) hoặc thư mục ảnh bất kỳ (`vlm-demo-images`).
+ Sửa `configs/kaggle_run.yaml` trong repo, mỗi mô hình một run:
  ```yaml
  runs:
    - name: vlm_owlv2                 # MODS (mặc định: data: mods)
      kind: vlm
      model: owlv2
    - name: vlm_paligemma2_demo       # thư mục ảnh bất kỳ
      kind: vlm
      model: paligemma2
      model_glob: "**/paligemma2-3b-mix-448/*"   # Kaggle Models (cần Add Input)
      data: images
      images_glob: "**/vlm-demo-images"
    - name: vlm_qwen25vl_lars         # LaRS val
      kind: vlm
      model: qwen25vl
      data: lars
  ```
+ `python tools/smoke_test.py` → PASS; commit, merge vào `main`, `git push`.
+ Kaggle → notebook `wars-train` → *Edit* → *Input*: thêm dataset ảnh (và *PaliGemma 2* nếu chạy PaliGemma) → Settings:
  *GPU T4 x2*, Internet *On* → *Save Version → Save & Run All (Commit)*. Hai GPU chạy song song hai mô hình. Runner tự cài
  `transformers ≥ 4.49`.
+ Xong ("Version N of N", log cuối `KAGGLE_RUN_STATUS: ok`) → *Output → Download* → giải nén vào `~/Downloads/results_XX`.
  Mỗi run: `runs/<tên>/boxes.json`, `raw.jsonl`, `train.log`.

== Chạy VLM trên máy có GPU (không qua Kaggle)

```bash
pip install "transformers>=4.49" accelerate torch
python tools/vlm_detect.py --model owlv2 --mods-root ~/datasets/mods \
  --sequences-file configs/mods_vlm_subset.txt --out out/owlv2
python tools/vlm_detect.py --model qwen25vl --images <thư mục ảnh> --out out/qwen --limit 5   # thử 5 ảnh
# PaliGemma 2: chấp nhận giấy phép Gemma trên Hugging Face, hoặc dùng bản Kaggle Models (--model-path)
```
Script chạy tiếp được: ảnh đã có trong `boxes.json` được bỏ qua. Định dạng `boxes.json`:
```json
{"meta": {"model": "owlv2", "device": "Tesla T4", "seconds_per_image": [0.61, 0.58, ...]},
 "frames": {"<sequence>/<khung>": [[x1, y1, x2, y2, điểm, "nhãn"], ...]}}
```

== Chấm điểm trên laptop

```bash
source .venv/bin/activate
# một mô hình, một ngưỡng
python tools/boxes_to_mods.py --boxes ~/Downloads/results_VLM/runs/vlm_owlv2/boxes.json \
  --score-thr 0.2 --out preds/mods_vlm/vlm_owlv2_t0.2
python tools/eval_mods.py --pred preds/mods_vlm/vlm_owlv2_t0.2 --mods-root ~/datasets/mods \
  --sequences $(cat configs/mods_vlm_subset.txt) \
  --out-json results/mods_vlm/vlm_owlv2_t0.2.json --stats
# hoặc chấm hàng loạt bản thô và bản lọc:
D=~/Downloads/results_VLM/runs MODELS="vlm_paligemma2 vlm_qwen25vl vlm_owlv2" THR=0.2 \
  tools/score_vlm.sh
# LaRS: --images-dir ghi mask mã lớp, chấm bằng eval_lars.py
python tools/boxes_to_mods.py --boxes ~/Downloads/results_VLM3/runs/vlm_owlv2_lars/boxes.json \
  --score-thr 0.2 --images-dir ~/datasets/lars/val/images --out preds/lars_vlm/owlv2
python tools/eval_lars.py --pred-masks preds/lars_vlm/owlv2 --scene river_like
```

== Dựng video so sánh

```bash
D=~/Downloads/results_VLM/runs
python tools/make_compare_video.py --seq kope103-00036460-00039500 \
  --mask-dir preds/mods/e7_ewasr_h_lite_c64noeqmax_int8 \
  --boxes "OWLv2=$D/vlm_owlv2/boxes.json:0.2" \
          "PaliGemma 2=$D/vlm_paligemma2/boxes.json" \
          "Qwen2.5-VL-3B=$D/vlm_qwen25vl/boxes.json" \
  --out results/demo/compare_vlm_mods.mp4
# thêm --realtime --fps 2 để mô phỏng thời gian thực
# ảnh rời (dữ liệu ngoài): --images-dir <ảnh> --mask-dir <mask eWaSR-Lite> --hold 3 --fps 2, ví dụ:
runs/vlm_demo_videos.sh tampere preds/tampere/e7_ewasr_h_lite_lars_int8/masks \
  "INT8 Hailo-8L · Pi 5: 0.045 s/anh" "Tampere"
```

= Câu hỏi thầy có thể hỏi

*Thử VLM lớn hơn (7B, 72B) có chính xác hơn không?* Có thể chính xác hơn, nhưng chậm hơn nhiều lần (Qwen 3B đã 12,9 s/ảnh
trên T4) và càng không chạy được trên thiết bị nhúng. Với bài toán tránh va chạm thời gian thực, hướng này đi ngược.

*Tinh chỉnh (fine-tune) VLM trên dữ liệu hàng hải?* Cải thiện được độ chính xác, nhưng không giải quyết tốc độ (vẫn sinh chữ
từng token). Một hướng hợp lý hơn: dùng VLM *gán nhãn tự động* để tạo thêm dữ liệu huấn luyện cho eWaSR-Lite.

*Sao không dùng VLM chỉ để kiểm tra lại vùng nghi ngờ?* Hợp lý — đúng là kiến trúc kết hợp đề xuất ở mục 5: eWaSR-Lite chạy
liên tục, VLM được gọi thỉnh thoảng cho vùng/khung cần gọi tên.

*OWLv2 trên LaRS recall cao hơn eWaSR-Lite?* Đúng ở cảnh biển (92,9 so với 77,2). Nhưng recall cao đi kèm báo sai gấp 7 lần ở
MODS, vùng nguy hiểm kém, và chậm 13 lần. eWaSR-Lite còn cho *mặt nước đi được* — thứ detector hộp không cho.

*Đo thời gian VLM trên Pi?* Chưa đo; trên CPU Pi 5 VLM 3B ước tính hàng chục giây đến vài phút mỗi ảnh. Có thể đo OWLv2 (nhỏ
nhất) trên Pi nếu thầy cần con số cụ thể.
