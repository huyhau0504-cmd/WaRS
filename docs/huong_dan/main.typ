// Hướng dẫn chi tiết đề tài WaRS — dựng PDF:
//   <venv có typst>/bin/python docs/huong_dan/build.py   → docs/huong_dan/Huong_dan_WaRS.pdf
#set document(title: "Hướng dẫn chi tiết đề tài WaRS: từ CNN đến eWaSR-Lite trên Raspberry Pi 5 + Hailo-8L")
#set page(paper: "a4", margin: (x: 2.2cm, top: 2.4cm, bottom: 2.2cm),
  header: context {
    if counter(page).get().first() > 2 [
      #set text(8.5pt, fill: luma(110))
      Hướng dẫn chi tiết đề tài WaRS #h(1fr) eWaSR-Lite · Raspberry Pi 5 + Hailo-8L
      #v(-4pt) #line(length: 100%, stroke: 0.4pt + luma(190))
    ]
  },
  numbering: "1")
#set text(font: ("Liberation Serif", "DejaVu Serif"), size: 11pt, lang: "vi")
#set par(justify: true, leading: 0.68em, spacing: 0.95em)
#set heading(numbering: "1.1.")
#show heading: set text(font: ("Noto Sans", "DejaVu Sans"), fill: rgb("#0b4f6c"))
#show heading.where(level: 1): it => { pagebreak(weak: true); v(0.6em); text(18pt, it); v(0.4em) }
#show heading.where(level: 2): set text(13.5pt)
#show heading.where(level: 3): set text(11.5pt)
#show raw.where(block: true): it => block(fill: rgb("#f4f2ee"), inset: 8pt, radius: 4pt, width: 100%,
  text(8.6pt, it))
#show raw.where(block: false): it => box(fill: rgb("#f1efe9"), inset: (x: 2pt), outset: (y: 2pt), radius: 2pt,
  text(9.2pt, it))
#show figure.caption: set text(9.5pt)
#set figure(gap: 0.7em)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: 0.5pt + luma(170), inset: 5pt)
#show table: set text(9.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#set math.equation(numbering: "(1)")
#set list(indent: 0.6em)
#set enum(indent: 0.6em)

#import "lib.typ": *

// ---------- Trang bìa ----------
#page(numbering: none, header: none)[
  #v(3cm)
  #align(center)[
    #text(13pt, fill: luma(90), font: "Noto Sans")[ĐỒ ÁN · BÀI BÁO · TÀI LIỆU TỰ HỌC]
    #v(0.8cm)
    #text(26pt, weight: "bold", font: "Noto Sans", fill: rgb("#0b4f6c"))[Hướng dẫn chi tiết\ đề tài WaRS]
    #v(0.5cm)
    #text(15pt)[Phân đoạn vật cản trên mặt nước cho thuyền không người lái\ chạy thời gian thực trên Raspberry Pi 5 + Hailo-8L]
    #v(1.2cm)
    #box(width: 85%, align(left, text(11pt)[
      Tài liệu này dẫn người đọc chỉ biết ANN/CNN cơ bản đi qua *toàn bộ* đề tài:
      - lý thuyết nền tảng, công thức và ví dụ tính tay;
      - kiến trúc WaSR → eWaSR → *eWaSR-Lite* từng khối, kèm kích thước tensor và số tham số;
      - vì sao chọn hướng này, so sánh với YOLO, SegFormer, mô hình thị giác–ngôn ngữ (VLM);
      - huấn luyện (Kaggle), lượng tử hóa INT8 và biên dịch cho Hailo-8L, chạy trên Pi;
      - cách đánh giá: MODS, LaRS, Tampere-WaterSeg, ROSEBUD; đọc và diễn giải kết quả;
      - từng lệnh để tự làm lại mọi thí nghiệm, xử lý lỗi, câu hỏi phản biện thường gặp.
    ]))
    #v(1fr)
    #text(10pt, fill: luma(100))[Repo: `~/WaRS` (riêng tư) · mã công khai: github.com/huyhau0504-cmd/ewasr-lite\
      Cập nhật: 12/2026]
  ]
]

#page(numbering: none, header: none)[
  #outline(title: [Mục lục], depth: 2, indent: auto)
]
#counter(page).update(1)

#include "ch01_tong_quan.typ"
#include "ch02_nen_tang.typ"
#include "ch03_attention.typ"
#include "ch04_kien_truc.typ"
#include "ch05_huan_luyen.typ"
#include "ch06_luong_tu.typ"
#include "ch07_danh_gia.typ"
#include "ch08_ket_qua.typ"
#include "ch09_so_sanh.typ"
#include "ch10_code.typ"
#include "ch11_thuc_hanh.typ"
#include "ch12_phu_luc.typ"
