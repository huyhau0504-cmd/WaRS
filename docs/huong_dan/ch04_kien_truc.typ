#import "lib.typ": *

= Kiến trúc: WaSR → eWaSR → eWaSR-Lite

== Lịch sử ngắn

#figure(
  table(columns: (auto, auto, 1fr, 1fr),
    [Mô hình], [Năm], [Ý chính], [Hạn chế],
    [WaSR (Bovcon & Kristan, IEEE T-Cybernetics)], [2022],
      [ResNet-101 + decoder có ARM/FFM; *separation loss* tách đặc trưng nước–vật cản; có thể dùng IMU],
      [nặng (~11 ảnh/giây trên GPU máy bàn), không chạy được trên thiết bị nhúng],
    [eWaSR (Teršek và cộng sự, Sensors)], [2023],
      [ResNet-18 + decoder kiểu TopFormer; nhanh gấp ~10 lần WaSR, độ chính xác gần như giữ nguyên trên MODS],
      [thiết kế cho thiết bị OAK-D (~5,5 ảnh/giây); có phép Reduce theo kênh; 60 M tham số],
    [*eWaSR-Lite* (đề tài)], [2026],
      [bỏ 5/6 MLP thừa + thay khối `S` bằng `D`; tối ưu cho Hailo-8L INT8],
      [vẫn kế thừa backbone ResNet-18],
  ),
  caption: [Ba thế hệ mô hình.],
)

== Sơ đồ tổng thể và kích thước tensor

#figure(image("/paper/figs/arch.png", width: 100%),
  caption: [Sơ đồ eWaSR-Lite. Ô vàng: thay đổi so với eWaSR; ô nét đứt: MLP đã bỏ. Phóng to và argmax làm trên CPU của Pi.])

```
ảnh 3×384×512 (đã chuẩn hóa ImageNet)
 └─ ResNet-18 (backbone, 11,2 M tham số)
     ├─ layer1 → skip1  64×96×128   (1/4)
     ├─ layer2 → skip2 128×48×64    (1/8)  ──► enricher "DD" (2 khối MetaFormer)
     ├─ layer3 → aux   256×24×32    (1/16) ──► separation loss (chỉ khi huấn luyện)
     └─ layer4 → out   512×12×16    (1/32)
 PPA: AvgPool cả 4 mức về 6×8 (1/64), nối kênh → tokens 960×6×8 (64+128+256+512 = 960)
 Feature mixer "CCCCDD": 6 khối MetaFormer trên 48 token (chỉ khối 0 có MLP ở bản Lite)
 Tách tokens theo kênh [512 | 256 | 128 | 64] → SIM1..4 (mỗi SIM ra 256 kênh)
 Cộng 4 nhánh sau khi phóng bilinear về 1/4 → 256×96×128
 SegHead: 1×1 → BN → ReLU6 → 1×1 → logits 3×96×128
 (ngoài mạng, trên CPU) phóng bilinear lên kích thước ảnh → argmax → mask
```

== Pyramid Pool Aggregation (PPA)

Đưa 4 mức đặc trưng về cùng lưới $6 times 8$ bằng *AvgPool* (kernel = stride = 2, 4, 8, 16) rồi nối theo kênh:
$ T = "concat"_k ("AvgPool"_(s_k) (f_k)), quad f_k in {"out", "aux", "skip2", "skip1"}. $
- *Vì sao:* gom thông tin đa tỉ lệ vào lưới nhỏ để các khối "toàn cục" phía sau rẻ.
- *Điểm yếu:* mỗi token đại diện $64 times 64$ pixel — vật nhỏ bị "trung bình hóa"; chi tiết nhỏ phải đi qua nhánh cục
  bộ của SIM.
- *Lưu ý cho Hailo:* code dùng AvgPool *kernel cố định* (hàm `_pool_to`) thay vì adaptive pooling để ONNX có shape tĩnh
  mà trình biên dịch Hailo hiểu được.

== Ba loại token mixer: C, S, D

Mọi mixer có dạng *cổng × đầu vào*: $y = A(x) dot.o x$, trong đó $A(x)$ là bản đồ "cho qua bao nhiêu" trong $(0, 1)$.

*C — chú ý theo kênh (ARM).* Lấy trung bình toàn ảnh mỗi kênh (GAP), qua conv $1 times 1$, BN, sigmoid:
$ A_C (x) = sigma("BN"(W dot "GAP"(x))) in RR^(C times 1 times 1). $
Chọn *kênh nào* quan trọng (ví dụ ảnh nhiều nước thì tăng các kênh "nhận ra nước"); không biết *ở đâu*.

*S — chú ý theo vị trí, bản gốc eWaSR.* Lấy trung bình và lớn nhất *theo trục kênh* tại mỗi vị trí, ghép lại, conv
$3 times 3$, sigmoid:
$ A_S (x) = sigma(k_(3 times 3) * [op("mean")_c x; max_c x]) in RR^(1 times H times W). $
Rất rẻ (18 tham số) nhưng sinh phép *ReduceMean/ReduceMax theo trục kênh* — loại phép mà bộ tăng tốc dataflow như Hailo
hỗ trợ kém (có thể phải đẩy ra CPU, làm vỡ đồ thị).

*D — chú ý theo vị trí, đề tài đề xuất.* Tích chập depthwise $3 times 3$ từng kênh, BN, rồi conv $1 times 1$ gộp $C$ kênh
về 1, sigmoid:
$ A_D (x) = sigma(sum_c w_c "BN"(k_c * x_c) + b) in RR^(1 times H times W). $
- Nếu $w_c = 1 \/ C$ và $k_c$ là đồng nhất, $D$ chính là nhánh "mean" của $S$. Vậy $D$ *bao hàm* $S$ (trừ nhánh max) và
  còn *học được* kênh nào quan trọng.
- Chỉ gồm Conv, BN, Sigmoid — mọi phép đều chạy tốt trên Hailo. Tham số: $10 C + 1$ (khoảng 11 nghìn với $C = 960$).
- Rủi ro: mất nhánh max (đỉnh mạnh ở vài kênh có thể bị pha loãng) — đã kiểm tra bằng recall theo kích thước vật trên MODS:
  không thấy suy giảm.

== Khối MetaFormer trong eWaSR và *bản Lite*

eWaSR có *6 khối* MetaFormer nối tiếp trên 48 token (chuỗi mixer `CCCCSS`) và 2 khối trên `skip2` (enricher `SS`).
Mỗi khối feature mixer có một MLP $960 arrow 3840 arrow 960$ ≈ 7,4 M tham số.

#figure(
  table(columns: (1.4fr, 1fr, 1fr, 1fr),
    [Phần], [eWaSR (E1)], [*eWaSR-Lite (E7)*], [Ghi chú],
    [Backbone ResNet-18], [11,2 M], [11,2 M], [giữ nguyên],
    [6 MLP của feature mixer], [44,3 M (6 × 7,38)], [*7,4 M* (chỉ khối 0)], [bỏ 5 MLP = −36,9 M],
    [Mixer C/S/D, enricher, SIM, head], [≈ 4,8 M], [≈ 4,8 M], [D thêm ≈ 0,02 M],
    [*Tổng*], [*60,3 M*], [*23,4 M*], [−61%],
    [Phép tính (GMAC)], [12,0], [10,2], [−15%],
  ),
  caption: [Tham số bị chi phối bởi MLP: 80% trọng số chỉ phục vụ khoảng 18% phép tính.],
)

#why[Trên Hailo-8L, toàn bộ trọng số phải nằm trong bộ nhớ trên chip. Mạng không vừa thì bị cắt thành nhiều *context*
(đoạn), mỗi khung hình phải nạp lần lượt từng đoạn — tốn thời gian. eWaSR 60 M tham số cần 8 context; bản Lite 23 M cần 4,
nên nhanh gần gấp đôi (17,5 → 29,7 ảnh/giây trên chip) dù phép tính chỉ giảm 15%.]

=== Tại sao dám bỏ MLP? Bằng chứng từ trọng số công bố

Mở file trọng số công bố `weights/ewasr_resnet18.pth` và in trung bình $|gamma_2|$ của 6 khối feature mixer:

#figure(
  table(columns: 7,
    [Khối], [0], [1], [2], [3], [4], [5],
    [$overline(|gamma_2|)$ trọng số công bố], [$approx 10^(-2)$], hl[$3.6 dot 10^(-40)$], hl[$approx 10^(-40)$], hl[$approx 10^(-40)$], hl[$approx 10^(-40)$], hl[$approx 10^(-40)$],
  ),
  caption: [Layer scale $gamma_2$ của 6 khối. $10^(-40)$ nhỏ hơn số nhỏ nhất float32 biểu diễn bình thường được ($1.2 dot 10^(-38)$) — tức nhánh MLP nhân với 0.],
)

Vì $gamma_2 approx 0$, đóng góp của MLP khối 1–5 vào đầu ra bằng 0: chúng đã *chết* trong lần huấn luyện gốc. Bỏ chúng
đi, mạng tính ra *đúng hệt* kết quả cũ (đã kiểm tra: nạp trọng số công bố vào kiến trúc Lite cho MODS F1 vùng nguy hiểm
đúng 90,3, y như bản đầy đủ).

*Vì sao tác giả không bỏ?* Họ thiết kế 6 khối giống nhau theo khuôn MetaFormer; các MLP "tự chết" trong quá trình học
(một giả thuyết: weight decay kéo $gamma_2$ dần về 0 khi gradient quá nhỏ so với hằng số $epsilon$ của RMSprop), nên trên
OAK-D chúng không làm sai kết quả, chỉ tốn chỗ. Không ai kiểm tra $gamma_2$ cho đến khi mô hình gặp chip có giới hạn bộ nhớ.

*Vì sao không dùng thẳng trọng số công bố?* Vì mọi ứng dụng mới (sông Việt Nam, LaRS…) đều phải *huấn luyện lại*. Khi
huấn luyện lại — kể cả theo đúng công thức của tác giả (thí nghiệm T03: không AMP, batch 16, tối đa 200 epoch, dừng
sớm 20) — MLP *không chết* ($gamma_2 approx 1.1$–$1.7 dot 10^(-2)$), mô hình lại 8 context và INT8 dễ sập. Bỏ MLP *bằng thiết
kế* là cách duy nhất chắc chắn.

== Semantic Injection Module (SIM)

SIM đưa ngữ cảnh toàn cục $g$ (phần token tương ứng, phóng lên bằng *nearest*) trở lại đặc trưng cục bộ $l$:
$ "SIM"(l, g) = "BN"(W_l l) dot.o sigma("BN"(W_a arrow.t g)) + "BN"(W_g arrow.t g). $
Ngữ cảnh vừa *điều biến* (cổng sigmoid) vừa được *cộng* vào. Chi tiết vị trí đến từ $l$, ngữ nghĩa đến từ $g$.
4 SIM ứng với 4 mức (1/32, 1/16, 1/8, 1/4); mỗi SIM ra 256 kênh, phóng bilinear về 1/4 rồi cộng lại.

== Đầu phân đoạn

$ F = sum_(k=1)^4 arrow.t_"bilinear" "SIM"_k, quad "logits" = W_2 "ReLU6"("BN"(W_1 F)) in RR^(3 times H\/4 times W\/4). $

== Các biến thể trong đề tài

#figure(
  table(columns: (auto, auto, auto, auto, 1fr),
    [Mã], [Tên code], [Mixer / enricher], [MLP feature mixer], [Mục đích],
    [E1], [`ewasr`], [`CCCCSS` / `SS`], [6/6], [đường cơ sở, nạp được trọng số công bố],
    [E2], [`ewasr_h`], [`CCCCDD` / `DD`], [6/6], [chỉ thay S → D],
    [E6], [`ewasr_lite`], [`CCCCSS` / `SS`], [1/6], [chỉ bỏ MLP],
    hl[*E7*], hl[`ewasr_h_lite`], hl[`CCCCDD` / `DD`], hl[1/6], hl[*eWaSR-Lite, mô hình chính*],
  ),
  caption: [Thiết kế 2 × 2: tách riêng tác dụng của "S → D" và "bỏ MLP".],
)

Kết quả ablation (MODS FP32, F1 / vùng nguy hiểm): E1 92,6/85,8 · E2 91,3/85,5 · E6 92,3/85,0 · E7 92,1/84,7 (seed 0;
trung bình 3 seed của E7 là 92,1/85,5). Cả hai thay đổi đều *không* làm giảm độ chính xác đáng kể; thay đổi về tốc độ
đến chủ yếu từ việc bỏ MLP (8 → 4 context).
