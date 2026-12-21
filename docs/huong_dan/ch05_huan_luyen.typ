#import "lib.typ": *

= Huấn luyện

== Dữ liệu huấn luyện

#figure(
  table(columns: (auto, 1fr, auto, 1fr),
    [Bộ], [Nội dung], [Số ảnh], [Dùng để],
    [MaSTr1325 (Bovcon 2019)], [biển Slovenia, USV nhỏ; nhãn từng pixel: 0 vật cản, 1 nước, 2 trời, 4 không xác định],
      [1 299 train + 26 val], [huấn luyện các mô hình E1–E7 chính],
    [LaRS (Žust 2023)], [hồ, sông, biển khắp thế giới; nhãn từng pixel + từng vật (thuyền, phao, người…)],
      [2 605 train, 198 val, 1 203 test (nhãn ẩn)], [huấn luyện lại cho cảnh sông; LaRS train *đã chứa* MaSTr1325 gán nhãn lại],
  ),
  caption: [Hai bộ dữ liệu huấn luyện.],
)

*Đọc nhãn thành one-hot.* Mỗi pixel thành vector 3 số: vật cản $(1,0,0)$, nước $(0,1,0)$, trời $(0,0,1)$. Pixel "không xác
định" (giá trị 4 ở MaSTr, 255 ở LaRS) thành $(0,0,0)$ — nhân với 0 nên *tự động bị bỏ qua* trong hàm mất mát. Viền đen sinh
ra khi xoay/dịch ảnh (augmentation) cũng được tô 0 nên cũng bị bỏ qua.

*Augmentation* (biến đổi ngẫu nhiên mỗi lần đọc ảnh, giống eWaSR): thu về 384×512; lật ngang; phóng 1–1,3 lần, xoay
±15°, dịch ±6,25% (xác suất 0,7); đổi màu/độ sáng/gamma (0,5); nhiễu Gauss/ISO (0,3). Mục đích: mô hình không học thuộc
ảnh mà học quy luật chung.

*Chuẩn hóa ImageNet:* mỗi kênh trừ trung bình $(123.675, 116.28, 103.53)$ và chia độ lệch chuẩn $(58.395, 57.12,
57.375)$ (thang 0–255) — đúng như khi ResNet-18 được huấn luyện trên ImageNet.

== Hàm mất mát

$ cal(L) = cal(L)_"focal" + lambda thin cal(L)_"sep", quad lambda = 0.01. $

=== Focal loss

Cross-entropy thông thường phạt mỗi pixel $-log p_t$, với $p_t$ là xác suất mô hình gán cho lớp đúng. Ảnh có rất nhiều
pixel nước/trời dễ; chúng lấn át vài pixel vật cản khó. *Focal loss* (Lin và cộng sự, 2017) nhân thêm $(1 - p_t)^gamma$:
$ cal(L)_"focal" = -1 / N sum_"pixel" (1 - p_t)^gamma log p_t, quad gamma = 2. $
*Ví dụ:* pixel dễ $p_t = 0.9$: hệ số $(0.1)^2 = 0.01$ — chỉ còn 1%. Pixel khó $p_t = 0.3$: $(0.7)^2 = 0.49$ — giữ 49%.
Gradient dồn vào biên nước–bờ và vật nhỏ.

=== Separation loss (đặc trưng của WaSR)

Tính trên đặc trưng `aux` (layer3, $256 times 24 times 32$). Gọi $W$ là tập vị trí nước, $O$ là tập vị trí vật cản, $f_(i,c)$
là đặc trưng kênh $c$ tại vị trí $i$:
$ mu_(w,c) = (sum_(i in W) f_(i,c)) / N_w, quad sigma^2_(w,c) = (sum_(i in W) (f_(i,c) - mu_(w,c))^2) / N_w, $
$ cal(L)_"sep" = op("mean")_c (N_o sigma^2_(w,c)) / (sum_(i in O) (f_(i,c) - mu_(w,c))^2 + epsilon). $
*Ý nghĩa:* tử số nhỏ khi đặc trưng nước *co cụm* (phương sai nhỏ); mẫu số lớn khi đặc trưng vật cản *ở xa tâm cụm nước*.
Mô hình học một "khuôn mẫu nước" chặt chẽ; bất cứ thứ gì lệch khỏi khuôn — kể cả vật chưa từng thấy — bị tách ra thành
vật cản.

== Bộ tối ưu và lịch học

*RMSprop* chia bước cập nhật cho căn bậc hai trung bình bình phương gradient gần đây, nên tham số nào gradient lớn thì
bước nhỏ lại:
$ v arrow.l 0.9 thin v + 0.1 thin g^2, quad theta arrow.l theta - eta thin g / (sqrt(v) + epsilon). $
Siêu tham số gốc của WaSR/eWaSR (giữ nguyên):

#figure(
  table(columns: (auto, auto, 1fr),
    [Tham số], [Giá trị], [Lý do],
    [Tốc độ học backbone], [$10^(-6)$], [backbone đã học trên ImageNet, chỉ tinh chỉnh nhẹ],
    [Tốc độ học decoder (trọng số)], [$10^(-5)$ (×10)], [decoder học từ đầu, cần bước lớn hơn],
    [Tốc độ học bias và $gamma$ của decoder], [$2 dot 10^(-5)$ (×20)], [theo bản gốc],
    [Momentum / weight decay], [0,9 / $10^(-6)$], [],
    [Giảm tốc độ học (poly)], [$eta_e = eta_0 (1 - e \/ E)^(0.9)$], [giảm dần về 0 ở epoch cuối],
    [Epoch / batch], [100 / 4], [T4 16 GB; mỗi run 1–4 giờ],
    [AMP (FP16 hỗn hợp)], [bật], [nhanh gấp ~2, ít bộ nhớ; loss vẫn tính FP32],
    [Chọn checkpoint], [mIoU cao nhất trên val], [`best.pth`; cũng lưu `best_val_loss.pth`],
  ),
  caption: [Cấu hình huấn luyện mặc định (`configs/base.yaml`).],
)

#note(title: "Công thức gốc của bài eWaSR (thí nghiệm T03)")[Không AMP, batch 16, tối đa 200 epoch, dừng sớm khi val loss
không giảm sau 20 epoch. Kết quả MODS gần như không đổi (F1 91,9 cho cả E1 và E7) và MLP *vẫn sống* — tức không phải
do công thức của mình mà MLP sống.]

== Đánh giá độ ổn định: nhiều seed

Một lần huấn luyện có thể "may" hoặc "xui" (khởi tạo, thứ tự ảnh). Vì vậy E1 và E7 mỗi bản được huấn luyện *3 lần* với
seed 0, 1, 2 và báo cáo trung bình ± độ lệch chuẩn. Chênh lệch nhỏ hơn độ lệch chuẩn thì *không* được coi là khác biệt.

== Theo dõi $gamma_2$ trong khi học

`tools/train.py` ghi vào `metrics.csv` mỗi epoch giá trị trung bình $|gamma_2|$ và $sqrt(v)$ (trạng thái RMSprop) của
từng khối feature mixer (cột `g2_0..g2_5`, `sqrtv_0..5`). Đồ thị `paper/figs/gamma.png` vẽ từ các cột này: ở mọi lần huấn
luyện lại, $gamma_2$ của khối 1–5 tăng lên khoảng $10^(-2)$ chứ không về 0 như trong trọng số công bố.

#figure(image("/paper/figs/gamma.png", width: 80%),
  caption: [Layer scale $gamma_2$ của các khối feature mixer: trọng số công bố so với các lần huấn luyện lại (hình trong bài báo).])
