#import "lib.typ": *

= Nền tảng: từ nơ-ron đến mạng phân đoạn ảnh

Chương này ôn lại từ đầu những gì cần để hiểu eWaSR. Nếu đã chắc ANN/CNN, có thể đọc lướt mục 2.1–2.3 và dừng lâu ở
2.5–2.8.

== Nơ-ron nhân tạo và mạng ANN

Một *nơ-ron* nhận vector đầu vào $bold(x) = (x_1, dots, x_n)$, nhân với trọng số, cộng độ lệch (bias), rồi đưa qua
*hàm kích hoạt* $phi$:
$ y = phi(sum_(i=1)^n w_i x_i + b) = phi(bold(w)^top bold(x) + b). $ <eq-neuron>

Hàm kích hoạt hay dùng:
$ "ReLU"(z) = max(0, z), quad "ReLU6"(z) = min(max(0, z), 6), quad sigma(z) = 1 / (1 + e^(-z)). $

- *ReLU*: rẻ, không bão hòa ở phía dương; là hàm chính trong ResNet.
- *ReLU6*: như ReLU nhưng chặn trên ở 6. Miền giá trị bị chặn nên *dễ lượng tử hóa INT8* (chương 6). eWaSR dùng ở đầu
  phân đoạn.
- *Sigmoid* $sigma$: nén về khoảng $(0, 1)$; dùng làm *cổng* ("cho qua bao nhiêu phần trăm") trong các khối chú ý.

*Ví dụ tính tay.* $bold(x) = (1, 2)$, $bold(w) = (0.5, -1)$, $b = 0.2$: $z = 0.5 dot 1 - 1 dot 2 + 0.2 = -1.3$, nên
$"ReLU"(z) = 0$ và $sigma(z) approx 0.214$.

Xếp nhiều nơ-ron thành *lớp*, nhiều lớp thành *mạng* (ANN, MLP). Một lớp kết nối đầy đủ (fully connected) từ $n$ lên
$m$ nơ-ron có $n m + m$ tham số.

== Học là gì: hàm mất mát, đạo hàm, lan truyền ngược

Mạng có tham số $theta$ (mọi $w$, $b$). Với ảnh $x$ và nhãn đúng $y$, *hàm mất mát* $cal(L)(theta)$ đo mạng sai bao
nhiêu. Huấn luyện là tìm $theta$ làm $cal(L)$ nhỏ, bằng cách đi ngược hướng đạo hàm (*gradient descent*):
$ theta arrow.l theta - eta thin (partial cal(L)) / (partial theta), $ <eq-gd>
với $eta$ là *tốc độ học* (learning rate). Đạo hàm của mọi tham số được tính tự động bằng *lan truyền ngược*
(backpropagation, quy tắc dây chuyền) — PyTorch làm việc này khi gọi `loss.backward()`.

Trong thực tế mỗi bước chỉ dùng một *batch* (vài ảnh), nên gọi là SGD (stochastic gradient descent). Một *epoch* là
một lượt đi hết tập huấn luyện. eWaSR dùng *RMSprop* (mục 5.4), một biến thể của SGD tự điều chỉnh bước cho từng tham số.

#note[*Overfitting* (học thuộc): mạng rất đúng trên ảnh huấn luyện nhưng sai trên ảnh mới. Cách chống: thêm dữ liệu,
*augmentation* (biến đổi ảnh ngẫu nhiên), dừng sớm, và *luôn đánh giá trên dữ liệu mạng chưa thấy* (MODS, ROSEBUD…).]

== Tích chập (CNN)

Ảnh có hàng trăm nghìn pixel; nối đầy đủ mọi pixel vào mọi nơ-ron thì quá nhiều tham số. *Tích chập* dùng một bộ lọc
nhỏ $k times k$ (thường $3 times 3$) trượt trên ảnh; cùng bộ trọng số được dùng lại ở mọi vị trí. Với ảnh $C$ kênh
vào (RGB: $C = 3$), kênh ra thứ $o$ tại vị trí $(i, j)$:
$ y_o (i, j) = b_o + sum_(c=1)^C sum_(u, v) w_(o,c)(u, v) thin x_c (i + u, j + v). $ <eq-conv>

*Ví dụ tính tay* (1 kênh, bộ lọc phát hiện cạnh dọc):
#grid(columns: (1fr, 1fr, 1fr), align: center,
  [Vùng ảnh $3 times 3$ \ $mat(10, 10, 80; 10, 10, 80; 10, 10, 80)$],
  [Bộ lọc \ $mat(-1, 0, 1; -1, 0, 1; -1, 0, 1)$],
  [Kết quả \ $3 dot (80 - 10) = 210$ \ (cạnh mạnh)],
)
Ở vùng ảnh đồng màu, kết quả bằng 0. Mạng *tự học* các bộ lọc như vậy thay vì ta thiết kế tay.

*Kích thước đầu ra.* Ảnh rộng $W$, bộ lọc $k$, đệm (padding) $p$, bước (stride) $s$:
$ W_"ra" = floor((W + 2p - k) / s) + 1. $ <eq-convsize>
Ví dụ $W = 512$, $k = 3$, $p = 1$, $s = 2$: $W_"ra" = floor(511 / 2) + 1 = 256$ — tức *giảm một nửa*.

*Số tham số* của một lớp tích chập $C_"vào" arrow C_"ra"$, bộ lọc $k times k$: $C_"ra" (C_"vào" k^2 + 1)$. Ví dụ
$256 arrow 256$, $3 times 3$: $256 dot (256 dot 9 + 1) = 590 080$ tham số.

=== Các loại tích chập dùng trong đề tài

#figure(
  table(columns: (auto, 1fr, auto),
    [Loại], [Làm gì], [Tham số ($C$ kênh vào/ra)],
    [Tích chập thường $3 times 3$], [mỗi kênh ra nhìn mọi kênh vào trong vùng $3 times 3$], [$9 C^2$],
    [*$1 times 1$ (pointwise)*], [trộn kênh tại *từng pixel*, không nhìn hàng xóm — giống một lớp ANN áp dụng ở mọi pixel], [$C^2$],
    [*Depthwise $3 times 3$*], [mỗi kênh có bộ lọc riêng, *không trộn kênh*], [$9 C$],
  ),
  caption: [Ba loại tích chập. Depthwise + pointwise ("tách được") rẻ hơn tích chập thường khoảng $9$ lần với $C$ lớn.],
)

*Stride* và *pooling* (lấy trung bình/lớn nhất trong ô $2 times 2$) làm ảnh đặc trưng nhỏ đi để mỗi vị trí "nhìn"
được vùng rộng hơn của ảnh gốc (*trường tiếp nhận*, receptive field). Khi nói đặc trưng ở mức "1/8" nghĩa là nó nhỏ hơn
ảnh 8 lần mỗi chiều: ảnh $384 times 512$ → $48 times 64$.

== Chuẩn hóa batch (BatchNorm) và ResNet

*BatchNorm* chuẩn hóa mỗi kênh về trung bình 0, phương sai 1 (theo thống kê trên batch khi huấn luyện), rồi co giãn
bằng hai tham số học được $gamma$, $beta$:
$ "BN"(x) = gamma thin (x - mu) / sqrt(sigma^2 + epsilon) + beta. $ <eq-bn>
Khi suy luận, $mu$, $sigma^2$ là hằng số nên BN là một phép nhân–cộng theo kênh và *gộp được vào tích chập đứng
trước*: chip Hailo không tốn thêm phép tính nào.

*ResNet và đường tắt (residual).* Mạng sâu khó huấn luyện vì gradient yếu dần qua nhiều lớp. ResNet cộng đầu vào vào
đầu ra mỗi khối: $y = x + F(x)$. Khối chỉ cần học phần "điều chỉnh" $F(x)$; nếu không cần gì thêm thì $F approx 0$ và
khối thành phép đồng nhất. *ResNet-18* (18 lớp có trọng số, 11,2 M tham số) là *backbone* (mạng trích đặc trưng) của
eWaSR, đã được huấn luyện sẵn trên ImageNet (1,2 triệu ảnh, 1000 lớp) nên chỉ cần tinh chỉnh.

#figure(
  table(columns: (auto, auto, auto, auto),
    [Tầng ResNet-18], [Kích thước ra (ảnh 384×512)], [Tỉ lệ], [Tên trong eWaSR],
    [conv1 + maxpool], [$64 times 96 times 128$], [1/4], [—],
    [layer1], [$64 times 96 times 128$], [1/4], [`skip1`],
    [layer2], [$128 times 48 times 64$], [1/8], [`skip2`],
    [layer3], [$256 times 24 times 32$], [1/16], [`aux`],
    [layer4], [$512 times 12 times 16$], [1/32], [`out`],
  ),
  caption: [Bốn mức đặc trưng của ResNet-18 mà decoder eWaSR sử dụng.],
)

== Từ phân loại đến phân đoạn

Mạng *phân loại* cho một vector điểm (*logits*) cho cả ảnh. Mạng *phân đoạn* cho một vector 3 logits *tại mỗi
pixel*, theo sơ đồ *encoder–decoder*: encoder (ResNet) thu nhỏ ảnh để hiểu nội dung; decoder phóng lại để đặt nhãn
đúng chỗ.

*Softmax* biến logits $z$ thành xác suất, *argmax* chọn lớp:
$ p_k = e^(z_k) / (sum_j e^(z_j)), quad hat(y) = op("arg max", limits: #true)_k p_k, quad k in {"vật cản", "nước", "trời"}. $ <eq-softmax>

*Ví dụ:* logits tại một pixel $z = (2.0, 0.5, -1.0)$ → $e^z approx (7.39, 1.65, 0.37)$, tổng 9,41 →
$p approx (0.785, 0.175, 0.039)$ → pixel là *vật cản*.

eWaSR xuất logits ở *1/4* độ phân giải ($3 times 96 times 128$). Việc phóng lên kích thước ảnh (nội suy song tuyến,
_bilinear_) và argmax làm trên CPU của Pi, vì đó là việc tốn băng thông chứ không tốn tính toán; làm trên chip sẽ
phải truyền dữ liệu ra nhiều gấp 16 lần.

#why[Phải *phóng logits rồi mới argmax* (không phải argmax rồi phóng mask): nội suy trên logits cho biên mượt và đúng hơn,
vì giá trị liên tục; nội suy trên nhãn rời rạc tạo biên răng cưa.]

== Đọc kích thước tensor: một bài tập nhỏ

Ảnh vào $3 times 384 times 512$. Sau conv1 ($7 times 7$, stride 2) và maxpool (stride 2): chia 4 → $64 times 96
times 128$. layer2 (stride 2) → $128 times 48 times 64$. layer3 → $256 times 24 times 32$. layer4 → $512 times 12
times 16$. Đây là lý do *$H$, $W$ phải chia hết cho 32* (và thực tế cho 64 vì eWaSR còn gộp thêm một lần nữa, mục 4.3):
$384 = 6 dot 64$, $512 = 8 dot 64$.
