#import "lib.typ": *

= Token, attention và MetaFormer

CNN chỉ nhìn một vùng nhỏ quanh mỗi pixel. Nhưng để biết một đốm sáng là *phao* hay *ánh nắng phản chiếu*, hay một
vệt tối là *khúc gỗ* hay *bóng cây*, mô hình cần *ngữ cảnh cả ảnh* (đốm đó nằm trên nước hay trên bờ, có bóng phản chiếu
cân xứng không…). Các khối kiểu Transformer giải quyết việc "nhìn toàn ảnh".

== Token là gì

Cắt đặc trưng thành lưới ô; mỗi ô là một *token* — một vector mô tả vùng đó. Trong eWaSR lưới là $6 times 8 = 48$
token, mỗi token 960 số (kênh), đại diện cho một vùng $64 times 64$ pixel của ảnh $384 times 512$.

#warn(title: "Đừng nhầm")[Token ở đây *khác* token chữ trong mô hình ngôn ngữ (ChatGPT, Qwen). Đây chỉ là tên gọi
một vector đặc trưng của một ô ảnh. eWaSR không có "giới hạn token" hay chi phí theo token như các dịch vụ LLM.]

== Self-attention (Transformer)

Mỗi token tạo ba vector: *truy vấn* $Q$ ("tôi đang tìm gì"), *khóa* $K$ ("tôi chứa gì"), *giá trị* $V$ ("tôi đưa ra gì").
Token $i$ nhìn mọi token $j$, trọng số chú ý theo độ khớp $Q_i dot K_j$:
$ "Attention"(Q, K, V) = "softmax"((Q K^top) / sqrt(d)) V. $ <eq-attn>
Chi phí tăng theo *bình phương* số token ($n^2$). Với 48 token thì rẻ; với ảnh độ phân giải cao (hàng chục nghìn token)
thì đắt, và các phép softmax/matmul lớn này chạy kém trên chip INT8 như Hailo.

== MetaFormer: cấu trúc quan trọng hơn attention

Yu và cộng sự (CVPR 2022) chỉ ra sức mạnh của Transformer nằm nhiều ở *cấu trúc khối* hơn là ở attention. Có thể thay
attention bằng phép trộn rẻ hơn (*token mixer*) mà vẫn tốt. Mỗi khối MetaFormer có hai bước, mỗi bước có đường tắt:
$ bold(x) arrow.l bold(x) + gamma_1 dot.o "Mixer"("BN"(bold(x))), $ <eq-mf1>
$ bold(x) arrow.l bold(x) + gamma_2 dot.o "MLP"("BN"(bold(x))). $ <eq-mf2>

#figure(
  table(columns: (auto, 1fr, 1fr),
    [Thành phần], [Làm gì], [Ví dụ trực quan],
    [Token mixer], [trao đổi thông tin *giữa các vị trí/kênh*], [thấy cả vùng dưới là nước → làm mờ đốm sáng giữa nước],
    [MLP], [biến đổi thông tin *trong từng token*: $960 arrow 3840 arrow 960$ kênh], [kết hợp "tối" + "cạnh đứng" + "trên mặt nước" → "thân thuyền"],
    [$gamma_1, gamma_2$ (layer scale)], [960 hệ số học được, nhân từng kênh vào nhánh], [$gamma_2 approx 0$ thì nhánh MLP coi như *tắt*],
  ),
  caption: [Ba thành phần của một khối MetaFormer.],
)

*Dấu $dot.o$* (Hadamard) là *nhân từng phần tử*: $[2, 3, 4] dot.o [0.5, 1, 0] = [1, 3, 0]$. Ở @eq-mf2, $gamma_2$ có
960 phần tử, nhân vào từng kênh của đầu ra MLP.

*MLP* trong eWaSR là hai tích chập $1 times 1$ (tức một mạng ANN hai lớp áp dụng tại từng token) với ReLU ở giữa:
$ "MLP"(bold(x)) = W_2 "ReLU"(W_1 bold(x) + b_1) + b_2, quad W_1 in RR^(3840 times 960), W_2 in RR^(960 times 3840). $
Số tham số một MLP: $960 dot 3840 + 3840 + 3840 dot 960 + 960 = 7 377 600 approx 7.4$ triệu. Đây là con số then chốt
của đề tài (chương 4).

*Layer scale khởi tạo bằng $10^(-5)$*: lúc mới huấn luyện, mỗi khối gần như là phép đồng nhất ($bold(x) arrow.l bold(x)
+ "rất nhỏ"$), giúp mạng sâu ổn định. Khối nào hữu ích thì $gamma$ lớn dần lên trong quá trình học.

== TopFormer: chỉ "nhìn toàn ảnh" trên lưới nhỏ

TopFormer (Zhang và cộng sự, CVPR 2022) là ý tưởng mà decoder eWaSR mượn:
+ Gom đặc trưng mọi tỉ lệ về *một lưới rất nhỏ* (ở eWaSR là $6 times 8$).
+ Chạy các khối MetaFormer trên lưới nhỏ đó — rẻ vì chỉ có 48 vị trí.
+ "Tiêm" ngữ cảnh toàn cục trở lại từng mức đặc trưng chi tiết (khối SIM, mục 4.6).

Nhờ vậy mạng có ngữ cảnh toàn ảnh mà gần như không tốn phép tính. Nhược điểm (quan trọng cho đề tài): khối MLP rộng
960 kênh có *rất nhiều tham số* dù ít phép tính, và chip Hailo bị giới hạn bởi *bộ nhớ chứa tham số* hơn là phép tính.
