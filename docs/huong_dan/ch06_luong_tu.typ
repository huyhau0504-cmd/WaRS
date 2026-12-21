#import "lib.typ": *

= Lượng tử hóa INT8 và chip Hailo-8L

== Vì sao phải lượng tử hóa

Khi huấn luyện, mọi số là *FP32* (số thực 32 bit). Hailo-8L chỉ tính bằng *INT8* (số nguyên 8 bit, 256 giá trị):
nhỏ hơn 4 lần, phép nhân rẻ hơn nhiều, nên chip 13 TOPS chạy được ở vài watt. Phải đổi mỗi giá trị $x$ thành số nguyên $q$
bằng một *thang đo* $s$ và *điểm 0* $z$:
$ q = "clip"("round"(x \/ s) + z, 0, 255), quad hat(x) = s (q - z), quad s = (x_max - x_min) / 255. $ <eq-quant>
Sai số làm tròn tối đa khoảng $s \/ 2$.

*Ví dụ tính tay.* Một lớp có giá trị trong $[-1, 3]$: $s = 4 \/ 255 approx 0.0157$, $z = round(1 \/ s) = 64$. Giá trị
$x = 0.5$ → $q = round(31.9) + 64 = 96$ → $hat(x) = 0.0157 dot 32 = 0.502$ (sai 0,002). Nếu khoảng $[x_min, x_max]$ bị
một giá trị ngoại lai kéo ra $[-50, 196]$ thì $s approx 0.96$: cả vùng $[0, 1]$ chỉ còn *1 mức* số nguyên — thông tin mất
gần hết.

#warn[Lượng tử hóa không phải "tự động đúng". Khoảng giá trị của từng lớp được ước lượng từ một ít ảnh mẫu; nếu bộ ảnh mẫu
khác đi, khoảng khác đi, kết quả có thể khác rất nhiều. Đó chính là đóng góp C2 của đề tài.]

== Lượng tử hóa sau huấn luyện (PTQ) với ảnh hiệu chỉnh

Không huấn luyện lại. Cho mô hình FP32 chạy qua *64 ảnh hiệu chỉnh* (calibration, lấy từ MaSTr1325), ghi lại khoảng giá
trị $[x_min, x_max]$ của mọi lớp, rồi tính $s$, $z$. Đề tài thử 3 bộ 64 ảnh khác nhau (seed 0, 1, 2) để đo độ nhạy.

*Cross-layer equalization (cân bằng giữa các lớp).* Một kỹ thuật của trình biên dịch: nhân/chia hệ số theo kênh giữa hai
lớp liền nhau để khoảng giá trị đều hơn. Với các MLP có $gamma$ rất nhỏ, kỹ thuật này làm khoảng giá trị *phình* ra (bản
E1 với 1024 ảnh: trùng FP32 87,8% khi bật, 97,0% khi tắt). Giao thức chính thức của đề tài vì vậy là *tắt equalization*.

== Context: vì sao số tham số quyết định tốc độ

Hailo-8L là chip *dataflow*: các lớp của mạng được đặt cố định lên các khối tính toán và bộ nhớ trên chip, dữ liệu chảy
qua như dây chuyền. Nếu trọng số không vừa bộ nhớ trên chip, trình biên dịch *cắt mạng thành nhiều context*. Mỗi khung
hình, chip chạy context 1, nạp trọng số context 2 từ RAM qua PCIe, chạy tiếp… Thời gian chuyển context cộng dồn.

#figure(
  table(columns: (auto, auto, auto, auto, auto),
    [Mô hình], [Tham số], [Context], [FPS trên chip], [Độ trễ chip],
    [E1 eWaSR (tự huấn luyện)], [60,3 M], [8 (7 với vài bộ calib)], [17,5–18,8], [56,1 ms],
    [Trọng số công bố], [60,3 M (MLP chết)], [5 (4 với bộ calib 2)], [28,7], [34,2 ms],
    hl[*E7 eWaSR-Lite*], hl[*23,4 M*], hl[*4*], hl[*29,7*], hl[*31,0 ms*],
    [E1 huấn luyện trên LaRS], [60,3 M], [8], [14,7], [],
    [E7 huấn luyện trên LaRS], [23,4 M], [4], [29,1], [],
  ),
  caption: [Số context và tốc độ trên Hailo-8L (compiler mức tối ưu max). Trọng số công bố cần ít context hơn E1 dù cùng số tham số vì $gamma_2 approx 0$ làm nhiều trọng số MLP thành 0 sau lượng tử, trình biên dịch nén được.],
)

== Bốn bước với Hailo Dataflow Compiler (DFC 3.34)

DFC chỉ chạy trên Python 3.10 (Ubuntu 22.04) nên được cài trong môi trường riêng `~/hailo-dfc/.venv` (hoặc Docker).

+ *Xuất ONNX* từ PyTorch với kích thước cố định $1 times 3 times 384 times 512$ (`tools/export_onnx.py`). Script tự so
  đầu ra ONNX với PyTorch: sai số tối đa khoảng $10^(-5)$.
+ *Parse*: ONNX → file *HAR* (mô hình ở định dạng nội bộ của Hailo). Thêm lớp *chuẩn hóa ảnh chạy trên chip*
  (`normalization1 = normalization([123.675, ...], [58.395, ...])`), nhờ vậy Pi chỉ gửi ảnh RGB `uint8`.
+ *Optimize* = lượng tử INT8 với 64 ảnh calib, tắt equalization → `*_quantized.har` (5–15 phút).
+ *Compile* → file *HEF* chạy trên chip, mức tối ưu `max` (1–4 giờ, cần nhiều RAM). Trình biên dịch quyết định chia bao
  nhiêu context. Cùng một HAR thì kết quả compile *tất định*.

*Giả lập INT8 trên laptop* (`hailo/infer_emulator.py`): chạy HAR đã lượng tử bằng CPU/GPU, cho mask trùng chip thật
khoảng 99,6%. Dùng để thử nhanh mà không cần Pi.

== Chạy trên Raspberry Pi 5

HailoRT (`sudo apt install hailo-all`) cung cấp `hailortcli` và thư viện Python `hailo_platform`. Mỗi khung:

+ CPU đọc ảnh, thu nhỏ về 384×512 (`cv2.resize`, INTER_AREA), giữ `uint8` RGB.
+ Gửi qua PCIe cho chip; chip trả logits $96 times 128 times 3$ (FP32 sau khi giải lượng tử).
+ CPU phóng logits về kích thước ảnh, argmax → mask; tìm vùng vật cản dưới mép nước, tính hướng theo góc nhìn camera.

`pi/run.py` chạy theo *pipeline* (đọc ảnh, suy luận, hậu xử lý ở các luồng/tiến trình khác nhau) nên FPS đầu–cuối (22,7
với E7 trên ảnh MODS 1278×958) không thấp hơn nhiều so với FPS chip (29,7). Hai cách đo:
- `hailortcli benchmark -t 15 file.hef`: chỉ chip — dùng để so sánh mô hình.
- `pi/run.py --images ...`: toàn hệ thống (1 lượt làm nóng + 3 lượt đo, lấy trung vị) — con số người dùng thực sự thấy.

== Kết quả INT8: bất ngờ của đề tài

#figure(image("/paper/figs/calib.png", width: 85%),
  caption: [F1 vùng nguy hiểm trên MODS khi lượng tử với 3 bộ ảnh calib khác nhau (chấm trên Pi thật).])

#figure(
  table(columns: (auto, auto, auto, auto),
    [Mô hình], [FP32], [INT8, 3 bộ calib (tắt eq.)], [INT8 bật equalization],
    [E1 eWaSR], [85,8], [86,0 · 52,3 · 37,3], [85,7 · 31,6 · 85,8],
    hl[E7 eWaSR-Lite], hl[84,7], hl[85,7 · 85,1 · 85,6], hl[—],
    [Trọng số công bố], [90,3], [90,4 · 90,3 · 90,3], [—],
  ),
  caption: [MODS F1 vùng nguy hiểm (%). E1 sập với bộ calib 1, 2; E7 và trọng số công bố (MLP chết) thì không.],
)

*Độ trùng pixel đánh lừa:* bản E1 INT8 sập vẫn trùng FP32 trên 97% pixel. Vì sai lệch rơi đúng vào những vùng nhỏ nhưng
quan trọng (vật cản gần thuyền), *phải chấm bằng benchmark* chứ không chỉ so mask.

*Giải thích:* MLP rộng 960→3840 kênh với $gamma_2$ nhỏ tạo các kích hoạt có khoảng giá trị rất lệch; khoảng ước lượng từ
64 ảnh thay đổi mạnh theo bộ ảnh. Bỏ MLP thì không còn nguồn bất ổn này.
