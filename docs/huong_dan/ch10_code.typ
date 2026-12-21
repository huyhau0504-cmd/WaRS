#import "lib.typ": *

= Viết code từ con số 0

Chương này đi từ "chưa từng viết PyTorch" đến hiểu từng dòng mã trong repo. *Mọi đoạn code dưới đây đều đã được chạy
thử* trên laptop (CPU) và in ra đúng kết quả ghi trong chú thích. Gõ lại từng đoạn là cách học nhanh nhất.

== Chuẩn bị môi trường

```bash
# 1) Lấy mã (repo công khai; repo riêng tư WaRS có thêm tài liệu, dữ liệu)
git clone https://github.com/huyhau0504-cmd/ewasr-lite.git && cd ewasr-lite
# 2) Môi trường Python riêng cho dự án (không làm bẩn Python hệ thống)
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# 3) Thư viện: torch (CPU là đủ để học/kiểm tra), albumentations, onnx, onnxruntime, opencv...
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
# 4) Kiểm tra mọi thứ chạy: huấn luyện → xuất ONNX → dự đoán → chấm trên dữ liệu giả (~1 phút)
python tools/smoke_test.py           # phải in PASS
```

#note[Huấn luyện thật cần GPU (Kaggle cho miễn phí ~30 giờ/tuần, xem chương 11). Laptop CPU dùng để viết code, chạy thử
với vài ảnh, xuất ONNX, chấm điểm.]

== Ba khái niệm PyTorch cần biết

=== Tensor: mảng nhiều chiều

```python
import torch
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])   # ma trận 2×2
print(x.shape, x.dtype)                       # torch.Size([2, 2]) torch.float32
img = torch.rand(1, 3, 384, 512)              # 1 ảnh RGB, thứ tự N, C, H, W
print(img.shape, img[0, :, 0, 0])             # 3 giá trị RGB của pixel góc trên trái
print((x * 2 + 1).sum().item())               # tính từng phần tử rồi cộng hết → 24.0
```
Quy ước của đề tài: ảnh trong PyTorch/ONNX là *NCHW* (batch, kênh, cao, rộng), số thực đã chuẩn hóa; ảnh đưa vào chip
Hailo là *NHWC* `uint8` (chuẩn hóa nằm trong chip).

=== Autograd và vòng lặp học: khớp đường thẳng

```python
import torch
torch.manual_seed(0)
x = torch.linspace(-1, 1, 100).unsqueeze(1)         # (100, 1)
y = 3 * x + 2 + 0.1 * torch.randn_like(x)           # dữ liệu: y = 3x + 2 cộng nhiễu
model = torch.nn.Linear(1, 1)                       # một nơ-ron: y = w x + b
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(200):
    loss = ((model(x) - y) ** 2).mean()             # sai số bình phương trung bình
    opt.zero_grad()                                 # 1) xóa gradient cũ
    loss.backward()                                 # 2) lan truyền ngược: dL/dw, dL/db
    opt.step()                                      # 3) w ← w − lr · dL/dw
print(model.weight.item(), model.bias.item())       # ≈ 3.0  ≈ 2.0
```
*Mọi* vòng huấn luyện — kể cả của eWaSR — đều là 3 dòng `zero_grad → backward → step` này, chỉ khác mô hình, dữ liệu và
hàm mất mát.

=== nn.Module: cách viết một mô hình

Một mô hình là một lớp con của `nn.Module`: khai báo các lớp con trong `__init__`, mô tả dòng chảy dữ liệu trong
`forward`. PyTorch tự gom mọi tham số (`model.parameters()`) và tự tính đạo hàm.

== Bài tập: tự viết một mạng phân đoạn tí hon

Dùng dữ liệu giả có sẵn trong repo (`wars/data/synthetic.py` vẽ trời ở trên, nước ở dưới, vài hình chữ nhật vật cản):

```python
import sys, cv2, torch
from torch import nn
sys.path.insert(0, ".")                                   # chạy từ thư mục repo
from wars.data.synthetic import make_mastr_like

class TinySeg(nn.Module):
    """Encoder thu nhỏ ×4, đầu 1×1 ra 3 logits ở 1/4 độ phân giải (giống eWaSR)."""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),   # 1/2
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),  # 1/4
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.head = nn.Conv2d(32, 3, 1)        # vật cản, nước, trời
    def forward(self, x):
        return self.head(self.enc(x))

paths = make_mastr_like("/tmp/fake", n=16, size=(96, 128))
names = open(paths["train_list"]).read().split()
rd = lambda p: torch.from_numpy(cv2.imread(p)[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
X = torch.stack([rd(f"{paths['mastr_root']}/images/{n}.jpg") for n in names])
Y = torch.stack([torch.from_numpy(cv2.imread(f"{paths['mastr_root']}/masks/{n}m.png", 0)).long() for n in names])
Y[Y == 4] = 255                                           # 255 = bỏ qua khi tính loss
model = TinySeg()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(60):
    logits = model(X)                                     # (N, 3, 24, 32)
    up = nn.functional.interpolate(logits, size=Y.shape[-2:], mode="bilinear", align_corners=False)
    loss = nn.functional.cross_entropy(up, Y, ignore_index=255)
    opt.zero_grad(); loss.backward(); opt.step()
pred, valid = up.argmax(1), Y != 255
print(f"loss {loss.item():.3f}  độ chính xác pixel {(pred[valid] == Y[valid]).float().mean():.3f}")
# → loss 0.012  độ chính xác pixel 0.997
```
Bạn vừa viết đủ các bước của eWaSR ở dạng thu nhỏ: encoder giảm độ phân giải, logits ở 1/4, phóng logits lên kích thước
nhãn, loss bỏ qua pixel không xác định, argmax ra mask. Phần còn lại của chương thay từng mảnh tí hon bằng mảnh thật.

== Đọc dữ liệu thật: `wars/data/mastr.py`, `transforms.py`

```python
def read_mask(path):
    """Mask MaSTr1325 (0 vật cản, 1 nước, 2 trời, 4 không xác định) → one-hot float H×W×3."""
    m = np.array(Image.open(path))
    return np.stack([m == 0, m == 1, m == 2], axis=-1).astype(np.float32)  # giá trị 4 → (0,0,0)

class MaSTr1325(torch.utils.data.Dataset):
    def __init__(self, image_dir, mask_dir, image_list, transform):
        self.image_dir, self.mask_dir = Path(image_dir), Path(mask_dir)
        self.names = [l.strip() for l in Path(image_list).read_text().splitlines() if l.strip()]
        self.transform = transform
    def __len__(self):                       # DataLoader hỏi: có bao nhiêu mẫu?
        return len(self.names)
    def __getitem__(self, i):                # DataLoader hỏi: mẫu thứ i là gì?
        name = self.names[i]
        img = np.array(Image.open(self.image_dir / f"{name}.jpg").convert("RGB"))
        mask = read_mask(self.mask_dir / f"{name}m.png")
        out = self.transform(image=img, mask=mask)         # augmentation áp dụng CÙNG LÚC cho ảnh và mask
        seg = torch.from_numpy(out["mask"].transpose(2, 0, 1).copy())   # H×W×3 → 3×H×W
        return normalize(out["image"]), seg                # ảnh chuẩn hóa ImageNet, nhãn one-hot
```
- `Dataset` chỉ cần hai hàm `__len__`, `__getitem__`. `DataLoader(ds, batch_size=4, shuffle=True, num_workers=4)` lo việc
  trộn, gom batch, đọc song song.
- `albumentations` biến đổi ảnh và mask *cùng một phép* (lật, xoay, phóng) nên nhãn luôn khớp ảnh. Biến đổi màu/nhiễu chỉ
  áp dụng lên ảnh.
- Lớp `LaRS` cùng file làm y hệt với cấu trúc thư mục của LaRS (nhãn 255 = bỏ qua).

== Viết từng khối của eWaSR: `wars/models/layers.py`

=== Khối D (đề tài đề xuất) và khối C

```python
class DWSpatialMixer(nn.Module):                    # khối D
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)              # groups=dim ⇒ depthwise: mỗi kênh một bộ lọc riêng
        self.pw = nn.Conv2d(dim, 1, 1)             # 1×1 gộp C kênh → 1 bản đồ cổng
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.pw(self.bn(self.dw(x)))) * x   # (N,1,H,W) nhân broadcast vào (N,C,H,W)

class AttentionRefinementModule(nn.Module):        # lõi của khối C
    def __init__(self, in_channels, last_arm=False):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1) # trung bình toàn ảnh mỗi kênh → (N,C,1,1)
        self.conv1 = nn.Conv2d(in_channels, in_channels, 1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.sigmoid = nn.Sigmoid()
        self.last_arm = last_arm
    def forward(self, x):
        return self.sigmoid(self.bn1(self.conv1(self.global_pool(x)))) * x
```
So với khối S gốc (`SpatialAttentionMixer`): S dùng `torch.mean(x, dim=1)` và `torch.max(x, dim=1)` — đúng hai phép
*Reduce theo trục kênh* mà D tránh được.

=== Khối MetaFormer, có và không có MLP

```python
class MetaFormerBlock(nn.Module):
    def __init__(self, dim, token_mixer, mlp_ratio=4.0, layer_scale_init_value=1e-5, use_mlp=True):
        super().__init__()
        self.use_mlp = use_mlp
        self.norm1 = nn.BatchNorm2d(dim)
        self.token_mixer = token_mixer(dim=dim)
        self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim))   # γ1, 960 số
        if use_mlp:                                  # eWaSR-Lite: use_mlp=False ở khối 1–5
            self.norm2 = nn.BatchNorm2d(dim)
            self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))     # 960→3840→960
            self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim))  # γ2
    def forward(self, x):
        x = x + self.layer_scale_1[:, None, None] * self.token_mixer(self.norm1(x))  # công thức (MF1)
        if self.use_mlp:
            x = x + self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x))      # công thức (MF2)
        return x
```
`[:, None, None]` biến vector 960 số thành shape $960 times 1 times 1$ để nhân broadcast với tensor $N times 960 times 6
times 8$ — chính là phép $dot.o$ trong công thức.

*Kiểm tra bằng tay* (chạy thử):
```python
from wars.models.layers import DWSpatialMixer, ARMMixer, MetaFormerBlock, PyramidPoolAgg, SIM
t = torch.randn(1, 960, 6, 8)                                   # 48 token × 960 kênh
print(DWSpatialMixer(960)(t).shape)                             # (1, 960, 6, 8)
count = lambda m: sum(p.numel() for p in m.parameters())
print(count(MetaFormerBlock(960, ARMMixer, use_mlp=True)))      # 8 307 840
print(count(MetaFormerBlock(960, ARMMixer, use_mlp=False)))     #   927 360  ← bỏ MLP: −7,4 triệu
feats = [torch.randn(1, 512, 12, 16), torch.randn(1, 256, 24, 32),
         torch.randn(1, 128, 48, 64), torch.randn(1, 64, 96, 128)]
print(PyramidPoolAgg(2)(feats).shape)                           # (1, 960, 6, 8)
print(SIM(64, 256)(feats[3], torch.randn(1, 64, 6, 8)).shape)   # (1, 256, 96, 128)
```

=== Ghép thành mô hình: `wars/models/ewasr.py`

```python
class EWaSR(nn.Module):
    def __init__(self, num_classes=3, mixer="CCCCSS", enricher="SS", project=False,
                 pretrained_backbone=True, mixer_mlp=None):
        super().__init__()
        bb = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None)
        # lấy đầu ra của 4 tầng ResNet theo tên
        self.backbone = IntermediateLayerGetter(
            bb, return_layers={"layer1": "skip1", "layer2": "skip2", "layer3": "aux", "layer4": "out"})
        self.decoder = EWaSRDecoder(num_classes=num_classes, ch=512, mixer=mixer, enricher=enricher,
                                    project=project, mixer_mlp=mixer_mlp)
    def forward(self, image, return_aux=False):
        f = self.backbone(image)
        logits = self.decoder(f["out"], f["aux"], f["skip2"], f["skip1"])
        return (logits, f["aux"]) if return_aux else logits   # aux cho separation loss khi huấn luyện
```
Trong `EWaSRDecoder.forward`: PPA gom 4 mức → `tokens` 960×6×8 → `self.metaformers` (6 khối) → cắt `tokens` theo kênh
`[0:512]`, `[512:768]`, `[768:896]`, `[896:960]` cho SIM1–4 → phóng bilinear về 1/4, cộng → `seg_head`.

*Danh sách biến thể* (`wars/models/__init__.py`) — thêm biến thể mới chỉ cần một dòng:
```python
MODELS = {
    "ewasr":        dict(mixer="CCCCSS", enricher="SS"),                       # E1
    "ewasr_h":      dict(mixer="CCCCDD", enricher="DD"),                       # E2
    "ewasr_lite":   dict(mixer="CCCCSS", enricher="SS", mixer_mlp="100000"),   # E6
    "ewasr_h_lite": dict(mixer="CCCCDD", enricher="DD", mixer_mlp="100000"),   # E7 eWaSR-Lite
}
m = get_model("ewasr_h_lite", pretrained_backbone=False)   # 23.4 M tham số, logits (1, 3, 96, 128)
```
`mixer_mlp="100000"`: chữ số thứ $i$ cho biết khối $i$ có giữ MLP không.

#warn(title: "Đừng đổi tên thuộc tính")[Tên `backbone`, `decoder.sim1..4`, `metaformers`, `layer_scale_2`, `seg_head`… phải
giữ y hệt bản gốc thì mới nạp được trọng số công bố (`load_weights(..., strict=False)` chỉ nạp khóa trùng tên và shape).]

*Xem $gamma_2$ của trọng số công bố* (đây là cách đề tài phát hiện MLP chết):
```python
sd = torch.load("weights/ewasr_resnet18.pth", map_location="cpu", weights_only=False)
sd = sd.get("model", sd)
for i in range(6):
    print(i, sd[f"decoder.metaformers.{i}.layer_scale_2"].abs().mean().item())
# 0 0.0162 | 1 3.6e-40 | 2 3.46e-40 | 3 3.61e-40 | 4 3.69e-40 | 5 3.68e-40
```

== Hàm mất mát: `wars/losses.py`

```python
def focal_loss(logits, labels, gamma=2.0):
    logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    p = torch.softmax(logits, 1)                                   # xác suất 3 lớp mỗi pixel
    fl = -labels * torch.log(p + 1e-9) * (1.0 - p) ** gamma        # labels one-hot: chỉ lớp đúng ≠ 0
    return fl.sum(1).mean()                                        # pixel bỏ qua có labels = 0 → đóng góp 0

def water_obstacle_separation_loss(features, labels, eps=0.01, min_samples=5):
    labels = F.interpolate(labels, size=features.shape[-2:], mode="area")   # nhãn về 24×32 (tỉ lệ diện tích)
    m_water, m_obst = labels[:, 1:2], labels[:, 0:1]
    n_water = m_water.sum((0, 2, 3), keepdim=True).clamp(min=1.0)
    n_obst = m_obst.sum((0, 2, 3), keepdim=True)
    if n_obst.squeeze() < min_samples or n_water.squeeze() < min_samples:
        return features.new_zeros(())                              # batch không đủ nước/vật cản
    water, obst = m_water * features, m_obst * features
    mean_water = water.sum((0, 2, 3), keepdim=True) / n_water      # μ_w mỗi kênh
    var_water = (water - mean_water * m_water).pow(2).sum((0, 2, 3), keepdim=True) / n_water   # σ²_w
    diff = (obst - mean_water * m_obst).pow(2).sum((0, 2, 3), keepdim=True)   # vật cản cách μ_w bao xa
    return (n_obst * var_water / (diff + eps)).mean()
```
Đối chiếu từng dòng với công thức ở mục 5.2.

== Vòng lặp huấn luyện thật: `tools/train.py` (rút gọn)

```python
def build_optimizer(model, t):
    enc, dec_w, dec_b = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("backbone"): enc.append(p)          # backbone: lr
        elif "weight" in name:          dec_w.append(p)        # decoder weight: lr × 10
        else:                           dec_b.append(p)        # decoder bias, γ: lr × 20
    opt = torch.optim.RMSprop([{"params": enc, "lr": t["lr"]},
                               {"params": dec_w, "lr": t["lr"] * 10},
                               {"params": dec_b, "lr": t["lr"] * 20}],
                              momentum=t["momentum"], alpha=0.9, weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1 - e / t["epochs"]) ** t["lr_decay_pow"])
    return opt, sched

for epoch in range(start_epoch, t["epochs"]):
    model.train()                                              # BN dùng thống kê batch
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):   # AMP: tính FP16 cho nhanh
            logits, aux = model(x, return_aux=True)
        fl = focal_loss(logits.float(), y)                     # loss tính FP32 cho ổn định
        sl = t["separation_loss_lambda"] * water_obstacle_separation_loss(aux.float(), y)
        loss = fl + sl
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()                          # GradScaler chống tràn số FP16
        scaler.step(opt); scaler.update()
    sched.step()                                               # giảm lr theo poly
    row = validate(model, val_dl, device)                      # mIoU, val_loss trên tập val
    if row["miou"] > best:
        best = row["miou"]; torch.save(model.state_dict(), out / "best.pth")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, out / "last.pt")
```
- `last.pt` lưu *toàn bộ trạng thái* (cả bộ tối ưu) → chạy lại lệnh là tự *tiếp tục* từ epoch dở (cần trên Kaggle vì
  phiên giới hạn thời gian).
- `best.pth` chỉ lưu trọng số — dùng để xuất ONNX.
- Cấu hình đọc từ YAML (`wars/config.py`): file con kế thừa `base: base.yaml`; ghi đè từ dòng lệnh
  `--set train.epochs=50 model.name=ewasr_h_lite`.

*Đánh giá mIoU khi huấn luyện* (`validate`): với mỗi lớp $c$, đếm pixel giao `(pred==c)&(gt==c)` và hợp
`(pred==c)|(gt==c)` trên các pixel hợp lệ, cộng dồn cả tập, chia — đúng công thức IoU ở chương 7.

== Xuất ONNX và chạy không cần PyTorch

```python
model = get_model("ewasr_h_lite", pretrained_backbone=False)
load_weights(model, "runs/e7/best.pth"); model.eval()          # eval(): BN dùng thống kê đã học
x = torch.randn(1, 3, 384, 512)                                # shape CỐ ĐỊNH cho Hailo
torch.onnx.export(model, (x,), "exports/e7_384x512.onnx", opset_version=13,
                  input_names=["image"], output_names=["logits"], dynamo=False)
```
`tools/export_onnx.py` làm đúng việc này, rồi đơn giản hóa đồ thị (`onnxsim`) và so đầu ra ONNX với PyTorch.

*Dự đoán một ảnh bằng ONNX Runtime* (đúng như `tools/predict.py`, đã chạy thử):
```python
import cv2, numpy as np, onnxruntime as ort
from wars.constants import MEAN, STD
from wars.postprocess import logits_to_mask, overlay

sess = ort.InferenceSession("exports/e7_ewasr_h_lite_384x512.onnx")
img = cv2.imread("anh.jpg")[:, :, ::-1]                               # OpenCV đọc BGR → đổi sang RGB
x = cv2.resize(img, (512, 384), interpolation=cv2.INTER_AREA).astype(np.float32)
x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]                       # HWC → 1×3×384×512, chuẩn hóa
logits = sess.run(None, {"image": x})[0][0]                           # 3×96×128
mask = logits_to_mask(logits, img.shape[:2])                          # phóng logits rồi argmax → H×W
cv2.imwrite("vis.jpg", overlay(img, mask)[:, :, ::-1])                # vàng vật cản, xanh nước, tím trời
```
Hàm hậu xử lý dùng chung cho mọi backend (`wars/postprocess.py`):
```python
def logits_to_mask(logits, out_hw):
    up = cv2.resize(np.ascontiguousarray(logits.transpose(1, 2, 0), np.float32),
                    (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)   # phóng logits (bilinear)
    return up.argmax(-1).astype(np.uint8)                                    # rồi mới argmax
```

== Code Hailo: lượng tử, biên dịch (`hailo/compile.py`)

```python
from hailo_sdk_client import ClientRunner
runner = ClientRunner(hw_arch="hailo8l")
runner.translate_onnx_model("exports/e7_384x512.onnx", "e7")          # bước parse → HAR
runner.load_model_script(
    "normalization1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])\n"
    "model_optimization_flavor(optimization_level=0, compression_level=0)\n"
    "model_optimization_config(calibration, calibset_size=64)\n"
    "pre_quantization_optimization(equalization, policy=disabled)\n")
runner.optimize(calib)               # calib: mảng 64×384×512×3 (ảnh RGB từ MaSTr1325) → lượng tử INT8
runner.save_har("hailo/build/e7_quantized.har")
hef = runner.compile()               # bước compile (dùng HAR đã lượng tử) → file .hef chạy trên chip
open("hailo/build/e7.hef", "wb").write(hef)
```
Trong repo, hai bước optimize và compile được tách (`--no-compile`, rồi `--from-quantized`) vì compile mức `max` rất lâu và
tốn RAM.

== Code chạy trên Pi (`pi/run.py`, lớp `HailoSeg`)

```python
from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams,
                            InputVStreamParams, OutputVStreamParams, VDevice)
hef = HEF("hef/e7.hef")
device = VDevice()                                                   # mở chip Hailo
ng = device.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
inp, outp = hef.get_input_vstream_infos()[0], hef.get_output_vstream_infos()[0]
pipe = InferVStreams(ng, InputVStreamParams.make(ng, format_type=FormatType.UINT8),     # vào: uint8
                     OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32))      # ra: float32
with pipe, ng.activate(ng.create_params()):
    x = cv2.resize(img_rgb, (512, 384), interpolation=cv2.INTER_AREA)[None]          # 1×384×512×3 uint8
    y = pipe.infer({inp.name: x})[outp.name][0]                                       # 96×128×3 (HWC)
    mask = logits_to_mask(y.transpose(2, 0, 1), img_rgb.shape[:2])
```
So với ONNX: *không* chuẩn hóa trên CPU (chip làm), đầu vào `uint8` NHWC, đầu ra HWC phải chuyển về CHW.

== Bản đồ repo

#figure(
  table(columns: (auto, 1fr),
    [Đường dẫn], [Vai trò],
    [`wars/models/`], [mô hình: `layers.py` (các khối), `ewasr.py` (ghép), `__init__.py` (danh sách biến thể, nạp trọng số)],
    [`wars/data/`], [đọc MaSTr1325/LaRS (`mastr.py`), augmentation (`transforms.py`), MODS, dữ liệu giả cho smoke test],
    [`wars/losses.py`], [focal loss, separation loss],
    [`wars/postprocess.py`, `wars/constants.py`], [hậu xử lý dùng chung (không cần torch) — chạy được trên Pi],
    [`tools/train.py`], [huấn luyện; `tools/kaggle_run.py` điều phối trên Kaggle],
    [`tools/export_onnx.py`, `tools/predict.py`], [xuất ONNX; dự đoán (PyTorch/ONNX) → thư mục mask],
    [`tools/eval_mods.py`, `eval_lars.py`, `eval_water.py`, `eval_rosebud.py`], [chấm điểm các bộ dữ liệu],
    [`tools/vlm_detect.py`, `boxes_to_mods.py`, `score_vlm.sh`], [so sánh VLM],
    [`tools/make_compare_video.py`, `make_mask_video.py`], [video demo],
    [`hailo/compile.py`, `hailo/infer_emulator.py`], [lượng tử + biên dịch HEF; giả lập INT8],
    [`pi/run.py`], [chạy HEF trên Pi: ảnh, thư mục, MODS, video, camera; đo FPS],
    [`configs/`], [YAML huấn luyện, `kaggle_run.yaml` (chọn thí nghiệm chạy trên Kaggle)],
    [`docs/data/`], [*mọi con số trong bài báo* (CSV/JSON)],
    [`paper/`], [bài báo (Word là bản gốc), hình],
  ),
  caption: [Cấu trúc mã nguồn.],
)

#note(title: "Hợp đồng vào/ra (giữ nhất quán khi sửa code)")[Lớp: 0 vật cản, 1 nước, 2 trời. Mọi backend (PyTorch, ONNX,
emulator Hailo, Pi) ghi cùng định dạng `<out>/masks/<tên ảnh>.png` mã lớp ở độ phân giải ảnh gốc — nên một công cụ chấm
dùng được cho tất cả, và so FP32 với INT8 chỉ là so hai thư mục mask.]

== Bài tập: thêm một biến thể mới từ đầu đến cuối

Ví dụ: thử eWaSR-Lite giữ MLP ở 2 khối đầu.
+ Thêm vào `MODELS`: `"ewasr_h_lite2": dict(mixer="CCCCDD", enricher="DD", mixer_mlp="110000")`.
+ Kiểm tra shape và đếm tham số bằng đoạn code ở mục 10.6.
+ `python tools/smoke_test.py --models all` → PASS.
+ Thêm một run vào `configs/kaggle_run.yaml` (`set: ["model.name=ewasr_h_lite2"]`), commit, push, Save Version trên Kaggle
  (chương 11).
+ Tải kết quả, xuất ONNX, chấm MODS FP32 (chương 11), so với E7.
+ Lượng tử, compile, xem số context (`hailortcli parse-hef`) và FPS trên Pi.
