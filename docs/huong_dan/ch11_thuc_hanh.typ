#import "lib.typ": *

= Thực hành: làm lại mọi thí nghiệm, từng lệnh

Quy trình đầy đủ: *huấn luyện (Kaggle) → xuất ONNX (laptop) → lượng tử + biên dịch HEF (laptop, Hailo DFC) → chạy trên Pi →
chấm điểm (laptop)*. Mọi lệnh chạy từ thư mục repo `~/WaRS` trên laptop, trừ khi ghi khác.

#warn(title: "Lệnh chạy lâu")[Lệnh nào chạy hơn 10 phút thì bọc bằng
`systemd-inhibit --what=idle:sleep:handle-lid-switch <lệnh>` để máy không ngủ khi gập nắp, và *không tắt máy*. Nếu lỡ tắt:
chạy lại *đúng lệnh cũ* — các script bỏ qua phần đã xong. Dừng một tiến trình bằng `kill <PID>`, không dùng `pkill -f`.]

== Môi trường (làm một lần)

#figure(
  table(columns: (auto, 1fr, 1fr),
    [Ở đâu], [Cái gì], [Kiểm tra],
    [Laptop], [`.venv/` (Python, torch CPU) cho code chính], [`source .venv/bin/activate && python tools/smoke_test.py` → PASS],
    [Laptop], [`~/hailo-dfc/.venv` (Python 3.10, Hailo DFC 3.34)], [`~/hailo-dfc/.venv/bin/python -c "import hailo_sdk_client"`],
    [Laptop], [`third_party/.venv-mods` (toolkit MODS, matplotlib)], [tự tạo khi chạy `tools/eval_mods.py` lần đầu],
    [Laptop], [`third_party/.venv-docx` (python-docx)], [chỉ để dựng file Word],
    [Pi 5], [`ssh an@raspberrypi.local`; repo `~/WaRS` + `.venv`; HEF ở `~/WaRS/hef/`], [`hailortcli fw-control identify`],
    [Kaggle], [notebook `wars-train` (không sửa ô nào); dataset riêng tư `mastr1325`, `lasrdata`, `mods-vlm-subset`], [—],
  ),
  caption: [Các môi trường.],
)

== Tải dữ liệu

```bash
mkdir -p ~/datasets
# MaSTr1325 (huấn luyện) — trang vicos.si/resources/mastr1325, giải nén vào data/mastr1325/{images,masks}
# MODS (benchmark) — github.com/bborja/mods_evaluation (liên kết tải trong README) → ~/datasets/mods
# LaRS (train/val/test) — lojzezust.github.io/lars-dataset → ~/datasets/lars/{train,val,test}
# Trọng số eWaSR công bố (không IMU):
curl -L -o weights/ewasr_resnet18.pth \
  https://github.com/tersekmatija/eWaSR/releases/download/0.1.0/ewasr_resnet18.pth

# Tampere-WaterSeg (159 MB, CC BY 4.0) — Fairdata Etsin cấp đường tải tạm thời qua API:
mkdir -p ~/datasets/tampere && cd ~/datasets/tampere
URL=$(curl -s -X POST -H "Content-Type: application/json" \
  -d '{"cr_id":"e0c6ef65-6e1e-4739-abe3-0455697df5ab","file":"/Tampere-WaterSeg.zip"}' \
  https://etsin.fairdata.fi/api/v3/download/authorize | python3 -c "import json,sys;print(json.load(sys.stdin)['url'])")
curl -L -o Tampere-WaterSeg.zip "$URL" && unzip -q Tampere-WaterSeg.zip
mkdir -p images && for s in open channel dock; do ln -sf ../Tampere-WaterSeg/$s/*.jpg images/; done

# ROSEBUD (3,5 GB, CC BY-NC 4.0) — Purdue PURR; -C - để tải tiếp nếu đứt
mkdir -p ~/datasets/rosebud && cd ~/datasets/rosebud
curl -L -C - --retry 10 -o rosebud.zip "https://purr.purdue.edu/publications/4072/serve/1?render=archive"
unzip -q rosebud.zip && unzip -q 10_4231_MMJ2-NH88/bundle.zip && unzip -q ROSEBUD-HD.zip -d hd
#   → ~/datasets/rosebud/hd/HD/{images, uint8_fluvial_masks, ...}
```
#note[ROSEBUD tải từ máy chủ PURR khá chậm (0,1–0,4 MB/s). Có thể tải song song nhiều đoạn bằng `curl -r <đầu>-<cuối>` rồi
nối lại (`runs/rosebud_parts.sh` trong repo làm việc này, 8 đoạn, nhanh hơn ~10 lần); sau khi nối, kiểm tra bằng
`unzip -tq`.]

== Huấn luyện trên Kaggle (từng cú nhấp)

+ Sửa `configs/kaggle_run.yaml`, mỗi run một mục:
  ```yaml
  runs:
    - name: e7_ewasr_h_lite_s3            # tên thư mục kết quả
      kind: seg
      config: configs/ewasr_h.yaml
      set: ["model.name=ewasr_h_lite", "model.init_weights=null", "train.seed=3"]
  ```
  Tùy chọn hay dùng trong `set`: `train.epochs=100`, `train.seed=N`, `data.dataset=lars` (huấn luyện trên LaRS); công thức
  gốc eWaSR: `train.amp=false`, `train.batch_size=16`, `train.epochs=200`, `train.early_stop_patience=20`.
+ `python tools/smoke_test.py` → phải PASS (không bao giờ chạy Kaggle khi smoke test chưa xanh).
+ Commit, merge vào `main`, `git push` (notebook clone nhánh `main`).
+ Mở kaggle.com → *Code* → notebook `wars-train` → *Edit*. Bên phải, mục *Input*: có MaSTr1325; thêm LaRS nếu
  `data.dataset=lars`; thêm `mods-vlm-subset` và mô hình PaliGemma 2 nếu chạy VLM. *Settings*: Accelerator *GPU T4 x2*,
  Internet *On*.
+ *Save Version* (góc trên phải) → chọn *Save & Run All (Commit)* → *Save*. Hai GPU chạy song song hai run.
+ Theo dõi: trang notebook → *Versions*. Xong khi hiện "Version N of N" màu xanh; log cuối có `KAGGLE_RUN_STATUS: ok`.
+ Tab *Output* → *Download* (file zip) → giải nén vào `~/Downloads/results_XX`. Mỗi run có
  `runs/<tên>/{best.pth, final.pth, <tên>_384x512.onnx, metrics.csv, train.log, run_info.json}`.
+ Hết giờ mà chưa xong: Save Version lần nữa, *Add Input* output của version trước → run tự tiếp tục từ `last.pt`.

Chạy thử huấn luyện trên laptop (CPU, chậm, chỉ để kiểm tra code):
```bash
python tools/train.py --config configs/ewasr_h.yaml --out runs/thu \
  --set model.name=ewasr_h_lite train.epochs=2 train.workers=0
```

== Dự đoán và chấm điểm trên laptop

```bash
source .venv/bin/activate
RUN=e7_ewasr_h_lite; ONNX=exports/${RUN}_384x512.onnx
# (nếu cần) xuất ONNX từ checkpoint
python tools/export_onnx.py --model ewasr_h_lite --weights ~/Downloads/results_XX/runs/$RUN/best.pth \
  --size 384 512 --out $ONNX

# MODS: dự đoán (~16 phút) rồi chấm bằng toolkit chính thức (~25 phút)
python tools/predict.py --onnx $ONNX --mods ~/datasets/mods --out preds/mods/${RUN}_fp32
python tools/eval_mods.py --pred preds/mods/${RUN}_fp32 --mods-root ~/datasets/mods \
  --out-json results/mods/${RUN}_fp32.json --stats
python3 tools/mods_table.py                       # gộp mọi kết quả → docs/data/mods_results.csv

# LaRS val
python tools/predict.py --onnx $ONNX --images ~/datasets/lars/val/images --out preds/lars/$RUN
python tools/eval_lars.py --pred-masks preds/lars/$RUN/masks --scene river_like --out-json results/lars/${RUN}_river.json

# Tampere-WaterSeg (toàn ảnh và chỉ phía trên mũi thuyền)
python tools/predict.py --onnx $ONNX --images ~/datasets/tampere/images --out preds/tampere/${RUN}_fp32
python tools/eval_water.py --pred-masks preds/tampere/${RUN}_fp32/masks
python tools/eval_water.py --pred-masks preds/tampere/${RUN}_fp32/masks --below-row 390 \
  --out-json results/tampere/${RUN}_fp32_roi390.json

# ROSEBUD
python tools/predict.py --onnx $ONNX --images ~/datasets/rosebud/hd/HD/images --out preds/rosebud/${RUN}_fp32
python tools/eval_rosebud.py --pred-masks preds/rosebud/${RUN}_fp32/masks --out-json results/rosebud/${RUN}_fp32.json
```

*Đọc kết quả MODS:* `F1` (mọi vật cản), `danger_zone F1` (vật cản trong 15 m — chỉ số chính), `water_edge rmse_px`.
*ROSEBUD:* `miou`, `recall_obstacles`, `water_to_obstacle_pct` (báo sai), `fp_regions_per_image`.

== Lượng tử hóa và biên dịch cho Hailo-8L

Giao thức chính thức: *64 ảnh calib, tắt equalization, compiler max*. *Không chạy hai việc DFC cùng lúc* (hết RAM).
```bash
PY=~/hailo-dfc/.venv/bin/python; T=e7_c64noeq
# bước 1: lượng tử INT8 (~5–15 phút) → hailo/build/${T}_quantized.har
$PY hailo/compile.py --onnx $ONNX --calib-dir data/mastr1325/images --calib-n 64 --opt-level 0 \
  --alls-extra hailo/no_bn_checker.alls --no-equalization --no-compile --out hailo/build/$T
#   thêm --calib-seed 1 / 2 để thử bộ ảnh calib khác (đo độ nhạy)
# bước 2: compile (1–4 giờ) → hailo/build/${T}max.hef
$PY hailo/compile.py --onnx $ONNX --from-quantized --quantized-har hailo/build/${T}_quantized.har \
  --alls-extra hailo/perf_max.alls --out hailo/build/${T}max
# giả lập INT8 trên laptop (trùng chip ~99,6%) — dùng cho Tampere/ROSEBUD hoặc thử nhanh
$PY hailo/infer_emulator.py --har hailo/build/${T}_quantized.har --ctx quantized \
  --images ~/datasets/rosebud/hd/HD/images --out preds/rosebud/${RUN}_int8          # ~30 phút / 549 ảnh
$PY hailo/infer_emulator.py --har hailo/build/${T}_quantized.har --ctx quantized \
  --mods ~/datasets/mods --mods-sequences kope103-00036460-00039500 --out preds/mods_emu/$T
```

== Chạy trên Raspberry Pi 5 + Hailo-8L

```bash
scp hailo/build/${T}max.hef an@raspberrypi.local:WaRS/hef/        # từ laptop
ssh an@raspberrypi.local
cd ~/WaRS
hailortcli parse-hef hef/e7_c64noeqmax.hef        # xem dòng "Number of contexts"
hailortcli benchmark -t 15 hef/e7_c64noeqmax.hef  # FPS và độ trễ trên chip
# FPS đầu–cuối (1 lượt làm nóng + 3 lượt đo, trung vị) trên 303 khung MODS
.venv/bin/python pi/run.py --hef hef/e7_c64noeqmax.hef --images ~/datasets/mods_timing --out results/e2e_mods/e7
# MODS INT8 (~20 phút) — mask màu MODS, rồi chép về laptop để chấm
.venv/bin/python pi/run.py --hef hef/e7_c64noeqmax.hef --mods ~/datasets/mods --out results/mods/e7_int8
# video hoặc camera (0 = camera USB); --hfov: góc nhìn ngang của camera (độ) để tính hướng vật cản
.venv/bin/python pi/run.py --hef hef/e7_c64noeqmax.hef --video <file.mp4|0> --out results/video_e7 --hfov 70 --vis
sudo shutdown -h now                               # tắt Pi đúng cách
```
Trên laptop: `rsync -a --exclude timing.json an@raspberrypi.local:WaRS/results/mods/e7_int8 preds/mods/` rồi chấm như
mục 11.4.

== So sánh VLM

```bash
# 1) configs/kaggle_run.yaml: run kind: vlm, model: owlv2 | paligemma2 | qwen25vl; Save Version trên Kaggle
#    (tập con MODS: configs/mods_vlm_subset.txt, dataset Kaggle mods-vlm-subset)
# 2) tải output về ~/Downloads/results_VLM, chấm cả bản thô và bản đã lọc:
D=~/Downloads/results_VLM/runs MODELS="vlm_paligemma2 vlm_qwen25vl vlm_owlv2" THR=0.2 tools/score_vlm.sh
# 3) eWaSR-Lite trên cùng tập con (mốc so sánh)
python tools/eval_mods.py --pred preds/mods/e7_ewasr_h_lite_c64noeqmax_int8 --mods-root ~/datasets/mods \
  --sequences $(cat configs/mods_vlm_subset.txt) --out-json results/mods_vlm/e7_int8.json
```
Chạy một VLM trên máy có GPU (không qua Kaggle): `python tools/vlm_detect.py --model owlv2 --mods-root ~/datasets/mods
--out out/owlv2` (thêm `--limit 5` để thử nhanh; `--images <thư mục>` cho ảnh bất kỳ).

== Video demo

```bash
# So sánh eWaSR-Lite với 3 VLM trên một sequence MODS (lưới 2×2); --realtime mô phỏng độ trễ
python tools/make_compare_video.py --seq kope103-00036460-00039500 \
  --mask-dir preds/mods_emu/e7_lars_int8 --ewasr-name "eWaSR-Lite (trained on LaRS)" \
  --boxes "OWLv2=$D/vlm_owlv2/boxes.json:0.2" "PaliGemma 2=$D/vlm_paligemma2/boxes.json" \
          "Qwen2.5-VL-3B=$D/vlm_qwen25vl/boxes.json" \
  --out results/demo/compare_vlm_mods.mp4 [--realtime --fps 2]

# Trình chiếu mask nhiều mô hình trên một thư mục ảnh (Tampere, ROSEBUD, LaRS test...)
python tools/make_mask_video.py --images ~/datasets/rosebud/hd/HD/images --every 4 --title "ROSEBUD" \
  --masks "eWaSR-Lite / MaSTr1325=preds/rosebud/e7_ewasr_h_lite_fp32/masks" \
          "eWaSR-Lite / LaRS=preds/rosebud/e7_ewasr_h_lite_lars_fp32/masks" \
          "eWaSR-Lite / LaRS INT8=preds/rosebud/e7_ewasr_h_lite_lars_int8/masks" \
  --out results/demo/rosebud_e7.mp4

# Ảnh tô màu cho một thư mục bất kỳ
python tools/predict.py --onnx $ONNX --images <thư mục ảnh> --out preds/demo --vis
```

== Hình và bài báo

```bash
.venv/bin/python tools/make_qual_figure.py                       # paper/figs/qual.png
third_party/.venv-mods/bin/python tools/make_arch_figure.py      # sơ đồ kiến trúc
third_party/.venv-mods/bin/python tools/make_plots.py            # đồ thị γ2, đánh đổi, bộ calib
```
Bài báo: file Word `paper/eej/WaRS_EEJ_manuscript.docx` là bản gốc, sửa trong Word; bối cảnh ở `paper/CONTEXT.md`.
*Mọi con số trong bài phải truy được về một file trong `docs/data/`.*

== Khi có lỗi

#figure(
  table(columns: (1fr, 1.6fr),
    [Hiện tượng], [Cách xử lý],
    [Kaggle báo `partial` / một run `failed`], [tab *Logs*, tìm `[<tên run>] LỖI` hoặc `Traceback`; các run khác vẫn có kết quả],
    [Compile bị "Killed"], [hết RAM: tắt việc khác; chạy bước 2 `--from-quantized` riêng],
    [Máy tắt giữa chừng], [chạy lại đúng lệnh; dự đoán/chấm/compile bỏ qua phần đã xong],
    [`ssh` không vào được Pi], [Pi chưa bật hoặc khác mạng: `ping raspberrypi.local`],
    [INT8 lệch nhiều so với FP32], [thử bộ calib khác (`--calib-seed`); luôn chấm bằng benchmark, không chỉ so pixel],
    [`predict.py` không thấy ảnh], [kiểm tra đuôi file (`.jpg`, `.jpeg`, `.png` đều được) và đường dẫn `--images`],
    [Mask toàn một màu / sai lệch lạ], [kiểm tra chuẩn hóa: ONNX cần ảnh đã chuẩn hóa ImageNet; HEF cần `uint8` chưa chuẩn hóa],
  ),
  caption: [Lỗi thường gặp.],
)
