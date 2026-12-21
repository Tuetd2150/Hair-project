# HAIR Restore – Android app + experiments

Ứng dụng Android (Kotlin, ONNX Runtime) phục hồi ảnh bằng mô hình **HAIR** (Hypernetworks-based All-in-One Image Restoration) và bộ script thực nghiệm 5 loại suy giảm.

## 1. Nguồn mô hình và trọng số

| Hạng mục | Giá trị |
|---|---|
| Bài báo | [HAIR, arXiv:2408.08091](https://arxiv.org/abs/2408.08091) |
| Repository chính thức | https://github.com/jin-cao-tma/HAIR (clone tại `repos/HAIR`) |
| Checkpoint | `hair3d.ckpt` từ [ckpt/README.md](https://github.com/jin-cao-tma/HAIR/blob/main/ckpt/README.md) |
| Nguồn tải | https://drive.google.com/file/d/1Zr0gy8MPFI6q0rytGXuqyqLKrk8bBeQg/view |
| Dung lượng | 343.531.237 bytes |
| SHA-256 | `d78656651c38af997253284eb3908907bd7c84da61f241c33e32e6aef8972559` (đã xác minh lại khi tải) |
| Phạm vi đã huấn luyện | Denoising, Deraining, Dehazing (3D) – **không có** Deblurring / Enhancement |

## 2. Kết quả thực nghiệm trên tập test

Chạy bằng `scripts/evaluate_5d.py` trên CPU, tiled inference 128 px / overlap 32 px. Mỗi loại 2–3 ảnh lấy từ tập test tương ứng.

| Tác vụ | Tập test | Trong phạm vi checkpoint | PSNR (trước → sau) | SSIM (trước → sau) |
|---|---|---|---|---|
| Denoising (sigma=25) | BSD68 | Có | 20,40 → **29,31** dB | 0,4856 → **0,8868** |
| Deraining | Rain100L | Có | 25,64 → **36,91** dB | 0,8430 → **0,9793** |
| Dehazing | SOTS (outdoor, 500 ảnh) | Có | 16,26 → **27,17** dB | 0,7720 → **0,9278** |
| Deblurring | GoPro test | **Không (OOD)** | 22,68 → 21,68 dB | 0,7087 → 0,6898 |
| Enhancement | LOL-v1 eval15 | **Không (OOD)** | 6,49 → 6,41 dB | 0,2260 → 0,2149 |

Kết quả đầy đủ theo từng ảnh: `results/eval_pytorch.json`, `results/eval_onnx.json` (hai file riêng biệt, không ghi đè lẫn nhau). `scripts/merge_results.py` chỉ tạo `results/eval_merged.json` để so sánh, không sửa report gốc. Ảnh vào/ra/lưu tại `results/<task>/`.

Diễn giải:
- Ba tác vụ trong phạm vi checkpoint được phục hồi rõ rệt.
- Deblurring và Enhancement là **thử nghiệm ngoài phân phối (OOD)** với cùng checkpoint 3D, không phải HAIR 5D đã huấn luyện; chất lượng không tăng (thậm chí giảm nhẹ), phù hợp với việc checkpoint không được huấn luyện cho hai tác vụ này.
- ONNX Runtime cho kết quả trùng khớp PyTorch (cùng PSNR/SSIM đến 2 chữ số), sai khác tensor tối đa ~9e-7.

## 3. Xuất ONNX

`scripts/export_onnx.py` xuất đồ thị với batch cố định 1, kích thước 128×128 (do HyConv2d dùng grouped convolution phụ thuộc batch), **opset 18** (dùng torch ≥ 2.6; ép opset 17 gây lỗi version converter với onnx/onnxscript mới).

- `export/hair3d.onnx` + `export/hair3d.onnx.data` (theo chuẩn external data)
- `export/hair3d_single.onnx` – gộp trọng số vào một file (120.296.882 bytes) để đóng gói vào APK.

## 4. Ứng dụng Android

Thư mục `app-android/`:
- `minSdk 29` (Android 10), `targetSdk 35`, Kotlin 2.0, AGP 8.7.3, ONNX Runtime Android 1.20.0.
- `HairRestorer.kt`: nạp model từ assets, chạy tiled inference 128 px / overlap 32 px, ghép trung bình vùng chồng lấn.
- `ImageUtils.kt`: đọc ảnh gallery (EXIF), thêm nhiễu Gaussian cho demo denoise, chuyển Bitmap ↔ float RGB.
- `MainActivity.kt`: chọn ảnh, chọn 1 trong 5 tác vụ, phục hồi, lưu kết quả vào `Pictures/HairRestore`.
- Giao diện ghi rõ tác vụ nào nằm trong phạm vi checkpoint và tác vụ nào là thử nghiệm OOD.

APK debug đã build: `app-android/app/build/outputs/apk/debug/app-debug.apk` (~206 MB, gồm model và native ONNX Runtime cho mọi ABI).

**Hiệu năng:** tiled inference 128px/overlap 32px rất nặng trên CPU. Trên PC đo được ~50–60s cho ảnh 481×321 và ~4–5 phút cho ảnh 1280×720 (ONNX chậm hơn PyTorch ~30%). App giới hạn ảnh đầu vào ở 768px (`ImageUtils.loadBitmap`) để tránh thời gian chờ quá lâu; nên test thêm trên thiết bị thật trước khi demo ảnh lớn.

### Chưa kiểm chứng
Máy phát triển không có điện thoại/emulator kết nối (`adb devices` rỗng), nên app **chưa được chạy trên thiết bị Android thật**. Cần cài `app-debug.apk` lên máy Android 10+ để kiểm tra thực tế.

## 5. Cách tái lập

```powershell
# 1. Môi trường Python
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install onnx onnxruntime onnxscript einops numpy pillow scikit-image gdown huggingface_hub

# 2. Mã nguồn + checkpoint
git clone https://github.com/jin-cao-tma/HAIR.git repos/HAIR
.\.venv\Scripts\python.exe -m gdown "https://drive.google.com/uc?id=1Zr0gy8MPFI6q0rytGXuqyqLKrk8bBeQg" -O repos/HAIR/ckpt/hair3d.ckpt

# 3. Dữ liệu test
.\.venv\Scripts\python.exe scripts\prepare_data.py --tasks bsd68 rain100l sots lol gopro

# 4. Đánh giá 5 loại suy giảm
.\.venv\Scripts\python.exe scripts\evaluate_5d.py --n 3

# 5. Xuất ONNX
.\.venv\Scripts\python.exe scripts\export_onnx.py
.\.venv\Scripts\python.exe scripts\merge_onnx.py

# 6. Build APK
$env:ANDROID_HOME="C:\download\Hair-project\tools\android-sdk"
cd app-android
..\tools\gradle-8.11.1\bin\gradle.bat assembleDebug
```

Hoặc chạy một lệnh tự động (tạo venv, clone HAIR, tải checkpoint, export ONNX, tạo `local.properties`, build APK):

```powershell
.\scripts\setup_android.ps1 -SdkDir "C:\Users\me\AppData\Local\Android\Sdk"
```


## 6. Bộ dữ liệu test đã chuẩn bị

| Tác vụ | Nguồn | Số ảnh |
|---|---|---|
| Denoising | BSD68 subset của HF `delta-prox/BSD500` | 31 |
| Deraining | HF `dronefreak/Rain13K` – `test/Rain100L` | 100 cặp |
| Dehazing | HF `desonglll/reside-SOTS` – SOTS indoor | 500 cặp |
| Deblurring | HF `HanzhouLiu/GoPro_Deblur` – 5 cặp từ sequence `GOPR0868_11_00` | 5 cặp |
| Enhancement | HF `Liruizhi/LOLv1` – test (eval15) | 15 cặp |
