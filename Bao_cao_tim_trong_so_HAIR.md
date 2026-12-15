# BÁO CÁO TÌM KIẾM VÀ KIỂM CHỨNG TRỌNG SỐ HAIR

**Bài tập lớn:** Ứng dụng phục hồi ảnh All-in-One trên Android  
**Mô hình:** HAIR – Hypernetworks-based All-in-One Image Restoration (Res-HAIR)  
**Phạm vi:** Tìm trọng số đã huấn luyện, kiểm chứng khả năng nạp mô hình và bàn giao cho thành viên phát triển ứng dụng  
**Ngày tổng hợp:** 15/12/2026  
**Trạng thái:** Đã tìm và kiểm chứng checkpoint HAIR 3D; chưa tìm được checkpoint HAIR 5D phù hợp.

---

## 1. Tóm tắt kết quả

Nhóm lựa chọn HAIR theo danh sách mô hình của bài tập lớn. Bài báo HAIR công bố thực nghiệm trên cả thiết lập ba và năm loại suy giảm, nhưng repository chính thức công khai mã nguồn và checkpoint cho thiết lập ba loại suy giảm (3D).

Quá trình thực hiện đã tìm được file `hair3d.ckpt` từ nguồn chính thức, tải về máy, đối chiếu dung lượng và SHA-256, nạp toàn bộ tham số vào kiến trúc HAIR bằng `strict=True` và chạy forward thành công trên CPU. Môi trường PyTorch cũng nhận diện được GPU NVIDIA RTX 2050. Sau đó, nhóm dừng phương án tự huấn luyện vì không thuộc phạm vi nhiệm vụ tìm trọng số và máy cá nhân có hạn chế tài nguyên.

| Tác vụ | Tên tiếng Việt | Trạng thái checkpoint HAIR |
|---|---|---|
| Denoising | Khử nhiễu | Có trong `hair3d.ckpt` |
| Deraining | Khử mưa | Có trong `hair3d.ckpt` |
| Dehazing | Khử sương mù | Có trong `hair3d.ckpt` |
| Deblurring | Khử mờ | Chưa tìm được trọng số HAIR đã huấn luyện cho tác vụ này |
| Low-light Enhancement | Tăng cường ảnh thiếu sáng | Chưa tìm được trọng số HAIR đã huấn luyện cho tác vụ này |

**Kết luận:** Đã xác minh được một checkpoint chính thức bao phủ 3/5 tác vụ; không phải ba checkpoint riêng biệt. Chưa có căn cứ để kết luận đã hoàn thành yêu cầu HAIR 5D. Khuyến nghị bàn giao HAIR 3D ngay cho thành viên làm app; hai tác vụ còn thiếu phải được quản lý bằng trạng thái chưa hỗ trợ hoặc thử nghiệm, hoặc xử lý bằng phương án bổ sung được giảng viên chấp thuận.

---

## 2. Yêu cầu bài tập và phạm vi công việc

Theo thông báo bài tập lớn trên Teams do nhóm cung cấp:

- Nhóm gồm ba thành viên, chọn một mô hình trong Bảng III của bài báo khảo sát *A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends*.
- Tìm repository GitHub tương ứng và trọng số mô hình đã huấn luyện.
- Xây dựng ứng dụng Android sử dụng mô hình để phục hồi ảnh. Phiên bản Android tối thiểu là Android 10.0 (API 29).
- Nếu mô hình có năm loại suy giảm, thử nghiệm trên cả năm loại, mỗi loại lấy một số ảnh từ tập test theo bài báo tương ứng.
- Đánh giá ảnh trước và sau phục hồi bằng YOLO theo tác vụ segmentation hoặc object detection, so sánh mAP và thực hiện trên Android. Nên thống nhất với giảng viên nếu cần chạy cả hai nhánh đánh giá độc lập.
- Giảng viên có thông báo thay thế ba mô hình thiếu checkpoint và cung cấp một thư mục Google Drive chứa trọng số liên quan. Thư mục này đã được kiểm tra tại Mục 4.5.

Phần việc cá nhân tập trung vào tìm checkpoint, xác minh nguồn và bàn giao. Việc tích hợp Android, xuất định dạng mô hình chạy trên thiết bị và đánh giá chất lượng ảnh là các bước phối hợp với thành viên phát triển app và thành viên kiểm thử.

Ràng buộc đã thống nhất: ưu tiên giữ nguyên HAIR, không tự huấn luyện lại trên máy cá nhân, không liên hệ được tác giả, không dùng trọng số của kiến trúc khác rồi gọi đó là HAIR.

## 3. Xác định mô hình và checkpoint chính thức

### 3.1. Tài liệu gốc

- Bài báo: [HAIR: Hypernetworks-based All-in-One Image Restoration](https://arxiv.org/abs/2408.08091) [1].
- Tác giả: Jin Cao, Yi Cao, Li Pang, Deyu Meng, Xiangyong Cao.
- Repository: [jin-cao-tma/HAIR](https://github.com/jin-cao-tma/HAIR) [2].
- Nguồn trọng số: [ckpt/README.md](https://github.com/jin-cao-tma/HAIR/blob/main/ckpt/README.md) [3].
- Link tải trực tiếp qua trang Drive: [hair3d.ckpt](https://drive.google.com/file/d/1Zr0gy8MPFI6q0rytGXuqyqLKrk8bBeQg/view) [4].

HAIR sử dụng mạng trích xuất thông tin suy giảm và Hyper Selecting Net để tạo các tham số phụ thuộc ảnh đầu vào. Kiến trúc không yêu cầu người dùng truyền ID tác vụ vào hàm forward. Điều này cho phép một checkpoint phục vụ nhiều dạng suy giảm đã được huấn luyện. Tuy nhiên, việc mô hình nhận được một tensor ảnh bất kỳ không chứng minh nó đã học cách xử lý mọi dạng suy giảm.

README chính thức [2] mô tả repository dành cho 3D và dẫn sang IDR để tham khảo thiết lập 5D. File `ckpt/README.md` [3] xác định rõ trọng số công bố là cho ba loại suy giảm. Các mức nhiễu Gaussian 15, 25, 50 trong cấu hình denoising không phải ba tác vụ độc lập; chúng đều thuộc Denoising.

### 3.2. Thông tin checkpoint thu thập được

| Thuộc tính | Giá trị |
|---|---|
| Tên file | `hair3d.ckpt` |
| Loại | Checkpoint PyTorch/Lightning |
| Dung lượng chính xác | 343.531.237 bytes (~327,62 MiB; ~343,53 MB) |
| Số tham số mô hình từ kiểm tra thực tế | 28.559.846 |
| SHA-256 | `d78656651c38af997253284eb3908907bd7c84da61f241c33e32e6aef8972559` |
| Nguồn | Google Drive được dẫn từ repository chính thức |
| Kiến trúc đích | `net.HAIR.HAIR` với cấu hình mặc định của mã nguồn gốc |
| Phạm vi đã huấn luyện theo tài liệu | Denoising, Deraining, Dehazing |
| Kết quả xác minh | Khớp dung lượng và SHA-256; strict loading và forward CPU thành công |

Không giải nén hoặc đổi đuôi checkpoint dù công cụ lưu trữ nhận diện nó là ZIP. Đây là định dạng tuần tự hóa của PyTorch. Không đổi tên `hair3d.ckpt` thành `hair5d.ckpt` để giả định rằng nó có khả năng 5D.

## 4. Nhật ký tìm kiếm trọng số chưa công bố

### 4.1. Repository và các kênh phát hành chính thức

Đã kiểm tra repository, README, thư mục `ckpt`, các nhánh, GitHub Releases và GitHub Actions Artifacts. Tại lần kiểm tra trong quá trình thực hiện:

| Vị trí | Kết quả |
|---|---|
| `ckpt/README.md` | Chỉ dẫn tới checkpoint 3D [3] |
| GitHub Releases | API trả danh sách rỗng [5] |
| Branches | Chỉ có nhánh `main` trong kết quả kiểm tra [5] |
| Actions Artifacts | Không có artifact trong kết quả API [5] |
| Tìm kiếm mã nguồn GitHub theo `hair5d.ckpt` | Không có kết quả phù hợp |
| `options.py`, `utils/dataset_utils.py` | Pipeline huấn luyện công khai thực tế triển khai ba nhóm tác vụ; không có đầy đủ loader cho 5D [6] |

Revision của repository chính thức quan sát được khi rà soát trên GitHub: `2a7af063a51d4fe1b9f4d86cacd47548a9de3ba6`. Chưa ghi nhận `git rev-parse HEAD` tại máy người thực hiện; thành viên app cần ghi lại revision cụ thể khi xuất model.

### 4.2. Phản hồi của tác giả

[Issue #5 – Pretrained Model (Task-5)](https://github.com/jin-cao-tma/HAIR/issues/5) [7] hỏi trực tiếp về trọng số cho dehazing, deraining, denoising, deblurring và enhancement.

- Ngày 15/10/2024: tác giả trả lời rằng lúc đó chưa có sẵn trọng số cho thiết lập Task-5; có dự định huấn luyện lại và công bố sau, hoặc người dùng tự huấn luyện theo bài báo.
- Ngày 22/10/2024: người đặt câu hỏi phản hồi cảm ơn.
- Trong toàn bộ bình luận truy xuất được tại lần kiểm tra, chưa có link tải HAIR 5D mới. Issue vẫn mở.

Đây là căn cứ trực tiếp giải thích việc không tìm thấy checkpoint 5D trên kênh chính thức, nhưng không đủ để chứng minh rằng mọi bản checkpoint 5D trên Internet đều không tồn tại.

Ngoài ra, [Issue #7 – Wrong state_dict](https://github.com/jin-cao-tma/HAIR/issues/7) [8] có báo cáo lỗi không tương thích tham số liên quan tới `feature.mid.attn_1`. Vì vậy, nhóm đã kiểm tra bằng strict loading thay vì bỏ qua các khóa tham số không khớp. Kết quả trên máy thực tế đã đạt, không cần chỉnh kiến trúc HAIR.

### 4.3. Các bản fork và bản sao mã nguồn

Đã truy xuất cây thư mục nhánh `main` và danh sách releases của năm bản fork sau:

| Repository | Kết quả |
|---|---|
| [techthiyanes/HAIR](https://github.com/techthiyanes/HAIR) | Không có checkpoint mới trong cây mã nguồn hoặc releases đã kiểm tra |
| [IP-Restoration/HAIR](https://github.com/IP-Restoration/HAIR) | Tương tự |
| [whuhxb/HAIR](https://github.com/whuhxb/HAIR) | Tương tự |
| [ngeorger/HAIR](https://github.com/ngeorger/HAIR) | Tương tự |
| [JackZhouSz/HAIR](https://github.com/JackZhouSz/HAIR) | Tương tự |
| [korvin2000/arch_research – HAIR](https://github.com/korvin2000/arch_research/tree/main/HAIR) | Có bản sao mã kiến trúc và README, vẫn dẫn tới link 3D |

Năm bản fork trên có cùng Git blob SHA của `ckpt/README.md` là `61fa5944b314e058a8daa06b8141982584ec7086`, tương ứng cùng nội dung hướng dẫn tải 3D.

### 4.4. Các nguồn nghiên cứu và kho mô hình khác

Đã tìm kiếm công khai trên Hugging Face, các trang lập chỉ mục bài báo/benchmark, các công trình liên quan và repository mã nguồn tái triển khai. Chưa xác minh được checkpoint HAIR 5D hoặc checkpoint HAIR riêng cho Deblurring/Enhancement có nguồn đáng tin cậy. Một số trang/API Hugging Face không truy cập trực tiếp được nên việc tìm kiếm không thể xem là bao phủ toàn bộ kho.

IDR được HAIR dẫn chiếu để tham khảo thiết lập dữ liệu và thực nghiệm 5D, nhưng trọng số của IDR không phải trọng số HAIR. Tương tự, AdaIR có thiết lập 5D và nguồn pretrained model [11], nhưng là kiến trúc khác. Không được nạp các file này vào HAIR rồi coi là checkpoint tương thích.

ModelScope, Kaggle Models, Zenodo, Figshare và các nguồn chia sẻ độc lập là hướng rà soát bổ sung đã được đề xuất nhưng chưa hoàn thành kiểm tra đầy đủ. Không ghi nhận kết luận âm tính tuyệt đối cho các nguồn chưa kiểm tra.

### 4.5. Kiểm tra thư mục Google Drive của giảng viên

Đã truy cập trực tiếp thư mục [dcpt_ckpt](https://drive.google.com/drive/folders/17XKKgX3gbEWoma6ZQeRh8Dfazxy1iQpj) [9]. Kết quả listing trả về năm file, không có thư mục con hay checkpoint HAIR trong danh sách:

| Tên file | Dung lượng (bytes) | Dung lượng (MiB) | Liên kết |
|---|---:|---:|---|
| `dcpt_nafnet_5d.pth` | 543.566.686 | 518,39 | [Drive](https://drive.google.com/file/d/1Ii38f4ZiP_mjiYJdHClrq4J9h1kV17NL/view) |
| `dcpt_promptir_5d.pth` | 283.417.806 | 270,29 | [Drive](https://drive.google.com/file/d/1vyDh3vtnGWICI1Me_G5uA7Y2bf4AgQph/view) |
| `dcpt_restormer_5d.pth` | 209.216.986 | 199,52 | [Drive](https://drive.google.com/file/d/1JaaNxMi9kfc3bJnYQGRrbtv2Lvpi1DmA/view) |
| `dcpt_swinir_5d.pth` | 92.012.330 | 87,75 | [Drive](https://drive.google.com/file/d/1M8dzh4kD6ILHS4rE5oOJUzoMR0K9sIDW/view) |
| `dcpt_nafnet_cdd.pth` | 543.566.686 | 518,39 | [Drive](https://drive.google.com/file/d/1tj4WKAvJs598b6KjdstJ9Y1L6TJAi2Ug/view) |

Các file này thuộc nhóm mô hình DCPT theo tên file và tài liệu repository [10]. DCPT là phương pháp pre-training dựa trên phân loại suy giảm, được áp dụng cho nhiều backbone. Dù HAIR có nền tảng Restormer, Restormer + DCPT không có cùng toàn bộ kiến trúc và tham số Hypernetwork của HAIR.

**Kết luận:** Đây là nguồn phương án thay thế nếu giảng viên cho phép; không có file nào được xác định là checkpoint HAIR 5D. Nhóm chỉ đọc danh sách và metadata, chưa tải/nạp/đánh giá các file DCPT. Không tự nhận rằng các checkpoint này đã hoạt động trên Android.

---

## 5. Quá trình cài đặt và kiểm chứng thực tế

### 5.1. Clone và chuẩn bị mã nguồn

Trên Windows PowerShell, đã clone repository HAIR chính thức và tích hợp tạm bộ mã mở rộng HAIR 5D để kiểm tra checkpoint và khảo sát phương án fine-tune:

```powershell
git clone https://github.com/jin-cao-tma/HAIR.git
```

Đường dẫn dự án hiện tại:

```text
C:\Tue_TD\Hust\Mobile\HAIR_5D_Patch\HAIR\
```

Checkpoint được đặt ở `ckpt\hair3d.ckpt` trong thư mục này. Mã nguồn mạng `net/HAIR.py` và `utils/ResNet.py` không bị chỉnh sửa.

### 5.2. Xác minh file tải xuống

Các lệnh đã thực hiện:

```powershell
(Get-Item .\ckpt\hair3d.ckpt).Length
Get-FileHash .\ckpt\hair3d.ckpt -Algorithm SHA256
```

Kết quả ghi nhận:

```text
343531237
D78656651C38AF997253284EB3908907BD7C84DA61F241C33E32E6AEF8972559
```

Cả hai thông số khớp metadata nguồn tải. Đây là xác minh tính toàn vẹn checkpoint, không phải kiểm thử chất lượng phục hồi.

### 5.3. Môi trường kiểm thử đã sử dụng

| Thành phần | Thông số thực tế |
|---|---|
| Hệ điều hành | Windows, PowerShell/VS Code |
| CPU | AMD Ryzen 7 7435HS, 8 nhân / 16 luồng |
| RAM | 15,82 GB theo log hệ thống |
| GPU | NVIDIA GeForce RTX 2050, 4096 MiB VRAM |
| NVIDIA driver | 566.07; `nvidia-smi` báo CUDA 12.7 |
| Python | 3.13.14 |
| PyTorch | 2.9.1+cu126 |
| CUDA runtime PyTorch | 12.6 |
| Torchvision | 0.24.1+cu126 |
| Lightning | 2.6.6 |
| Thư viện bổ sung | einops, numpy, Pillow, scikit-image |

Môi trường riêng `.venv` đã được tạo, cài đặt thành công và kiểm tra `pip check` không báo xung đột. PyTorch nhận GPU với `CUDA available: True`; các import HAIR và thư viện liên quan đều thành công.

### 5.4. Kết quả strict loading và forward

Lệnh kiểm tra trong bộ Patch tạm thời:

```powershell
python check_hair_checkpoint.py --ckpt ckpt/hair3d.ckpt
```

Kết quả Terminal (trích nguyên văn):

```text
CHECK PASSED
Checkpoint: ckpt/hair3d.ckpt
Output shape: (1, 3, 128, 128)
Parameter count: 28,559,846
This proves strict loading and forward execution, not five-task restoration quality.
```

Bài kiểm tra dùng `strict=True`, đầu vào RGB ngẫu nhiên kích thước `1×3×128×128`, đầu ra đúng kích thước và hữu hạn. Như vậy, không có lỗi thiếu/thừa key hoặc sai shape ở lần kiểm tra checkpoint này.

Đã thực hiện bước thử inference GPU bằng script `verify_hair5d.py`. Log được gửi ở bước sau chỉ trích dòng cảnh báo cuối `A random-input smoke test does not prove five-task image quality.`; không lưu đầy đủ dòng kết quả GPU. Vì thế, báo cáo xác nhận CUDA khả dụng và forward CPU đạt, còn thông số inference GPU cụ thể cần tái kiểm tra nếu dùng làm minh chứng nghiệm thu.

**Chưa thực hiện:** đánh giá ảnh thật có ground truth, đo PSNR/SSIM, đo mAP YOLO, xuất ONNX/ORT hoặc chạy trên điện thoại. Không có số liệu chất lượng do nhóm đo ở thời điểm bàn giao này.

## 6. Phương án huấn luyện 5D đã khảo sát và lý do dừng

Ban đầu đã chuẩn bị bộ `HAIR_5D_Patch` gồm tám file:

- `hair5d_model.py`, `hair5d_dataset.py`, `train_hair5d.py`;
- `check_hair_checkpoint.py`, `verify_hair5d.py`, `evaluate_hair5d.py`;
- `README_HAIR_5D.md`, `requirements_hair5d.txt`.

Ý tưởng là giữ nguyên kiến trúc HAIR, khởi tạo từ checkpoint 3D và fine-tune với dữ liệu cân bằng cả năm tác vụ, không chỉ hai tác vụ mới, nhằm hạn chế suy giảm khả năng của ba tác vụ cũ. Đã tạo cấu trúc thư mục Train/Test để khảo sát chuẩn hóa dữ liệu, chưa tải bộ dữ liệu đầy đủ hay chạy huấn luyện thực tế.

| Tác vụ | Dataset huấn luyện dự kiến | Tập test tham chiếu |
|---|---|---|
| Denoising | BSD400 + WED | BSD68, nhiễu Gaussian sigma=25 cho benchmark 5D |
| Deraining | Train100L/RainTrainL | Rain100L |
| Dehazing | RESIDE OTS | SOTS |
| Deblurring | GoPro Train | GoPro Test |
| Enhancement | LOL-v1 (our485) | LOL-v1 (eval15) |

Tham chiếu dữ liệu: [INSTALL.md](https://github.com/jin-cao-tma/HAIR/blob/main/INSTALL.md) [6] và bài báo [1].

Phương án tự huấn luyện được dừng vì nhiệm vụ chính là tìm trọng số đã huấn luyện, ổ C hạn chế và RTX 2050 chỉ có 4 GB VRAM. Fine-tune quy mô nhỏ có thể khảo sát nhưng không có bảo đảm sẽ đủ tài nguyên hay tái lập chất lượng 5D. Việc chuyển sang GPU đám mây cũng sẽ phát sinh công việc và có thể phát sinh chi phí, không phải phương án đã được nhóm chọn.

### 6.1. Dọn dẹp môi trường sau khi dừng

Đã xóa cache pip (trước khi dọn có 2.835,7 MB HTTP cache), môi trường `.venv`, PyTorch/CUDA runtime và các thư viện nằm trong môi trường này, tám file Patch cùng bản sao, thư mục Train/Test rỗng và `__pycache__` trong HAIR. Lần `pip cache purge` đầu tiên báo `WinError 5`; sau đó đã xử lý bằng PowerShell và HTTP cache về 0 bytes, số cached wheels về 0.

Kiểm tra `Test-Path .\.venv` trả `False`. Sau dọn dẹp, `git status --short` chỉ còn:

```text
?? ckpt/hair3d.ckpt
```

Các file do Git theo dõi không có thay đổi. Checkpoint vẫn có dung lượng 343.531.237 bytes. SHA-256 đã được xác minh trước dọn dẹp; nên tính lại hash khi chuyển file cho người khác. Dung lượng trống ổ C sau dọn là 15,52 GB theo PowerShell. Không có số đo ổ C trước dọn để tính chính xác tổng dung lượng giải phóng.

Python hệ thống, Git, driver NVIDIA, mã nguồn HAIR gốc và checkpoint chính thức được giữ lại. Các script kiểm tra trong Patch không còn ở thư mục dự án hiện tại; nếu cần lặp lại kiểm thử, dùng script nạp checkpoint độc lập hoặc lấy lại bản Patch đã lưu. Không có `hair5d.ckpt` do nhóm huấn luyện.

---

## 7. Bàn giao cho thành viên làm ứng dụng Android

### 7.1. Thành phần bàn giao ngay

| Thành phần | Vị trí / thông tin | Trạng thái |
|---|---|---|
| Repository HAIR | https://github.com/jin-cao-tma/HAIR | Có |
| Checkpoint 3D | `HAIR/ckpt/hair3d.ckpt`; link [4] | Có, đã kiểm chứng |
| Thông số và SHA-256 | Mục 3.2 | Có |
| Log kiểm chứng | Mục 5.4; lưu log Terminal gốc nếu cần | Có |
| Checkpoint 5D | Chưa tìm được | Thiếu |
| Model ONNX/ORT hoặc định dạng mobile khác | Chưa xuất | Thành viên app cần thực hiện |
| App chạy trên Android 10+ | Chưa kiểm chứng trong phần việc này | Thành viên app cần thực hiện |

Chỉ cần chuyển mã nguồn gốc và checkpoint 3D (hoặc link tải chính thức và SHA-256), không cần chuyển môi trường huấn luyện, bộ dataset huấn luyện hay cài lại PyTorch trên máy của người tìm trọng số.

### 7.2. Khuyến nghị về chuyển đổi và triển khai HAIR 3D

Đây là **quy trình đề xuất cho thành viên app**, chưa phải quy trình export đã chạy thành công:

1. Trên máy phát triển app, clone và chốt Git revision HAIR; tải `hair3d.ckpt`, đối chiếu SHA-256.
2. Dùng PyTorch đọc `state_dict`, bỏ đúng tiền tố `net.` của wrapper nếu nạp vào `HAIR()` trực tiếp, nạp với `strict=True`, chuyển model sang `eval()`. Không dùng `strict=False` để che lỗi.
3. Kiểm tra forward trên một ảnh thực trước khi export. Tách riêng model phục vụ inference; không đưa optimizer, trainer hoặc toàn bộ môi trường Lightning vào APK.
4. Thử xuất ONNX với batch cố định 1 và kích thước tile cố định 128×128 trước. Kiểm tra đồ thị, so sánh tensor/ảnh đầu ra ONNX Runtime với PyTorch trên cùng input, sau đó mới thử trên Android bằng `onnxruntime-android` [12].
5. HAIR có `HyConv2d` sinh kernel theo ảnh và dùng grouped convolution phụ thuộc batch. Đây là rủi ro tương thích export/runtime; nên cố định batch=1. Không thay kernel động bằng kernel tĩnh, vì làm vậy thay đổi hành vi HAIR. Nếu exporter hoặc runtime không hỗ trợ, cần chọn runtime/cách biểu diễn phép toán tương đương, kiểm tra lại sai khác đầu ra và ghi nhận blocker.
6. Mục tiêu ban đầu dùng CPU Execution Provider trên Android để có đường chạy đối chứng. Chỉ bật tăng tốc nếu kiểm tra tương thích và đo được lợi ích trên thiết bị thật. Không giả định mọi máy Android 10 đều chạy được GPU/NNAPI.
7. Ảnh lớn nên chia tile có overlap, phục hồi từng tile và ghép vùng chồng lấn bằng trung bình có trọng số hoặc theo logic `demo.py` gốc. Cần thử ranh giới tile và kiểm tra sai khác với inference toàn ảnh; Hypernetwork suy ra đặc trưng từ nội dung tile nên tiled inference không luôn cho kết quả giống toàn ảnh.
8. Đo độ trễ, peak RAM, kích thước model, lỗi và ảnh đầu ra trên điện thoại Android 10+ trước khi công bố chức năng hoạt động.

Có thể bắt đầu kiểm tra lại trên máy phát triển với đoạn mã tối giản sau (chạy từ root repo, môi trường PyTorch và einops đã cài):

```python
import torch
from net.HAIR import HAIR

# Chi nap checkpoint chinh thuc da doi chieu SHA-256.
ckpt = torch.load('ckpt/hair3d.ckpt', map_location='cpu', weights_only=True)
state = ckpt['state_dict']
assert all(k.startswith('net.') for k in state), 'Unexpected checkpoint keys'
state = {k.removeprefix('net.'): v for k, v in state.items()}
model = HAIR().eval()
model.load_state_dict(state, strict=True)

with torch.inference_mode():
    x = torch.rand(1, 3, 128, 128)
    y = model(x)
assert y.shape == x.shape and torch.isfinite(y).all()
print('HAIR 3D forward OK:', tuple(y.shape))
```

Đoạn mã minh họa cách nạp model trực tiếp, không phải script đã chạy lại sau khi xóa môi trường. Nếu `weights_only=True` báo lỗi deserialize metadata, kiểm tra nguồn, phiên bản PyTorch và loại đối tượng trong checkpoint trước khi chọn cách xử lý an toàn; không tự động bỏ giới hạn cho checkpoint không tin cậy.

### 7.3. Giao diện dữ liệu và yêu cầu bộ nhớ

| Hạng mục | Đề xuất ban đầu |
|---|---|
| Android tối thiểu | API 29 / Android 10 |
| Input | RGB, float32, NCHW `[1,3,H,W]`, chuẩn hóa về `[0,1]` |
| Output | RGB `[1,3,H,W]`, clip về `[0,1]` trước khi hiển thị/lưu ảnh |
| Kích thước export thử | `[1,3,128,128]` cố định |
| Tile overlap thử | 32 pixel; padding/ghép tile và crop về kích thước ảnh gốc |
| ID tác vụ | Chỉ phục vụ UI, định tuyến và thống kê; HAIR không nhận thêm ID tác vụ |
| Luồng ứng dụng | Chạy inference ngoài main thread, cho phép hủy, xử lý lỗi thiếu RAM |

Checkpoint hiện tại khoảng 327,62 MiB; 28.559.846 tham số nếu lưu FP32 thuần chiếm lý thuyết khoảng 108,95 MiB (chưa tính đồ thị, buffers, metadata, runtime và bộ nhớ kích hoạt). Đây là ước lượng, không phải kích thước file ONNX đã đo. Có thể khảo sát FP16 hoặc quantization sau khi bản FP32 chạy đúng và đánh giá lại chất lượng. Không giả định nén mô hình sẽ giải quyết thiếu checkpoint 5D.

## 8. Giải pháp xử lý hai tác vụ chưa tìm được trọng số

### 8.1. Phương án A — Giữ nguyên HAIR (khuyến nghị với lựa chọn hiện tại)

Triển khai một backend HAIR 3D cho Denoising, Deraining và Dehazing. Trong giao diện vẫn liệt kê năm loại suy giảm theo đề bài, nhưng hai loại chưa có trọng số phải có nhãn **Chưa hỗ trợ bởi checkpoint hiện tại**. Khi người dùng chọn Deblurring hoặc Enhancement, app giải thích giới hạn và không tự động báo phục hồi thành công.

Có thể cung cấp chế độ thử nghiệm ngoài phân phối huấn luyện (out-of-distribution, OOD) cho hai loại suy giảm, nếu nhóm muốn thực hiện khảo sát đúng đề bài: đưa ảnh mờ hoặc ảnh tối vào cùng checkpoint 3D, hiển thị cảnh báo, lưu ảnh gốc, đo chất lượng thực tế. Nếu kết quả tốt trên một vài ảnh, chỉ được báo là kết quả thử nghiệm của HAIR 3D trên dữ liệu ngoài phân phối; không được đổi trạng thái thành checkpoint HAIR 5D đã huấn luyện.

### 8.2. Phương án B — Xử lý bổ sung bằng thuật toán truyền thống (chỉ nếu được chấp thuận)

Nếu giảng viên cho phép app có thêm chức năng ngoài mô hình HAIR, có thể dùng xử lý ảnh truyền thống không cần checkpoint, tránh tải thêm bộ trọng số lớn. Đây là backend riêng, không phải tác vụ đã huấn luyện của HAIR:

| Tác vụ thiếu | Giải pháp bổ sung | Giới hạn |
|---|---|---|
| Low-light Enhancement | Gamma correction, CLAHE hoặc cân bằng sáng thích ứng | Có thể khuếch đại nhiễu, cháy vùng sáng hoặc thay đổi màu; không thay thế được learned enhancement |
| Deblurring | Unsharp masking cho ảnh hơi mềm; deconvolution (ví dụ Wiener) nếu có PSF/kernel blur hợp lý | Sharpening không khôi phục đầy đủ motion blur; PSF sai làm tăng ringing/nhiễu, không bảo đảm cải thiện mAP |

Lưu nhãn backend như `CLASSICAL_ENHANCE` hoặc `CLASSICAL_DEBLUR` và đánh giá riêng. Không dùng thuật toán truyền thống để tuyên bố có trọng số HAIR cho hai tác vụ còn thiếu.

### 8.3. Phương án C — Dùng thêm checkpoint đã huấn luyện của mô hình khác (cần phê duyệt)

Nếu tiêu chí bắt buộc là app xử lý được năm dạng suy giảm bằng AI mà không huấn luyện, một phương án có điều kiện là giữ HAIR 3D cho ba tác vụ và dùng backend khác cho hai tác vụ còn lại.

Các ứng viên có nguồn tham khảo:

- DCPT + SwinIR 5D, Restormer 5D, PromptIR 5D hoặc NAFNet 5D từ thư mục giảng viên [9], với repository và config inference tương ứng [10]. File SwinIR 5D nhỏ nhất trong bốn file 5D được liệt kê; có thể ưu tiên khảo sát tài nguyên, nhưng kích thước checkpoint không chứng minh tốc độ hay mức RAM thấp nhất trên Android.
- AdaIR [11], có thiết lập 5D và lệnh đánh giá được tài liệu chính thức mô tả. Đây là lựa chọn dự phòng ngoài HAIR, không phải mô hình đã được nhóm chấp thuận thay thế.

Mỗi backend cần nạp theo đúng kiến trúc, xuất và kiểm chứng Android riêng. Không trộn state dict, đổi tên file hay cố ép nạp checkpoint DCPT/AdaIR vào HAIR. Nếu dùng phương án này, tên báo cáo phải ghi rõ **ứng dụng hybrid nhiều mô hình**, không còn là HAIR All-in-One 5D thuần nhất. Việc thay toàn bộ HAIR bằng DCPT 5D/AdaIR 5D cũng cần quyết định mới của nhóm và giảng viên.

### 8.4. Quyết định đề xuất cho thành viên app

| Phương án | Giữ nguyên HAIR cho app | Có thể khảo sát cả 5 loại | Đáp ứng HAIR 5D đã huấn luyện? | Tình trạng |
|---|---|---|---|---|
| A: HAIR 3D + hai chế độ chưa hỗ trợ/OOD | Có | Có, nếu bật OOD có nhãn | Không | Có thể bắt đầu ngay |
| B: HAIR 3D + xử lý ảnh truyền thống | Có ở ba tác vụ | Có | Không | Chờ phê duyệt |
| C: HAIR 3D + backend AI khác | Có ở ba tác vụ | Có nếu backend được kiểm chứng | Không | Chờ phê duyệt |
| HAIR 5D pretrained thật | Có | Có | Có, sau kiểm chứng | Chưa tìm được |

Với các ràng buộc hiện tại, không có phương án nào đã xác minh để bảo đảm vừa giữ nguyên HAIR, vừa có checkpoint đã huấn luyện cho cả năm tác vụ, vừa không huấn luyện thêm. Không nên để thiếu checkpoint 5D làm đình trệ việc xây dựng các phần app 3D. Tuy nhiên, nếu yêu cầu môn học bắt buộc đúng một mô hình 5D, cần báo giảng viên để thống nhất ngoại lệ trước khi nghiệm thu.

### 8.5. Luồng định tuyến đề xuất trong app

```text
Chon anh -> Chon loai suy giam -> Kiem tra backend ho tro
    |-- Denoise / Derain / Dehaze -> HAIR 3D
    |-- Deblur / Enhance
          |-- Mac dinh -> Thong bao chua co checkpoint HAIR
          |-- Neu bat OOD -> HAIR 3D, danh dau THU NGHIEM
          |-- Neu duoc phep -> Backend bo sung, ghi dung ten
    -> Luu anh goc / anh ket qua / backend / thoi gian
    -> YOLO tren anh goc va anh ket qua (neu co)
    -> Tong hop chi so, trang thai, loi
```

Nên tách riêng trạng thái `SUPPORTED`, `UNSUPPORTED`, `EXPERIMENTAL`, `FALLBACK` và `ERROR`. Khi không có kết quả phục hồi, ảnh gốc có thể được hiển thị lại để người dùng không mất dữ liệu, nhưng phải ghi rõ đây là ảnh gốc, không phải ảnh đã phục hồi.

Ví dụ metadata khai báo phạm vi checkpoint hiện tại (đề xuất, chưa tích hợp vào app):

```json
{
  "model_id": "hair3d",
  "architecture": "HAIR",
  "source_checkpoint": "hair3d.ckpt",
  "trained_tasks": ["denoise", "derain", "dehaze"],
  "unverified_tasks": ["deblur", "enhance"],
  "enable_ood_experiment": false,
  "min_sdk": 29,
  "sha256": "d78656651c38af997253284eb3908907bd7c84da61f241c33e32e6aef8972559"
}
```

---

## 9. Hướng dẫn cho thành viên kiểm thử và đánh giá YOLO

### 9.1. Kiểm thử phục hồi ảnh

Sử dụng tập test riêng, không tải toàn bộ dữ liệu huấn luyện chỉ để kiểm tra app. Theo thiết lập 5D của bài báo, có thể chọn ảnh từ BSD68 (denoise), Rain100L (derain), SOTS (dehaze), GoPro Test (deblur), LOL-v1 eval15 (enhance). Nếu đo PSNR/SSIM phải ghép đúng ảnh ground truth và dùng cùng kích thước/vùng ảnh, ghi rõ mức nhiễu và cách tiền xử lý.

Để kiểm thử bước đầu theo yêu cầu mỗi dạng một số ảnh, chọn vài cặp đại diện có mức suy giảm khác nhau; số lượng nhỏ chỉ có giá trị demo. Không lấy kết quả của một vài ảnh rồi khẳng định tái lập benchmark toàn bộ tập test.

### 9.2. Quy trình YOLO trên Android

- Chuẩn bị bộ ảnh kiểm thử có nhãn ground truth phù hợp với YOLO (bounding box cho detection hoặc mask cho segmentation). Nếu dataset phục hồi không có nhãn YOLO, cần bộ test bổ sung có annotation hoặc tạo annotation đúng quy trình; không lấy dự đoán của YOLO trên ảnh gốc làm ground truth rồi gọi đó là mAP chuẩn.
- Với cùng một ảnh có nhãn: chạy YOLO trên ảnh bị suy giảm, phục hồi ảnh bằng backend đã chọn, chạy lại cùng model YOLO trên ảnh phục hồi. Giữ cố định phiên bản YOLO, kích thước input, threshold, NMS, tập nhãn và quy tắc đánh giá.
- Đảm bảo biến đổi tọa độ hoặc mask đúng nếu resize/crop ảnh. Tính mAP trên tập ảnh có ground truth, không chỉ so số lượng đối tượng phát hiện hay confidence.
- Ghi `mAP50`, `mAP50-95` (nếu pipeline hỗ trợ) riêng cho detection và segmentation; không gộp box mAP với mask mAP. Chênh lệch mAP = mAP sau phục hồi − mAP trước phục hồi.
- Với tác vụ không hỗ trợ, ghi `N/A` cho kết quả phục hồi; nếu OOD hoặc fallback, báo kết quả riêng theo backend. Không điền 0 hoặc sao chép số liệu bài báo vào ô chưa đo.
- Đo cả thời gian phục hồi, thời gian YOLO, peak RAM và lỗi trên thiết bị Android thực tế. Nếu dùng cloud/server thay Android cần xin chấp thuận vì yêu cầu đề bài là thực hiện trên Android.

### 9.3. Mẫu bảng kết quả (điền sau khi có thực nghiệm)

| Tác vụ | Backend | Số ảnh | PSNR trước/sau | SSIM trước/sau | YOLO mAP50 trước/sau | Delta mAP50 | Thời gian phục hồi | Trạng thái |
|---|---|---:|---|---|---|---|---|---|
| Denoising | HAIR 3D | — | — | — | — | — | — | Chưa đo |
| Deraining | HAIR 3D | — | — | — | — | — | — | Chưa đo |
| Dehazing | HAIR 3D | — | — | — | — | — | — | Chưa đo |
| Deblurring | Chưa có HAIR 5D | — | N/A | N/A | — | N/A | N/A | Chưa hỗ trợ |
| Enhancement | Chưa có HAIR 5D | — | N/A | N/A | — | N/A | N/A | Chưa hỗ trợ |

Nếu nhóm bật thử nghiệm OOD hoặc backend bổ sung, thêm dòng kết quả tương ứng; không sửa nhãn HAIR 3D thành HAIR 5D. Có thể tạo hai bảng YOLO riêng cho detection và segmentation theo phạm vi được giảng viên xác nhận.

---

## 10. Kết luận và checklist bàn giao

- [x] Xác định đúng mô hình HAIR và bài báo gốc.
- [x] Tìm và tải checkpoint chính thức `hair3d.ckpt`.
- [x] Xác minh dung lượng và SHA-256.
- [x] Kiểm tra strict loading và forward CPU trên kiến trúc HAIR gốc.
- [x] Kiểm tra môi trường CUDA nhận RTX 2050.
- [x] Rà soát các kênh phát hành, Issue #5, năm bản fork, bản sao và Google Drive giảng viên.
- [x] Xác định hai tác vụ chưa tìm được trọng số và lập phương án xử lý cho app.
- [x] Dọn môi trường huấn luyện tạm thời, giữ source và checkpoint.
- [ ] Tìm được checkpoint HAIR 5D hoặc HAIR riêng cho hai tác vụ còn thiếu, nếu có nguồn mới.
- [ ] Chốt phương án xử lý hai tác vụ với nhóm/giảng viên nếu phải đáp ứng đủ 5 dạng.
- [ ] Export model HAIR 3D và kiểm chứng trên Android.
- [ ] Đo PSNR/SSIM, mAP YOLO và hiệu năng thực tế theo từng tác vụ/backend.

**Nội dung có thể dùng để báo cáo giảng viên:**

> Nhóm đã tìm và xác minh được checkpoint HAIR 3D chính thức cho khử nhiễu, khử mưa và khử sương mù. Mô hình nạp toàn bộ trọng số thành công với `strict=True`, gồm 28.559.846 tham số và đã chạy forward hợp lệ. Mặc dù bài báo HAIR công bố thực nghiệm trên năm dạng suy giảm, repository hiện công khai checkpoint 3D; nhóm chưa tìm được HAIR 5D hay trọng số HAIR riêng cho khử mờ và tăng cường ảnh thiếu sáng sau khi rà soát các nguồn liên quan, bao gồm thư mục Drive do giảng viên cung cấp. Nhóm đề xuất triển khai ba tác vụ có checkpoint trước, ghi rõ hai tác vụ còn thiếu và xin thống nhất phương án đánh giá thử nghiệm hoặc backend bổ sung. Nhóm không tự đổi tên checkpoint hoặc báo cáo kết quả chưa đo.

---

## Tài liệu tham chiếu và nguồn kiểm chứng

Các liên kết sau là nguồn trực tiếp hoặc điểm kiểm tra đã sử dụng trong quá trình làm việc. Dữ liệu thực nghiệm cục bộ lấy từ log PowerShell của người thực hiện ngày 15/12/2026; không lấy các giá trị PSNR/SSIM của bài báo làm kết quả của nhóm.

[1] J. Cao, Y. Cao, L. Pang, D. Meng, X. Cao, *HAIR: Hypernetworks-based All-in-One Image Restoration*, arXiv:2408.08091, 2024. https://arxiv.org/abs/2408.08091

[2] Repository HAIR chính thức và hướng dẫn 3D. https://github.com/jin-cao-tma/HAIR

[3] Mô tả checkpoint 3D chính thức. https://github.com/jin-cao-tma/HAIR/blob/main/ckpt/README.md

[4] File trọng số `hair3d.ckpt` do repository dẫn tới. https://drive.google.com/file/d/1Zr0gy8MPFI6q0rytGXuqyqLKrk8bBeQg/view

[5] API kiểm tra kênh phát hành: [Releases](https://api.github.com/repos/jin-cao-tma/HAIR/releases), [Branches](https://api.github.com/repos/jin-cao-tma/HAIR/branches), [Actions Artifacts](https://api.github.com/repos/jin-cao-tma/HAIR/actions/artifacts).

[6] Mã nguồn và dữ liệu: [INSTALL.md](https://github.com/jin-cao-tma/HAIR/blob/main/INSTALL.md), [options.py](https://github.com/jin-cao-tma/HAIR/blob/main/options.py), [dataset_utils.py](https://github.com/jin-cao-tma/HAIR/blob/main/utils/dataset_utils.py), [HAIR.py](https://github.com/jin-cao-tma/HAIR/blob/main/net/HAIR.py), [demo.py](https://github.com/jin-cao-tma/HAIR/blob/main/demo.py).

[7] HAIR Issue #5, *Pretrained Model (Task-5)*. https://github.com/jin-cao-tma/HAIR/issues/5 — [phản hồi tác giả ngày 15/10/2024](https://github.com/jin-cao-tma/HAIR/issues/5#issuecomment-2413398647).

[8] HAIR Issue #7, *Wrong state_dict*. https://github.com/jin-cao-tma/HAIR/issues/7

[9] Thư mục checkpoint DCPT do giảng viên cung cấp. https://drive.google.com/drive/folders/17XKKgX3gbEWoma6ZQeRh8Dfazxy1iQpj

[10] J. Hu và cộng sự, *Universal Image Restoration Pre-training via Degradation Classification*, ICLR 2025. [Bài báo](https://arxiv.org/abs/2501.15510), [repository DCPT](https://github.com/MILab-PKU/dcpt).

[11] AdaIR, repository chính thức (phương án khác kiến trúc, chỉ tham khảo). https://github.com/c-yn/AdaIR

[12] ONNX Runtime: [Deploy on mobile](https://onnxruntime.ai/docs/tutorials/mobile/), [Android example](https://onnxruntime.ai/docs/tutorials/mobile/deploy-android.html), [Mobile export helpers](https://onnxruntime.ai/docs/tutorials/mobile/helpers/).

**Giới hạn báo cáo:** Kết quả tìm kiếm phản ánh các nguồn truy cập và kiểm tra được đến ngày tổng hợp; không loại trừ checkpoint chưa công khai hoặc chưa được lập chỉ mục. Những đề xuất về Android, xử lý bổ sung và YOLO là phương án kỹ thuật chưa được thực nghiệm bởi người tìm trọng số. Tài liệu này không xác nhận app đã chạy đủ năm tác vụ, không xác nhận có HAIR 5D và không thay thế việc xin chấp thuận nếu phạm vi mô hình thay đổi.
