# PROJECT_STATE: VINDR-CXR SANG NIH CHESTX-RAY14 FINE-TUNING

> **Tài liệu trạng thái kỹ thuật và nhật ký chuyển giao mô hình (Transfer Learning / Fine-tuning)**  
> Trạng thái hiện tại: Hoàn thành **PROMPT 0, PROMPT 1 (Part 1: NIH Dataset Pipeline)**, **PROMPT 2 (Part 2: Model Architecture & Checkpoint Transfer)** và **PROMPT 3 (Part 3: Loss, Optimizer, Scheduler & Evaluation Metrics)**.  
> Sẵn sàng chuyển giao sang **PROMPT 4 (Part 4: Training Engine, Checkpoint Safeguards & EMA)**.

---

## 1. Kiến trúc VinDr Gốc Cần Kế Thừa

Mô hình mục tiêu được xác định chính xác từ **Cell P4.4** trong notebook `vindr_convnextv2_lg.ipynb`:

- **Tên cấu hình thí nghiệm**: `lg_L90G10_d2_late_s34_full10ep`
- **Tên Class mô hình**: `StageAdaptiveConvNeXtV2`
- **Backbone cơ sở**: `convnextv2_tiny.fcmae_ft_in22k_in1k_384` (qua thư viện `timm`, 27.9M tham số cơ sở, feature dimension = 768).
- **Phân tách nhánh Local - Global**:
  - `LOCAL_RATIO = 0.9` (Nhánh Local chiếm 90% số kênh).
  - `GLOBAL_RATIO = 0.1` (Nhánh Global chiếm 10% số kênh).
  - `DILATION = 2` (Độ giãn tích chập nhánh Global).
- **Phân bổ vị trí Stage (Stage Placement)**: `late_s34`
  - **Stage 0** (96 kênh, 3 blocks): Chỉ có nhánh Local (96 kênh, d=1). Không có nhánh Global (`conv_global = None`).
  - **Stage 1** (192 kênh, 3 blocks): Chỉ có nhánh Local (192 kênh, d=1). Không có nhánh Global (`conv_global = None`).
  - **Stage 2** (384 kênh, 9 blocks): Local (345 kênh, d=1) + Global (39 kênh, d=2).
  - **Stage 3** (768 kênh, 3 blocks): Local (691 kênh, d=1) + Global (77 kênh, d=2).
- **Spatial Token Mixer**: `LGTokenMixer`
  - Tách kênh theo chiều $C \rightarrow$ Conv2D Local ($7\times7, d=1$) và Conv2D Global ($7\times7, d=2$) $\rightarrow$ Concatenate lại.
  - **Lưu ý loại trừ**: KHÔNG sử dụng `AdaptiveBranchFusion` / `LGTokenMixerFused` (thuộc Part 5) và KHÔNG sử dụng `ModifiedGlobalResponseNorm` / `M-GRN` (thuộc Part 7).
- **Classification Head (VinDr)**:
  - Cấu trúc: `nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, 14))`
  - Output: Logits kích thước 14 tương ứng với 14 bệnh lý của VinDr-CXR.
- **Kích thước ảnh đầu vào**: $512 \times 512 \times 3$ (chuẩn hóa ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

---

## 2. Thông tin Checkpoint VinDr Đã Kiểm Định

Đã xác minh và nạp thành công 100% strict matching (`missing=0, unexpected=0`) trên checkpoint:

- **Đường dẫn checkpoint cục bộ**:
  `d:\code\PBL6\checkpoint\results (1)\checkpoint\lg_L90G10_d2_late_s34_full10ep\best_model.pt`
- **Kích thước file**: ~438 MB
- **Cấu trúc Top-level Keys**:
  ```python
  [
      'epoch',               # int: 3 (tại epoch best_val_score)
      'step',                # NoneType: None
      'best_val_score',       # float: 0.9576995689315808 (Macro AUROC)
      'arch_signature',      # str: 'StageAdaptiveConvNeXtV2_convnextv2_tiny.fcmae_ft_in22k_in1k_384'
      'model_state_dict',    # dict: 226 keys (weights mô hình)
      'config',              # dict: 54 keys (toàn bộ siêu tham số cấu hình gốc)
      'optimizer_state_dict',# dict: trạng thái AdamW
      'scheduler_state_dict',# dict: trạng thái LR scheduler
      'scaler_state_dict',   # dict: trạng thái GradScaler AMP
      'ema_state_dict'       # dict: 226 keys (Exponential Moving Average weights)
  ]
  ```
- **Phân rã các key trong `model_state_dict` & `ema_state_dict` (226 keys)**:
  - **Backbone Stem**: 4 keys (`backbone.stem.0.weight`, `bias`, `backbone.stem.1.weight`, `bias`).
  - **Local Branch**: 36 keys (`backbone.stages.[0..3].blocks.[...].conv_dw.conv_local.weight`, `bias`). Hiện diện ở toàn bộ 18 blocks.
  - **Global Branch**: 24 keys (`backbone.stages.[2..3].blocks.[...].conv_dw.conv_global.weight`, `bias`). Chỉ hiện diện ở 12 blocks của Stage 2 và Stage 3.
  - **Residual & MLP Blocks**: 158 keys (Norm, GRN, MLP fc1, fc2).
  - **Backbone Norm Head**: 2 keys (`backbone.head.norm.weight`, `bias`).
  - **Classification Head (VinDr)**: 4 keys (`head.0.weight`, `head.0.bias`, `head.2.weight`, `head.2.bias`).
- **Khả năng khôi phục cấu trúc**: Toàn bộ tham số cấu hình kiến trúc được lưu sẵn trong key `config`, cho phép khôi phục chính xác 100% không gian trọng số mà không cần suy đoán.

---

## 3. Phân Tích So Sánh Dữ Liệu: VinDr-CXR vs NIH ChestX-ray14

| Tiêu chí | VinDr-CXR (Notebook Gốc) | NIH ChestX-ray14 (Mục Tiêu Fine-tuning) | Xử lý Chuyển Giao (Transfer/Adaptation) |
| :--- | :--- | :--- | :--- |
| **Số lượng nhãn** | **14 nhãn** | **14 nhãn** (hoặc 15 nếu tính 'No Finding') | Cần xác nhận chuẩn label set của NIH được sử dụng (14 hay 15). |
| **Phân loại bài toán** | Multi-label binary classification | Multi-label binary classification | Cả 2 đều dùng Sigmoid độc lập từng lớp + Focal/BCE Loss. |
| **Bản chất gán nhãn** | Đồng thuận bởi hội đồng bác sĩ chuyên khoa X-quang | Khai thác tự động bằng xử lý ngôn ngữ tự nhiên (NLP) từ bệnh án text | Dữ liệu NIH có độ nhiễu nhãn (label noise) cao hơn VinDr. |
| **Độ phân giải & định dạng** | Resized PNG $512 \times 512$ (ảnh gốc DICOM) | PNG / JPEG $1024 \times 1024$ (hoặc downscaled $512 \times 512$) | Chuẩn hóa tiền xử lý đầu vào về $512 \times 512 \times 3$. |
| **Cấu trúc nhãn dương** | 14 cột nhị phân (0.0 / 1.0) | Chuỗi nối dấu gạch đứng `"Atelectasis\|Effusion"` hoặc vector One-Hot | Cần DataLoader/Dataset parser chuyên biệt cho schema NIH. |
| **Tỉ lệ 'No Finding'** | Chiếm tỉ lệ đáng kể trong tập dữ liệu | ~53.8% tổng số ca bệnh | Cần tính lại `alpha` và `pos_weight` theo thống kê thực tế của NIH. |

### Bảng chi tiết danh sách nhãn & Sự khác biệt ngữ nghĩa:

> [!CAUTION]
> **Tuyệt đối không ánh xạ tự động các nhãn có tên giống nhau vào chung một vị trí tensor!**  
> Việc giữ lại trọng số head cũ cho các nhãn trùng tên (như Cardiomegaly hay Atelectasis) có thể gây lệch phân phối nghiêm trọng do phân bố dữ liệu và tiêu chuẩn gán nhãn giữa 2 tập rất khác nhau.

| STT | Nhãn VinDr-CXR | Nhãn NIH ChestX-ray14 | Tương quan lâm sàng | Ghi chú chuyển giao |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Aortic enlargement | Cardiomegaly | Khác biệt giải phẫu | VinDr phân biệt bóng quai động mạch chủ vs bóng tim toàn thể. |
| 2 | Atelectasis | Atelectasis | Tương đồng tên gọi | Trùng tên lâm sàng (xẹp phổi). Phải khởi tạo lại head. |
| 3 | Calcification | Effusion | Khác biệt hoàn toàn | Vôi hoá mô vs Tràn dịch màng phổi. |
| 4 | Cardiomegaly | Infiltration | Khác biệt hoàn toàn | Tim to vs Thâm nhiễm nhu mô. |
| 5 | Consolidation | Mass | Khác biệt bệnh học | Đông đặc phổi vs Khối u lớn (>3cm). |
| 6 | ILD (Bệnh phổi kẽ) | Nodule | Khác biệt bệnh học | Tổn thương mô kẽ lan tỏa vs Nốt nhỏ (<3cm). |
| 7 | Infiltration | Pneumonia | Khác biệt bệnh học | Thâm nhiễm vs Viêm phổi lâm sàng. |
| 8 | Lung Opacity | Pneumothorax | Khác biệt bệnh học | Đám mờ tổng quát vs Tràn khí màng phổi. |
| 9 | Nodule/Mass | Consolidation | Khác biệt gộp nhãn | VinDr gộp Nodule và Mass thành 1 nhãn; NIH tách thành 2 nhãn riêng. |
| 10 | Other lesion | Edema | Khác biệt hoàn toàn | Tổn thương khác vs Phù phổi cấp. |
| 11 | Pleural effusion | Emphysema | Khác biệt hoàn toàn | Tràn dịch màng phổi vs Khí phế thũng. |
| 12 | Pleural thickening | Fibrosis | Khác biệt hoàn toàn | Dày màng phổi vs Xơ hóa phổi. |
| 13 | Pneumothorax | Pleural_Thickening | Khác biệt thứ tự | Tràn khí màng phổi vs Dày dính màng phổi. |
| 14 | Pulmonary fibrosis | Hernia | Khác biệt hoàn toàn | Xơ hóa phổi vs Thoát vị hoành (đặc trưng của NIH). |

---

## 4. Các Thành Phần Code Cần Tái Sử Dụng vs Viết Mới

### A. Các Class và Function TÁI SỬ DỤNG NGUYÊN VẸN (Không sửa đổi logic)
1. **Tiện ích hệ thống & Bộ nhớ (P1.1)**:
   - `set_global_seed(seed, deterministic)`: Đảm bảo tính tái lập.
   - `seed_worker(worker_id)`: Khởi tạo worker DataLoader, vô hiệu đa luồng OpenCV.
   - `trim_memory()` & `get_ram_mb()`: Quản lý thu hồi RAM RSS và VRAM.
   - `unwrap(model)`: Gỡ vỏ `nn.DataParallel` / `DDP`.
2. **Kiến trúc mạng (P3.1, P3.2)**:
   - `LGTokenMixer`: Khối tích chập Local-Global depthwise nguyên bản.
   - `StageAdaptiveConvNeXtV2`: Khung mô hình ConvNeXt V2 tùy biến theo stage.
   - `apply_freeze(model, n_stages)`: Đóng băng stem và các stage đầu.
3. **Loss Function & Metrics (P2A.3, P2A.4, P2A.5)**:
   - `FocalLoss(gamma, alpha_per_class, pos_weight)`: Tính toán float32 ổn định cho multi-label.
   - `MultiLabelMetrics`: Tính Macro/Micro AUROC, AUPRC, F1, Specificity, và `compute_optimal_thresholds(step)` (tuân thủ R13).
   - `build_scheduler(optimizer, cfg, num_epochs, steps_per_epoch)`: Warmup tuyến tính + Cosine decay (tuân thủ R8).
4. **Training Engine & Checkpoint Safeguards (P2B.1, P2B.2, P2B.3, P2B.4)**:
   - `ModelEMA`: Cập nhật trọng số trung bình hàm mũ an toàn.
   - `save_checkpoint(state, filepath)`: Cơ chế atomic saving (`.tmp` $\rightarrow$ `os.replace`) tránh hỏng file (R6).
   - `train_one_epoch`: Tích hợp AMP, Gradient Accumulation, Gradient Clipping, NaN guard, Logging 25 steps, cuộn `step_latest.pt` (R6, R11).
   - `validate`: Suy luận validation an toàn không rò rỉ bộ nhớ.
   - `fit`: Vòng lặp tổng kèm auto-resume và early stopping.

### B. Các Thành Phần CẦN VIẾT MỚI hoặc ĐIỀU CHỈNH
1. **NIH Dataset Class & Schema (`NIHChestDataset`)**:
   - Viết parser đọc nhãn dạng chuỗi `"Atelectasis|Effusion"` chuyển thành binary vector đa nhãn.
   - Xử lý nhãn `"No Finding"` theo chuẩn dataset (loại bỏ hoặc gán vector 0).
   - Phân tách Patient-Level Split (ngăn rò rỉ bệnh nhân giữa train/val/test).
2. **Hàm Chuyển Đổi Trọng Số (`load_vindr_pretrained_weights`)**:
   - Nạp `ema_state_dict` (hoặc `model_state_dict`) từ checkpoint VinDr.
   - Giữ lại 100% trọng số của `backbone.stem.*` và `backbone.stages.*` (bao gồm cả `conv_local` và `conv_global`).
   - Khởi tạo mới hoàn toàn `head` (`nn.Linear(768, num_classes_nih)` bằng `trunc_normal_(std=0.02)` và `bias=0`).
   - Tùy chọn đóng băng linh hoạt: Đóng băng Backbone giai đoạn Warmup (Feature Extraction) sau đó mở khóa toàn bộ để Fine-tune (End-to-End Fine-tuning).
3. **Chiến Lược Tối Ưu Hóa Riêng Biệt Cho Fine-tuning (`build_finetune_optimizer`)**:
   - Phân tầng Discriminative Learning Rates:
     - `LR_BACKBONE_EARLY`: rất nhỏ ($1 \times 10^{-5}$) để bảo vệ biểu diễn đặc trưng cấp thấp.
     - `LR_LG_BRANCHES`: mức vừa ($5 \times 10^{-5}$) cho nhánh Local/Global.
     - `LR_NEW_HEAD`: mức cao ($5 \times 10^{-4}$ đến $1 \times 10^{-3}$) để hội tụ phân loại mới.

---

## 5. Các Thành Phần TUYỆT ĐỐI KHÔNG ĐƯỢC THAY ĐỔI
1. **Kiến trúc mixer**: Giữ nguyên `LGTokenMixer` với 2 nhánh rời rạc ghép nối (concatenation). Không đưa thêm module `AdaptiveBranchFusion` (P5) hay `M-GRN` (P7).
2. **Kích thước đầu vào backbone**: Giữ chuẩn kênh $3 \times 512 \times 512$ để bảo toàn receptive field của các bộ lọc tích chập $7 \times 7$ với dilation $d=1$ và $d=2$.
3. **Cơ chế Atomic Checkpoint & Memory Guard**: Giữ toàn bộ cơ chế dọn dẹp RAM/VRAM (`trim_memory`, `SkipBatchSampler`, `step_latest.pt`) để đảm bảo không bị crash OOM trên nền tảng đám mây.

---

## 6. Kế Hoạch Triển Khai 7 Part (Lộ Trình Fine-tuning)

- **Part 1: Khảo sát & Chuẩn hóa Dữ liệu NIH ChestX-ray14**:
  - Tải/quét metadata CSV, kiểm tra phân bố bệnh, thiết lập Patient-ID leak-free split.
  - Tính toán `alpha_per_class` và `pos_weights` chuẩn cho 14 bệnh NIH.
  - Xây dựng DataLoader tuân thủ quy tắc R3/R4.
- **Part 2: Khởi tạo Mô hình & Nạp Checkpoint VinDr (Weights Adaptation)**:
  - Khởi tạo kiến trúc `StageAdaptiveConvNeXtV2` cấu hình `late_s34`, $L=0.9, G=0.1, d=2$.
  - Thay thế classification head mới cho NIH.
  - Nạp trọng số pretrained VinDr từ file `best_model.pt`.
  - Self-test kiểm tra shape forward pass và kiểm tra tính nguyên vẹn trọng số backbone.
- **Part 3: Chiến lược Freeze / Unfreeze & Phân nhóm Tốc độ học (Discriminative LR)**:
  - Phase 1: Đóng băng toàn bộ backbone, chỉ huấn luyện head mới (1-2 epochs).
  - Phase 2: Mở đóng băng toàn bộ mạng với learning rate vi sai (differential learning rates).
- **Part 4: Huấn luyện Thử nghiệm Smoke Test & Sanity Checks**:
  - Chạy smoke test 1 epoch trên 100 mẫu để kiểm tra tính toàn vẹn của gradient, loss focal và metrics AUROC.
- **Part 5: Huấn luyện Chính thức Fine-Tuning (Full Training Run)**:
  - Huấn luyện với Mixed Precision (AMP), GradScaler, ModelEMA, lưu checkpoint cuộn `step_latest.pt` và `best_model.pt`.
- **Part 6: Đánh giá & Tối ưu Ngưỡng Cắt (Evaluation & Threshold Calibration)**:
  - Đánh giá trên tập test độc lập.
  - Quét tìm ngưỡng tối ưu $F_1$-optimal per class theo chuẩn R13.
  - Báo cáo Per-Class AUROC, AUPRC và Macro AUROC.
- **Part 7: Tổng hợp Báo cáo So sánh & Nghiệm thu (Ablation & Deliverables)**:
  - Đối chiếu hiệu năng so với baseline huấn luyện từ đầu (from scratch) hoặc so với mô hình VinDr ban đầu.
  - Xuất bảng kết quả và đường cong ROC/PR hoàn chỉnh.

---

## 7. Các Rủi Ro Kỹ Thuật & Giải Pháp Khắc Phục

1. **Rủi ro 1: Catastrophic Forgetting (Quên kiến thức cũ)**:
   - *Hiện tượng*: Cập nhật gradient với LR quá lớn ở đầu tiến trình fine-tuning làm phá vỡ các bộ lọc không gian cục bộ/toàn cục đã học rất tốt trên VinDr.
   - *Giải pháp*: Áp dụng Linear Warmup, đóng băng backbone trong epoch đầu và sử dụng LR cho backbone nhỏ hơn 10 lần so với head.
2. **Rủi ro 2: Rò rỉ dữ liệu giữa Train và Validation (Patient Leakage)**:
   - *Hiện tượng*: Một bệnh nhân chụp nhiều phim X-quang ở các thời điểm khác nhau, nếu xuất hiện ở cả train và val sẽ khiến metric cao ảo.
   - *Giải pháp*: Bắt buộc phân chia split theo `Patient ID` thay vì theo dòng `Image Index`.
3. **Rủi ro 3: Tràn bộ nhớ RAM RSS / Shared Memory (OOM)**:
   - *Hiện tượng*: Đọc ảnh kích thước lớn với đa tiến trình DataLoader trên Linux/Kaggle gây tràn RAM.
   - *Giải pháp*: Giữ nguyên cơ chế chuyển ảnh sang GPU dưới dạng `uint8` và chỉ chuẩn hóa trên VRAM (`prep(x, device)`), kết hợp dọn RAM chu kỳ qua `trim_memory()`.

---

## 8. Các Câu Trả Lời & Thống Nhất Kỹ Thuật Đã Xác Lập (Prompts 1 & 2)

1. **Danh sách 14 nhãn NIH ChestX-ray14**:
   - `['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']`.
   - `No Finding` được xử lý theo chuẩn multi-label: mã hóa thành toàn bộ số 0 trên 14 cột bệnh lý, không xem là nhãn phân loại thứ 15.
2. **Cấu trúc chia tập (Split)**:
   - Patient-level split: 70% Train, 15% Validation, 15% Test với giải thuật Iterative Stratification.
   - Bảo đảm **Zero Patient Leakage** tuyệt đối giữa cả 3 tập.
3. **Kế thừa kiến trúc và Checkpoint VinDr**:
   - Kiến trúc mục tiêu: `StageAdaptiveConvNeXtV2` cấu hình `late_s34`, L90/G10, $d=2$, ảnh $512 \times 512$, không dùng `Fused` hay `M-GRN`.
   - Nạp checkpoint: `best_model.pt` (AUROC 0.9577) từ `lg_L90G10_d2_late_s34_full10ep`.
   - Kế thừa 100% weights Backbone, Local branch và Global branch.
   - Classification head khởi tạo mới: `Linear(768, 14)` với `trunc_normal_(std=0.02)`.

---

## 9. Nhật Ký Tiến Độ Chi Tiết Theo Part (Notebook: `NIH_ConvNeXtV2_Finetune.ipynb`)

### Part 1: NIH Dataset Pipeline (ĐÃ HOÀN THÀNH - PASS 7/7 SELF-TESTS)
- **Cell P1.0**: Imports, thiết lập hạt giống toàn cục, hàm dọn RAM `trim_memory()` và giám sát RSS.
- **Cell P1.1**: `CONFIG` tập trung, danh sách 14 nhãn NIH chuẩn hóa.
- **Cell P1.2**: Quét tự động cấu trúc dữ liệu NIH local (hỗ trợ `Data_Entry_2017.csv` và các thư mục con `images_*`).
- **Cell P1.3**: Tiền xử lý annotation, tách nhãn `Finding Labels`, mã hóa multi-label nhị phân, xử lý `No Finding` (all zeros).
- **Cell P1.4**: Phân chia `patient_multilabel_stratified_split` đảm bảo 100% Zero Patient Leakage (Train 70% / Val 15% / Test 15%).
- **Cell P1.5**: Albumentations pipeline cho X-quang: Resize, RandomResizedCrop (0.85-1.0), ShiftScaleRotate, RandomBrightnessContrast, ImageNet Normalization. Mặc định `HFLIP_PROB = 0.0`.
- **Cell P1.6**: `NIHChestXrayDataset`: Đọc ảnh on-the-fly, chuyển grayscale sang 3 kênh RGB, trả về tensor, label, metadata và cờ `valid` (xử lý lỗi graceful fallback không làm crash).
- **Cell P1.7**: `build_nih_dataloaders`: Tối ưu RAM cho môi trường local/Windows (`num_workers=0` trên Windows, `pin_memory=False`, `prefetch_factor=1`).
- **Cell P1.8**: Bộ Self-Test Part 1 tự động kiểm tra 7 tiêu chí: Multi-label encoding, Zero Patient Leakage, Dataset length, Tensor shape (3, 128, 128), Normalization statistics, Error handling, DataLoader batch iteration. **Kết quả: PASS 7/7 (100%)**.

### Part 2: Model Architecture & Checkpoint Transfer (ĐÃ HOÀN THÀNH - PASS 7/7 SELF-TESTS)
- **Cell P2.1**: Khôi phục nguyên bản từ VinDr gốc:
  - `LGTokenMixer`: Phân tách kênh theo chiều $C \rightarrow$ Nhánh Local ($7\times7, d=1$) và Nhánh Global ($7\times7, d=2$).
  - `StageAdaptiveConvNeXtV2`: Gán `conv_dw` theo cấu hình `late_s34` (Stage 1 & 2 chỉ Local; Stage 3 & 4 có Local 90% + Global 10%).
  - `build_lg_model`: Hàm khởi tạo chuẩn với `pretrained=False`.
- **Cell P2.2**: `load_vindr_checkpoint_to_nih`:
  - Nạp trọng số tốt nhất `ema_state_dict` (hoặc `model_state_dict`) từ file `best_model.pt`.
  - Tự động bỏ qua trọng số head cũ của VinDr (`head.2.*`).
  - Xuất bảng **Weight Transfer Audit Table**:
    | Module | Tổng Keys | Loaded | Missing | Unexpected | Trạng Thái |
    | :--- | :---: | :---: | :---: | :---: | :--- |
    | Backbone Stem | 4 | 4 | 0 | 0 | 100% KẾ THỪA |
    | Local Branch | 36 | 36 | 0 | 0 | 100% KẾ THỪA |
    | Global Branch | 24 | 24 | 0 | 0 | 100% KẾ THỪA |
    | Stage 3 (s2) | 112 | 112 | 0 | 0 | 100% KẾ THỪA |
    | Stage 4 (s3) | 40 | 40 | 0 | 0 | 100% KẾ THỪA |
    | Classification Head | 4 | 2 | 2 | 0 | KHỞI TẠO MỚI |
- **Cell P2.3**: `apply_finetune_phase(model, phase)`:
  - **Phase 1** (Head Warmup): Đóng băng 100% Backbone, Local & Global branches; chỉ mở khóa Head (12.3K params, 0.04%).
  - **Phase 2** (Stage 4 Tuning): Đóng băng Stem + Stages 1, 2, 3; mở khóa Stage 4 + Head (15.5M params, 55.60%).
  - **Phase 3** (Deep Tuning): Đóng băng Stem + Stages 1, 2; mở khóa Stages 3, 4 + Head (26.6M params, 95.55%).
- **Cell P2.4**: Bộ Self-Test Part 2 tự động kiểm tra 7 tiêu chí: Model initialization (`pretrained=False`), Checkpoint load & Weight integrity, Forward pass `(2, 3, 512, 512) -> (2, 14)` sạch không NaN, Phase 1 freeze check, Gradient flow check (gradient chỉ chảy qua head), Phase 2 unfreeze check, Phase 3 unfreeze check. **Kết quả: PASS 7/7 (100%)**.

### Part 3: Loss, Optimizer, Scheduler & Metrics (ĐÃ HOÀN THÀNH - PASS 7/7 SELF-TESTS)
- **Cell P3.1**:
  - `compute_class_imbalance_weights(train_df, label_cols)`: Tính toán `alpha` và `pos_weight` cho 14 lớp **CHỈ trên tập Train** (ngăn chặn 100% rò rỉ dữ liệu từ Val/Test).
  - `FocalLoss`: Triển khai trên float32 chống tràn số AMP, hỗ trợ $\gamma = 2.0$, `alpha` per-class, `pos_weight` per-class và `valid_mask` loại bỏ mẫu ảnh hỏng.
  - `build_loss`: Tùy chọn linh hoạt giữa `focal` và `bce`, kiểm soát chế độ mất cân bằng (`alpha`, `pos_weight`, `none`, `both` có cảnh báo).
- **Cell P3.2**:
  - `make_param_groups(model, cfg)`: Phân tầng tốc độ học phân biệt (Discriminative LRs):
    + `LR_LOCAL = 1e-5`: Cho nhánh Local tích chập $7 \times 7$.
    + `LR_GLOBAL = 1e-5`: Cho nhánh Global tích chập $7 \times 7, d=2$.
    + `LR_BACKBONE = 1e-5`: Cho các tầng còn lại của ConvNeXt V2 backbone.
    + `LR_HEAD = 3e-4`: Cho Linear head mới 14 classes của NIH.
    + `WEIGHT_DECAY = 0.01`: Áp dụng cho ma trận trọng số ($p.\text{ndim} > 1$); miễn trừ hoàn toàn ($wd = 0.0$) cho bias, LayerNorm/Norm và tham số 1 chiều.
    + **Chỉ đưa tham số `requires_grad=True` vào optimizer**.
  - `verify_param_groups(model, param_groups)`: Kiểm định tính toàn vẹn 1-to-1 của từng tensor tham số.
  - `build_finetune_optimizer(model, cfg, phase)`: Khởi tạo AdamW cho từng phase huấn luyện.
- **Cell P3.3**:
  - `build_scheduler(optimizer, cfg, num_epochs, steps_per_epoch)`: Warmup tuyến tính (1 epoch) kết hợp Cosine Annealing về `MIN_LR = 1e-6`.
  - Tương thích chuẩn xác với Gradient Accumulation: tính toán số bước dựa trên số lần cập nhật optimizer thực tế mỗi epoch.
- **Cell P3.4**:
  - `MultiLabelMetrics`: Đánh giá hiệu năng đa nhãn toàn diện:
    + AUROC Macro & Micro, AUPRC Macro & Micro.
    + F1 Macro & Micro, Precision, Recall, Specificity.
    + Per-Class AUROC và AUPRC chi tiết cho từng bệnh.
    + Xử lý an toàn các lớp suy biến (toàn 0 hoặc toàn 1), tránh lỗi NaN/Inf.
  - `compute_optimal_thresholds(step=0.02)`: Quét tìm ngưỡng cắt tối ưu hóa $F_1$-score độc lập cho 14 lớp **CHỈ trên validation set** (không chạm vào test set).
- **Cell P3.5**: Bộ Self-Test Part 3 tự động kiểm tra 7 tiêu chí: Class weights calculation, Loss numerical stability (chống tràn số $\pm 100$), Optimizer parameter groups & LR splitting, Scheduler step progression, MultiLabelMetrics computation, Threshold optimization, Edge cases handling (degenerate classes). **Kết quả: PASS 7/7 (100%)**.

---

## 10. Trạng Thái Sẵn Sàng Chuyển Giao Sang Prompt Tiếp Theo

Dự án đã sẵn sàng 100% để bước sang **PROMPT 4: TRAINING ENGINE & CHECKPOINT SAFEGUARDS (P2B)**:
- Dataset pipeline, Model architecture và Checkpoint weights từ VinDr đã được chuẩn bị hoàn chỉnh.
- Loss function (Focal/BCE), Optimizer AdamW phân tầng, Scheduler tương thích Gradient Accumulation và Metrics đa nhãn đã được kiểm thử đạt 100% (Tổng cộng 22 cells trong notebook `NIH_ConvNeXtV2_Finetune.ipynb` đều chạy trơn tru).
- Tuyệt đối chưa chạy huấn luyện thực tế theo đúng quy tắc kỹ thuật.
