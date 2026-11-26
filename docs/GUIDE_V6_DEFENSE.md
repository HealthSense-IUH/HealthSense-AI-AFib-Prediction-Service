# Bản đồ chỉ code mô hình AI V6C cho Hội đồng Giám khảo

Tài liệu này gom toàn bộ pipeline mô hình **HealthSense AFib V6C Stacking** thành từng file ngắn, rõ chức năng ở cả **2 repo** (Huấn luyện & Suy luận thực tế) để bạn mở thẳng đúng file khi trả lời câu hỏi của giám khảo.

---

## 1. Tổng quan luồng dữ liệu 5 bước (từ vòng tay PPG đến cảnh báo AFib)

```text
[Sóng PPG 72 giây]
   │
   ▼  Bước 1: Tiền xử lý (cắt 2s đầu -> 70s, lọc Bandpass 0.5–8 Hz, dò đỉnh z-score -> chuỗi NN 250–2000 ms)
   │          AI Service: app/services/v6/signal_processing.py
   │
   ▼  Bước 2: Cổng chất lượng tín hiệu SQI Gate (phổ 0.5–3.5 Hz >= 70%, nhịp hợp lệ >= 10, >= 80% sinh lý)
   │          AI Service: app/services/v6/sqi_gate.py
   │
   ▼  Bước 3: Trích xuất 14 đặc trưng trên từng cửa sổ 30 giây (13 HRV + PPG_AC)
   │          AI Service: app/services/v6/hrv_features.py + app/services/v6/ppg_features.py
   │          ML Lab:     healthsense_core/hrv_features.py + 2_model/v6/config.py
   │
   ▼  Bước 4: Suy luận Stacking 2 tầng (ExtraTrees + RandomForest + XGBoost -> StandardScaler + LogisticRegression)
   │          ML Lab:     2_model/train_v6c_stacking.py -> 2_model/v6/{dataset,models,trainer}.py
   │          AI Service: app/services/v6/stacking_bundle.py
   │
   ▼  Bước 5: Quy tắc bền vững thời gian 2 nhánh trên 5 cửa sổ 30s trượt mỗi 10s (Global Rule V2)
              - Nhánh 5 cửa sổ (70s): P_meta >= 0.80 và sigma_dis <= 0.05 ở 5 cửa sổ liên tiếp
              - Nhánh 2 cửa sổ (40s): P_meta >= 0.90 và sigma_dis <= 0.05 ở 2 cửa sổ liên tiếp
              AI Service: app/services/v6/temporal_rule.py
```

---

## 2. Giám khảo hỏi gì → Mở đúng file nào?

### A. Bên huấn luyện (`HealthSense-MachineLearning-Lab`)

| Câu hỏi giám khảo thường hỏi | Mở file nào | Hàm / điểm cần chỉ |
| :--- | :--- | :--- |
| **Tổng quan quy trình train V6 thế nào?** | `2_model/train_v6c_stacking.py` | Hàm `main()` — chỉ 4 bước rõ ràng từ đầu đến cuối |
| **14 đặc trưng đầu vào gồm những gì? Sao bỏ LF?** | `2_model/v6/config.py` | `V6_FEATURES` (7 time-domain + 3 frequency Welch + 3 non-linear + `PPG_AC`) |
| **Chống Data Leakage giữa các bệnh nhân ra sao?** | `2_model/v6/dataset.py` | `load_training_dataset()` ghép khóa `domain:subject_id` cho `GroupKFold(5)` |
| **Kiến trúc 3 Base Learners + Meta-Learner?** | `2_model/v6/models.py` | `build_base_models()` (ET 500, RF 500, XGB 600) và `build_meta_model()` (`StandardScaler + LogisticRegression`) |
| **Stacking OOF tránh overfit tầng Meta kiểu gì?** | `2_model/v6/trainer.py` | `generate_oof_predictions()` → `fit_meta_learner()` → `fit_final_base_models()` → `save_stacking_bundle()` |
| **Chứng minh kết quả nghiên cứu (LODO, PAC/PVC, Calibration, Ablation PPG_AC)?** | `PAPER.md` & `3_evaluation/protocol/` | Bản đồ ánh xạ từng bảng/hình trong bài báo tới đúng script `01`–`18` |

### B. Bên chạy thực tế (`HealthSense-AI-AFib-Prediction-Service`)

| Câu hỏi giám khảo thường hỏi | Mở file nào | Hàm / điểm cần chỉ |
| :--- | :--- | :--- |
| **Tín hiệu PPG từ vòng tay vào được lọc thế nào?** | `app/services/v6/signal_processing.py` | `prepare_recording()` (cắt 2s đầu), `bandpass_filter()` (0.5–8 Hz), `detect_beats()`, `beats_to_nn()` |
| **Khi người dùng cử động tay / nhiễu cảm biến thì xử lý sao?** | `app/services/v6/sqi_gate.py` | `spectral_concentration()` (>= 0.70) & `check_signal_quality()` (ném `PoorSignalQualityError`) |
| **Tính 13 đặc trưng HRV & `PPG_AC` ở đâu?** | `app/services/v6/hrv_features.py` & `app/services/v6/ppg_features.py` | `compute_time_domain`, `compute_frequency_domain`, `compute_poincare`, `compute_sample_entropy`, `ppg_autocorrelation` |
| **Làm sao đảm bảo file model `.pkl` không bị tráo / lệch đặc trưng?** | `app/services/v6/stacking_bundle.py` | `verify_artifact_sha256()`, `validate_model_bundle()`, `run_model_inference()` |
| **Quy tắc chống báo động giả (Temporal Persistence Rule V2) ở đâu?** | `app/services/v6/temporal_rule.py` | `FIVE_WINDOW_BRANCH`, `TWO_WINDOW_BRANCH`, `evaluate_temporal_rule()`, `analyse_recording()` |
| **Những chỉ số nào chỉ để hiển thị trên App, KHÔNG đưa vào AI?** | `app/services/v6/display_metrics.py` | `hr_range`, `stress_score`, `respiratory_rate`, `perfusion_index`, `build_chart_waveform` (300 điểm) |
| **Làm sao chứng minh code chạy thực tế khớp 100% lúc huấn luyện?** | `tests/test_parity_v6.py` | So khớp bit-exact (`RTOL = 1e-9`) giữa AI Service và `healthsense_core` trên dữ liệu MIMIC thật ở 4 tần số (125/100/50/32 Hz) |
