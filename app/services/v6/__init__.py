"""Gói suy luận V6C (HealthSense AI AFib Screening) tách rõ theo 5 bước pipeline.

1. `signal_processing.py` — Chuẩn hóa 72s PPG (cắt 2s đầu), lọc Bandpass 0.5–8 Hz, dò đỉnh & chuỗi NN.
2. `sqi_gate.py` — Cổng kiểm soát chất lượng tín hiệu (Spectral Concentration >= 0.70, tỷ lệ nhịp hợp lệ >= 80%).
3. `hrv_features.py` + `ppg_features.py` — Trích 14 đặc trưng đầu vào (13 HRV + PPG_AC).
4. `temporal_rule.py` — Trượt cửa sổ 30s/10s và quy tắc bền vững thời gian 2 nhánh (Global Rule V2).
5. `stacking_bundle.py` — Xác minh SHA-256 và suy luận Stacking (ExtraTrees + RandomForest + XGBoost -> LogisticRegression).
   (`display_metrics.py` chứa chỉ số hiển thị bổ sung trên App/Web, không đưa vào model AI.)
"""
