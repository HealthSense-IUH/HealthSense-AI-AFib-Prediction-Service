"""Hằng số sinh lý, cổng chất lượng SQI và danh sách đặc trưng V6.

Toàn bộ hằng số lọc tín hiệu & dò nhịp ở đây phải khớp tuyệt đối với
`healthsense_core/config.py` bên ML Lab (được kiểm tra tự động bằng `tests/test_parity_v6.py`).
"""

# ===== Bước 1: Tiền xử lý sóng PPG & dò nhịp =====
WARMUP_MS = 2000.0  # Bỏ 2 giây đầu (nhiễu khởi động cảm biến)
DEFAULT_FS = 125.0  # Tần số lấy mẫu mặc định (Hz) nếu cột thời gian lỗi
TARGET_FS = 100.0  # Tần số chuẩn (Hz) mọi thiết bị/adapter được resample về trước khi phân tích
MIN_SUPPORTED_FS = 25.0  # Ngưỡng tối thiểu thực tế cho PPG (Nyquist cho 0.5–8 Hz là >16 Hz)
BANDPASS_LOW = 0.5  # Hz — cắt trôi đường nền / hô hấp chậm
BANDPASS_HIGH = 8.0  # Hz — cắt nhiễu điện cao tần
BANDPASS_ORDER = 4  # Butterworth bậc 4 (dùng sosfiltfilt không lệch pha)
MIN_BEAT_DISTANCE_S = 0.27  # ~220 BPM — không bỏ sót nhịp AF nhanh
PEAK_PROMINENCE_Z = 0.5  # Ngưỡng prominence trên tín hiệu z-score
NN_MIN_MS = 250  # Giới hạn sinh lý dưới của khoảng NN (ms)
NN_MAX_MS = 2000  # Giới hạn sinh lý trên của khoảng NN (ms)
MIN_BEATS = 10  # Số nhịp hợp lệ tối thiểu trong 1 cửa sổ

# ===== Bước 2: Cổng chất lượng tín hiệu (SQI Gate) =====
SQI_MIN_VALID_RATIO = 0.8  # Tối thiểu 80% khoảng nhịp nằm trong dải sinh lý
SQI_HR_MIN = 30.0  # BPM tối thiểu hợp lệ
SQI_HR_MAX = 220.0  # BPM tối đa hợp lệ
SQI_MIN_SPECTRAL_CONC = 0.70  # Tối thiểu 70% năng lượng phổ dồn vào dải mạch 0.5-3.5 Hz
SQI_HR_BAND = (0.5, 3.5)  # Hz — dải tần nhịp tim 30-210 BPM

# ===== Bước 3: Dải tần phổ Welch & danh sách đặc trưng =====
VLF_LOW, LF_LOW, LF_HIGH, HF_HIGH = 0.0033, 0.04, 0.15, 0.4
RESAMPLE_FS = 4.0

# 16 đặc trưng HRV toán học tính được từ chuỗi NN (khớp `healthsense_core.config.ALL_FEATURES`)
HRV_FEATURE_NAMES = (
    "HR_mean",
    "Mean_NN",
    "SDNN",
    "RMSSD",
    "NN50",
    "pNN50",
    "CV",
    "LF",
    "HF",
    "Total_Power",
    "LF_HF_Ratio",
    "LF_norm",
    "HF_norm",
    "SD1",
    "SD2",
    "SampEn",
)

# 14 đặc trưng đầu vào chính thức của mô hình V6C Stacking (bỏ nhóm LF vì cửa sổ 30s, thêm PPG_AC)
V6_FEATURE_NAMES = (
    "HR_mean",
    "Mean_NN",
    "SDNN",
    "RMSSD",
    "NN50",
    "pNN50",
    "CV",
    "HF",
    "Total_Power",
    "HF_norm",
    "SD1",
    "SD2",
    "SampEn",
    "PPG_AC",
)

SUPPORTED_FEATURE_NAMES = (*HRV_FEATURE_NAMES, "PPG_AC")
