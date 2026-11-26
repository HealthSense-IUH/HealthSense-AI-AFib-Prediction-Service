"""Bước 2 của pipeline V6: Cổng kiểm soát chất lượng tín hiệu (SQI Gate).

Từ chối cửa sổ PPG bị nhiễu chuyển động / mất tiếp xúc thay vì để model AI dự đoán bừa:
1. Năng lượng phổ trong dải nhịp tim (0.5–3.5 Hz) >= 70% toàn dải (0.5–8.0 Hz).
2. Số nhịp hợp lệ >= 10 và tỷ lệ khoảng NN sinh lý >= 80%.
3. Nhịp tim trung bình nằm trong [30, 220] BPM.
"""

import numpy as np
from scipy import signal as sp_signal

from app.services.v6.constants import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    MIN_BEATS,
    SQI_HR_BAND,
    SQI_HR_MAX,
    SQI_HR_MIN,
    SQI_MIN_SPECTRAL_CONC,
    SQI_MIN_VALID_RATIO,
)


class PoorSignalQualityError(ValueError):
    """Tín hiệu PPG không đủ chất lượng để phân loại an toàn."""


def spectral_concentration(ppg_filtered: np.ndarray, fs: float) -> float:
    """Tỷ lệ năng lượng phổ nằm trong dải mạch đập (0.5–3.5 Hz) trên toàn dải 0.5–8.0 Hz."""
    freqs, psd = sp_signal.welch(ppg_filtered, fs=fs, nperseg=min(len(ppg_filtered), 1024))
    band = psd[(freqs >= SQI_HR_BAND[0]) & (freqs <= SQI_HR_BAND[1])].sum()
    total = psd[(freqs >= BANDPASS_LOW) & (freqs <= BANDPASS_HIGH)].sum()
    return float(band / total) if total > 0 else 0.0


def check_signal_quality(
    n_raw_intervals: int,
    nn_ms: np.ndarray,
    duration_s: float,
    spectral_conc: float | None = None,
) -> dict:
    """Đánh giá SQI của cửa sổ PPG; ném `PoorSignalQualityError` nếu không đạt ngưỡng."""
    n_valid = len(nn_ms)
    valid_ratio = n_valid / n_raw_intervals if n_raw_intervals > 0 else 0.0
    hr = 60000.0 / np.mean(nn_ms) if n_valid else 0.0

    reasons = []
    if spectral_conc is not None and spectral_conc < SQI_MIN_SPECTRAL_CONC:
        reasons.append(
            f"tín hiệu không có dạng sóng mạch (spectral concentration "
            f"{spectral_conc:.2f} < {SQI_MIN_SPECTRAL_CONC}) — nhiều khả năng là nhiễu"
        )
    if n_valid < MIN_BEATS:
        reasons.append(f"chỉ dò được {n_valid} nhịp hợp lệ (cần >= {MIN_BEATS})")
    if valid_ratio < SQI_MIN_VALID_RATIO:
        reasons.append(
            f"{(1 - valid_ratio) * 100:.0f}% khoảng nhịp bị loại vì phi sinh lý "
            f"(cho phép tối đa {(1 - SQI_MIN_VALID_RATIO) * 100:.0f}%)"
        )
    if n_valid >= MIN_BEATS and not (SQI_HR_MIN <= hr <= SQI_HR_MAX):
        reasons.append(f"nhịp tim trung bình {hr:.0f} BPM ngoài dải sinh lý")

    sqi = {
        "sqi_n_valid_beats": int(n_valid),
        "sqi_valid_ratio": round(float(valid_ratio), 3),
        "sqi_duration_s": round(float(duration_s), 1),
        "sqi_spectral_conc": round(spectral_conc, 3) if spectral_conc is not None else None,
        "sqi_ok": len(reasons) == 0,
    }
    if reasons:
        raise PoorSignalQualityError(
            "Chất lượng tín hiệu PPG không đủ để phân loại: " + "; ".join(reasons)
        )
    return sqi
