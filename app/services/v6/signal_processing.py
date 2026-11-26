"""Bước 1 của pipeline V6: Chuẩn bị bản ghi PPG, lọc Bandpass, dò đỉnh nhịp và tạo chuỗi NN."""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

from app.services.v6.constants import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    BANDPASS_ORDER,
    DEFAULT_FS,
    MIN_BEAT_DISTANCE_S,
    NN_MAX_MS,
    NN_MIN_MS,
    PEAK_PROMINENCE_Z,
    WARMUP_MS,
)

_FS_ESTIMATE_SAMPLES = 100
_MIN_SAMPLES_AFTER_TRIM = 100


def prepare_recording(time_values, ppg_values) -> tuple[np.ndarray, np.ndarray, float]:
    """Chuẩn hóa cột thời gian về ms, ước lượng tần số lấy mẫu `fs` (robust median) và cắt bỏ 2 giây đầu."""
    time_ms = np.asarray(time_values, dtype=float).copy()
    ppg = np.asarray(ppg_values, dtype=float)
    if len(time_ms) != len(ppg):
        raise ValueError("Cột thời gian và cột PPG phải có cùng số mẫu.")

    # Xác định đơn vị giây vs mili-giây bằng các mốc thời gian hữu hạn (tránh 1 giá trị NaN làm hỏng max/mean)
    finite_mask = np.isfinite(time_ms)
    finite_times = time_ms[finite_mask]
    if len(finite_times) >= 2:
        raw_diffs = np.diff(finite_times[:_FS_ESTIMATE_SAMPLES])
        pos_raw_diffs = raw_diffs[np.isfinite(raw_diffs) & (raw_diffs > 0)]
        if (
            len(pos_raw_diffs) > 0
            and float(np.max(finite_times)) < 100000.0
            and float(np.median(pos_raw_diffs)) < 1.0
        ):
            time_ms = time_ms * 1000.0
            finite_times = time_ms[finite_mask]

    # Ước lượng fs bằng trung vị bước thời gian dương (miễn nhiễm 1-2 dòng lỗi timestamp/rớt gói)
    fs = DEFAULT_FS
    if len(finite_times) >= 2:
        sample_diffs = np.diff(finite_times[:_FS_ESTIMATE_SAMPLES])
        pos_diffs = sample_diffs[np.isfinite(sample_diffs) & (sample_diffs > 0)]
        if len(pos_diffs) > 0:
            dt_s = float(np.median(pos_diffs)) / 1000.0
            if np.isfinite(dt_s) and dt_s > 0:
                fs = 1.0 / dt_s

    if len(time_ms) > 0:
        first_valid_t = float(finite_times[0]) if len(finite_times) > 0 else np.nan
        keep = (
            np.isfinite(time_ms) & (time_ms >= first_valid_t + WARMUP_MS)
            if np.isfinite(first_valid_t)
            else np.zeros(len(time_ms), dtype=bool)
        )
        if np.sum(keep) >= _MIN_SAMPLES_AFTER_TRIM:
            time_ms, ppg = time_ms[keep], ppg[keep]
        else:
            cut = int(WARMUP_MS / 1000.0 * fs)
            if len(time_ms) > cut + 50:
                time_ms, ppg = time_ms[cut:], ppg[cut:]
    return time_ms, ppg, float(fs)


def bandpass_filter(ppg: np.ndarray, fs: float) -> np.ndarray:
    """Lọc thông dải Butterworth bậc 4 (0.5–8.0 Hz) hai chiều không lệch pha (sosfiltfilt)."""
    if not np.isfinite(fs) or fs <= 2.0 * BANDPASS_HIGH:
        raise ValueError(
            f"Tần số lấy mẫu fs={fs} Hz quá thấp cho bộ lọc bandpass {BANDPASS_LOW}-{BANDPASS_HIGH} Hz."
        )
    ppg_arr = np.asarray(ppg, dtype=float)
    sos = sp_signal.butter(
        BANDPASS_ORDER, [BANDPASS_LOW, BANDPASS_HIGH], btype="bandpass", fs=fs, output="sos"
    )
    min_len = 3 * (2 * sos.shape[0] + 1)
    if len(ppg_arr) <= min_len:
        raise ValueError(f"Tín hiệu PPG quá ngắn ({len(ppg_arr)} mẫu) để lọc bandpass.")
    return sp_signal.sosfiltfilt(sos, ppg_arr)


def detect_beats(ppg_filtered: np.ndarray, fs: float) -> np.ndarray:
    """Dò đỉnh nhịp tim trên sóng PPG chuẩn hóa z-score, trả về thời điểm nhịp (giây)."""
    std = np.std(ppg_filtered)
    if std == 0:
        return np.array([])
    z = (ppg_filtered - np.mean(ppg_filtered)) / std
    peaks, _ = sp_signal.find_peaks(
        z, distance=int(MIN_BEAT_DISTANCE_S * fs), prominence=PEAK_PROMINENCE_Z
    )
    return peaks / fs


def beats_to_nn(beat_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Đổi thời điểm nhịp sang chuỗi khoảng NN (ms) và lọc giới hạn sinh lý 250–2000 ms.

    Với rung nhĩ (AFib), độ bất thường của chuỗi NN chính là tín hiệu bệnh lý nên chỉ lọc
    ngưỡng sinh lý tuyệt đối, không lọc theo độ lệch median.
    """
    if len(beat_times_s) < 2:
        return np.array([]), np.array([])
    nn = np.diff(beat_times_s) * 1000.0
    nn_times = beat_times_s[1:]
    mask = (nn >= NN_MIN_MS) & (nn <= NN_MAX_MS)
    return nn[mask], nn_times[mask]
