"""Bước 1 của pipeline V6: Chuẩn bị bản ghi PPG, resample về chuẩn 100 Hz, lọc Bandpass và dò nhịp."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import interpolate
from scipy import signal as sp_signal

from app.services.v6.constants import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    BANDPASS_ORDER,
    DEFAULT_FS,
    MIN_BEAT_DISTANCE_S,
    MIN_SUPPORTED_FS,
    NN_MAX_MS,
    NN_MIN_MS,
    PEAK_PROMINENCE_Z,
    TARGET_FS,
    WARMUP_MS,
)

_FS_ESTIMATE_SAMPLES = 100
_MIN_SAMPLES_AFTER_TRIM = 100
_FS_NOOP_TOLERANCE_HZ = 0.5
_UNIFORM_CV_THRESHOLD = 0.05


def _fill_nonfinite_ppg(ppg: np.ndarray) -> np.ndarray:
    """Nội suy tuyến tính các điểm NaN/Inf hiếm gặp trong sóng PPG trước khi resample."""
    good = np.isfinite(ppg)
    if good.all():
        return ppg
    if int(np.sum(good)) < 2:
        raise ValueError("Tín hiệu PPG không đủ mẫu hữu hạn để chuẩn hóa tần số lấy mẫu.")
    idx = np.arange(len(ppg), dtype=float)
    return np.interp(idx, idx[good], ppg[good])


def resample_to_target_fs(
    time_ms: np.ndarray,
    ppg: np.ndarray,
    fs_in: float,
    target_fs: float = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chuẩn hóa mọi tín hiệu PPG từ các adapter (25–500 Hz, đều hoặc BLE jitter) về `target_fs` (100 Hz).

    - Nếu tín hiệu đã đều và gần `target_fs` (±0.5 Hz): giữ nguyên (zero-op) để bảo toàn tuyệt đối độ chính xác HuyWatch.
    - Nếu timestamp đều ở tần số khác (vd: 25, 32, 50, 64, 125, 135, 200, 250 Hz):
      dùng `scipy.signal.resample_poly(..., padtype="edge")` (polyphase FIR có sẵn chống răng cưa anti-aliasing,
      không méo biên với tín hiệu PPG có DC offset lớn).
    - Nếu timestamp BLE không đều / có rớt gói:
      lọc thông thấp anti-aliasing (khi hạ tần số) rồi nội suy `scipy.interpolate.PchipInterpolator` lên lưới đều 100 Hz.
    """
    if not np.isfinite(fs_in) or fs_in < MIN_SUPPORTED_FS:
        raise ValueError(
            f"Tần số lấy mẫu fs={fs_in:.2f} Hz quá thấp (yêu cầu tối thiểu {MIN_SUPPORTED_FS:.0f} Hz cho PPG)."
        )
    if not np.isfinite(target_fs) or target_fs <= 2.0 * BANDPASS_HIGH:
        raise ValueError(f"Tần số đích target_fs={target_fs} Hz không hợp lệ.")

    t_arr = np.asarray(time_ms, dtype=float)
    y_arr = _fill_nonfinite_ppg(np.asarray(ppg, dtype=float))
    if len(t_arr) != len(y_arr) or len(y_arr) < 2:
        raise ValueError("Cột thời gian và PPG phải có cùng độ dài (>= 2 mẫu).")

    dt = np.diff(t_arr)
    finite_dt = dt[np.isfinite(dt) & (dt > 0)]
    median_dt = float(np.median(finite_dt)) if len(finite_dt) > 0 else (1000.0 / fs_in)
    is_uniform = (
        bool(np.all(np.isfinite(dt) & (dt > 0)))
        and median_dt > 0
        and float(np.std(dt) / median_dt) < _UNIFORM_CV_THRESHOLD
    )

    # Nhánh nhanh: đã đúng chuẩn ~100 Hz và timestamp đều -> trả nguyên bản
    if is_uniform and abs(fs_in - target_fs) < _FS_NOOP_TOLERANCE_HZ:
        return t_arr, y_arr, float(fs_in)

    # Nhánh 1: Lấy mẫu đều ở tần số khác -> polyphase resampling (có chống aliasing + padtype='edge')
    if is_uniform:
        ratio = Fraction(target_fs / fs_in).limit_denominator(500)
        up, down = ratio.numerator, ratio.denominator
        y_resampled = sp_signal.resample_poly(y_arr, up=up, down=down, padtype="edge")
        t_resampled = t_arr[0] + np.arange(len(y_resampled), dtype=float) * (1000.0 / target_fs)
        return t_resampled, np.asarray(y_resampled, dtype=float), float(target_fs)

    # Nhánh 2: Timestamp không đều (BLE jitter / mất gói) -> khử trùng lặp, anti-alias rồi nội suy PCHIP
    valid_t = np.isfinite(t_arr)
    if int(np.sum(valid_t)) < 2:
        raise ValueError("Cột thời gian không đủ mốc hợp lệ để nội suy về chuẩn 100 Hz.")
    t_unique, unique_idx = np.unique(t_arr[valid_t], return_index=True)
    y_unique = y_arr[valid_t][unique_idx]
    if len(t_unique) < 2 or t_unique[-1] <= t_unique[0]:
        raise ValueError("Khoảng thời gian PPG không hợp lệ để nội suy.")

    if fs_in > target_fs:
        cutoff = min(0.45 * target_fs, 0.45 * fs_in)
        sos = sp_signal.butter(BANDPASS_ORDER, cutoff, btype="lowpass", fs=fs_in, output="sos")
        min_len = 3 * (2 * sos.shape[0] + 1)
        if len(y_unique) > min_len:
            y_unique = sp_signal.sosfiltfilt(sos, y_unique)

    step_ms = 1000.0 / target_fs
    t_uniform = np.arange(t_unique[0], t_unique[-1] + 1e-6, step_ms, dtype=float)
    pchip = interpolate.PchipInterpolator(t_unique, y_unique)
    y_uniform = np.asarray(pchip(t_uniform), dtype=float)
    return t_uniform, y_uniform, float(target_fs)


def prepare_recording(
    time_values,
    ppg_values,
    target_fs: float | None = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chuẩn hóa cột thời gian về ms, ước lượng `fs`, bỏ 2s đầu và resample về chuẩn 100 Hz."""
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
    has_valid_timestamps = False
    if len(finite_times) >= 2:
        sample_diffs = np.diff(finite_times[:_FS_ESTIMATE_SAMPLES])
        pos_diffs = sample_diffs[np.isfinite(sample_diffs) & (sample_diffs > 0)]
        if len(pos_diffs) > 0:
            dt_s = float(np.median(pos_diffs)) / 1000.0
            if np.isfinite(dt_s) and dt_s > 0:
                fs = 1.0 / dt_s
                has_valid_timestamps = True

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

    # Chuẩn hóa mọi thiết bị/adapter có timestamp hợp lệ về cùng tần số chuẩn 100 Hz
    if target_fs is not None and has_valid_timestamps and len(time_ms) >= 2:
        time_ms, ppg, fs = resample_to_target_fs(time_ms, ppg, fs, target_fs=target_fs)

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
