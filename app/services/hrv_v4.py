"""Facade tương thích ngược — toàn bộ logic xử lý tín hiệu, SQI và HRV đã tách vào `app/services/v6/`.

Giữ nguyên toàn bộ hằng số và tên hàm để `tests/test_parity_v6.py` và các module hiện hành
import không cần thay đổi.
"""

import numpy as np

from app.services.v6.constants import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    BANDPASS_ORDER,
    HF_HIGH,
    HRV_FEATURE_NAMES,
    LF_HIGH,
    LF_LOW,
    MIN_BEAT_DISTANCE_S,
    MIN_BEATS,
    NN_MAX_MS,
    NN_MIN_MS,
    PEAK_PROMINENCE_Z,
    RESAMPLE_FS,
    SQI_HR_BAND,
    SQI_HR_MAX,
    SQI_HR_MIN,
    SQI_MIN_SPECTRAL_CONC,
    SQI_MIN_VALID_RATIO,
    VLF_LOW,
)
from app.services.v6.display_metrics import (
    hr_range as _hr_range,
)
from app.services.v6.display_metrics import (
    perfusion_index as _perfusion_index,
)
from app.services.v6.display_metrics import (
    respiratory_rate as _respiratory_rate,
)
from app.services.v6.display_metrics import (
    stress_score as _stress_score,
)
from app.services.v6.hrv_features import compute_hrv_features
from app.services.v6.signal_processing import bandpass_filter, beats_to_nn, detect_beats
from app.services.v6.sqi_gate import (
    PoorSignalQualityError,
)
from app.services.v6.sqi_gate import (
    check_signal_quality as _check_quality,
)
from app.services.v6.sqi_gate import (
    spectral_concentration as _spectral_concentration,
)

__all__ = [
    "BANDPASS_HIGH",
    "BANDPASS_LOW",
    "BANDPASS_ORDER",
    "HF_HIGH",
    "HRV_FEATURE_NAMES",
    "LF_HIGH",
    "LF_LOW",
    "MIN_BEATS",
    "MIN_BEAT_DISTANCE_S",
    "NN_MAX_MS",
    "NN_MIN_MS",
    "PEAK_PROMINENCE_Z",
    "RESAMPLE_FS",
    "SQI_HR_BAND",
    "SQI_HR_MAX",
    "SQI_HR_MIN",
    "SQI_MIN_SPECTRAL_CONC",
    "SQI_MIN_VALID_RATIO",
    "VLF_LOW",
    "PoorSignalQualityError",
    "bandpass_filter",
    "beats_to_nn",
    "compute_hrv_features",
    "detect_beats",
    "extract_features_from_ppg",
    "extract_features_from_rr",
]


def extract_features_from_ppg(time_ms: np.ndarray, ppg: np.ndarray, fs: float = 125.0) -> dict:
    """Raw PPG -> lọc bandpass, kiểm tra SQI, trích 16 đặc trưng HRV + chỉ số hiển thị."""
    ppg = np.asarray(ppg, dtype=np.float64)
    if np.isnan(ppg).any():
        idx = np.arange(len(ppg))
        good = ~np.isnan(ppg)
        if good.sum() < MIN_BEATS:
            raise PoorSignalQualityError("Tín hiệu PPG toàn giá trị trống (NaN).")
        ppg = np.interp(idx, idx[good], ppg[good])

    filtered = bandpass_filter(ppg, fs)
    beat_times = detect_beats(filtered, fs)
    nn_ms, nn_times = beats_to_nn(beat_times)

    duration_s = (time_ms[-1] - time_ms[0]) / 1000.0 if len(time_ms) >= 2 else 0.0
    conc = _spectral_concentration(filtered, fs)
    sqi = _check_quality(max(len(beat_times) - 1, 0), nn_ms, duration_s, spectral_conc=conc)

    features = compute_hrv_features(nn_ms, nn_times)
    features.update(sqi)
    features["nnIntervals"] = [round(float(v), 1) for v in nn_ms]
    features.update(_hr_range(nn_ms))
    features.update(_stress_score(nn_ms))
    features.update(_respiratory_rate(ppg, fs, duration_s))
    features.update(_perfusion_index(ppg, filtered))
    return features


def extract_features_from_rr(rr_intervals_ms: list[float]) -> dict:
    """Chuỗi khoảng nhịp (ms, do client tự dò) -> kiểm tra SQI, trích 16 đặc trưng HRV."""
    rr = np.asarray(rr_intervals_ms, dtype=np.float64)
    mask = (rr >= NN_MIN_MS) & (rr <= NN_MAX_MS)
    nn = rr[mask]
    nn_times = np.cumsum(nn) / 1000.0

    duration_s = float(np.sum(rr) / 1000.0)
    sqi = _check_quality(len(rr), nn, duration_s)

    features = compute_hrv_features(nn, nn_times)
    features.update(sqi)
    features["nnIntervals"] = [round(float(v), 1) for v in nn]
    features.update(_hr_range(nn))
    features.update(_stress_score(nn))
    return features
