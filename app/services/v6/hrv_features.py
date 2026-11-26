"""Bước 3a của pipeline V6: Trích xuất các đặc trưng biến thiên nhịp tim (HRV).

Gồm 3 nhóm toán học đồng bộ bit-exact với `healthsense_core/hrv_features.py` bên ML Lab:
- Miền thời gian (Time-domain): HR_mean, Mean_NN, SDNN, RMSSD, NN50, pNN50, CV.
- Miền tần số (Welch PSD): LF, HF, Total_Power, LF_HF_Ratio, LF_norm, HF_norm.
- Phi tuyến (Non-linear): Poincaré SD1, SD2 và Sample Entropy (m=2, r=0.2*SD).
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import interp1d

from app.services.v6.constants import HF_HIGH, LF_HIGH, LF_LOW, RESAMPLE_FS, VLF_LOW


def compute_time_domain(nn: np.ndarray) -> dict:
    """7 đặc trưng miền thời gian phản ánh tốc độ và độ dao động giữa các nhịp tim."""
    mean_nn = np.mean(nn)
    sdnn = np.std(nn, ddof=1)
    diff = np.diff(nn)
    rmssd = np.sqrt(np.mean(diff**2)) if len(diff) else 0.0
    nn50 = int(np.sum(np.abs(diff) > 50)) if len(diff) else 0
    pnn50 = nn50 / len(diff) * 100 if len(diff) else 0.0
    return {
        "HR_mean": 60000.0 / mean_nn,
        "Mean_NN": mean_nn,
        "SDNN": sdnn,
        "RMSSD": rmssd,
        "NN50": nn50,
        "pNN50": pnn50,
        "CV": sdnn / mean_nn,
    }


def compute_frequency_domain(nn: np.ndarray, nn_times: np.ndarray) -> dict:
    """Đặc trưng miền tần số bằng nội suy bậc 3 (4 Hz) + ước lượng phổ Welch."""
    out = {
        "LF": 0.0,
        "HF": 0.0,
        "Total_Power": 0.0,
        "LF_HF_Ratio": 0.0,
        "LF_norm": 0.0,
        "HF_norm": 0.0,
    }
    if len(nn) < 4:
        return out

    t_uniform = np.arange(nn_times[0], nn_times[-1], 1.0 / RESAMPLE_FS)
    if len(t_uniform) < 8:
        return out
    interp = interp1d(nn_times, nn, kind="cubic", fill_value="extrapolate")
    nn_uniform = interp(t_uniform)
    nn_uniform = nn_uniform - np.mean(nn_uniform)

    nperseg = min(len(nn_uniform), 128)
    freqs, psd = sp_signal.welch(nn_uniform, fs=RESAMPLE_FS, nperseg=nperseg)

    def band_power(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            return 0.0
        return float(np.trapezoid(psd[mask], freqs[mask]))

    lf = band_power(LF_LOW, LF_HIGH)
    hf = band_power(LF_HIGH, HF_HIGH)
    total = band_power(VLF_LOW, HF_HIGH)

    out["LF"] = lf
    out["HF"] = hf
    out["Total_Power"] = total
    out["LF_HF_Ratio"] = lf / hf if hf > 0 else 0.0
    if lf + hf > 0:
        out["LF_norm"] = lf / (lf + hf) * 100
        out["HF_norm"] = hf / (lf + hf) * 100
    return out


def compute_poincare(nn: np.ndarray) -> dict:
    """Đặc trưng hình học Poincaré (SD1: biến thiên ngắn hạn, SD2: biến thiên dài hạn)."""
    diff = np.diff(nn)
    if len(diff) == 0:
        return {"SD1": 0.0, "SD2": 0.0}
    sd_diff = np.std(diff, ddof=1) if len(diff) > 1 else 0.0
    sdnn = np.std(nn, ddof=1)
    sd1 = np.sqrt(0.5) * sd_diff
    sd2_sq = 2 * sdnn**2 - 0.5 * sd_diff**2
    sd2 = np.sqrt(sd2_sq) if sd2_sq > 0 else 0.0
    return {"SD1": sd1, "SD2": sd2}


def compute_sample_entropy(nn: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample Entropy (m=2, r=0.2*SD) đo mức độ hỗn loạn/bất quy tắc của chuỗi nhịp tim."""
    n = len(nn)
    if n < m + 2:
        return 0.0
    sd = np.std(nn, ddof=1)
    if sd == 0:
        return 0.0
    r = r_factor * sd

    def count_matches(mm: int) -> int:
        templates = np.array([nn[i : i + mm] for i in range(n - mm + 1)])
        count = 0
        for i in range(len(templates)):
            dist = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            count += int(np.sum(dist <= r))
        return count

    b = count_matches(m)
    a = count_matches(m + 1)
    if a == 0 or b == 0:
        return 0.0
    return float(-np.log(a / b))


def compute_hrv_features(nn_ms: np.ndarray, nn_times_s: np.ndarray) -> dict:
    """Tính đủ 16 đặc trưng HRV; model V6 tự lấy đúng 13 đặc trưng HRV (+ PPG_AC = 14)."""
    features: dict = {}
    features.update(compute_time_domain(nn_ms))
    features.update(compute_frequency_domain(nn_ms, nn_times_s))
    features.update(compute_poincare(nn_ms))
    features["SampEn"] = compute_sample_entropy(nn_ms)
    return {k: float(v) for k, v in features.items()}
