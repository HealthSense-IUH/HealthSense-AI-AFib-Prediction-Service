"""Chỉ số sinh lý hiển thị bổ sung và sóng đồ thị 300 điểm cho ứng dụng Mobile/Web.

Lưu ý khi trình bày hội đồng: các chỉ số trong file này CHỈ dùng để hiển thị trực quan
trên giao diện người dùng (HR min/max, Baevsky Stress Score, nhịp thở, Perfusion Index,
đồ thị PPG), KHÔNG đưa vào đầu vào của mô hình AI V6.
"""

import numpy as np
from scipy import signal as sp_signal


def hr_range(nn_ms: np.ndarray) -> dict:
    """Nhịp tim min/max theo percentile 5–95 để tránh bị 1 khoảng NN nhiễu kéo lệch."""
    if len(nn_ms) < 5:
        return {}
    inst_hr = 60000.0 / nn_ms
    return {
        "hrMin": round(float(np.percentile(inst_hr, 5)), 1),
        "hrMax": round(float(np.percentile(inst_hr, 95)), 1),
    }


def stress_score(nn_ms: np.ndarray) -> dict:
    """Điểm căng thẳng 0–100 (tham khảo) tính theo chỉ số Baevsky Stress Index."""
    if len(nn_ms) < 10:
        return {}
    bins = np.arange(nn_ms.min() - 25.0, nn_ms.max() + 75.0, 50.0)
    hist, edges = np.histogram(nn_ms, bins=bins)
    if hist.sum() == 0:
        return {}
    k = int(np.argmax(hist))
    amo = hist[k] / hist.sum() * 100.0
    mo_s = (edges[k] + 25.0) / 1000.0
    mxdmn_s = (nn_ms.max() - nn_ms.min()) / 1000.0
    if mo_s <= 0 or mxdmn_s <= 0:
        return {}
    si = amo / (2.0 * mo_s * mxdmn_s)
    score = (np.log(max(si, 1e-6)) - np.log(30.0)) / (np.log(1000.0) - np.log(30.0)) * 100.0
    return {"stressScore": int(np.clip(round(score), 0, 100))}


def respiratory_rate(ppg_raw: np.ndarray, fs: float, duration_s: float) -> dict:
    """Ước lượng nhịp thở (lần/phút) từ dao động hô hấp dải 0.1–0.4 Hz trong sóng PPG."""
    if duration_s < 30 or len(ppg_raw) < int(fs * 30):
        return {}
    freqs, psd = sp_signal.welch(
        ppg_raw - np.mean(ppg_raw), fs=fs, nperseg=min(len(ppg_raw), int(fs * 40))
    )
    band = (freqs >= 0.1) & (freqs <= 0.4)
    if not band.any() or psd[band].max() <= 0:
        return {}
    f_resp = float(freqs[band][np.argmax(psd[band])])
    return {"respiratoryRate": round(f_resp * 60.0, 1)}


def perfusion_index(ppg_raw: np.ndarray, ppg_filtered: np.ndarray) -> dict:
    """Perfusion Index (%) = tỷ số biên độ mạch đập (AC) / thành phần nền (DC)."""
    dc = float(np.median(ppg_raw))
    if dc <= 0:
        return {}
    ac = 2.0 * float(np.sqrt(2.0)) * float(np.std(ppg_filtered))
    return {"perfusionIndex": round(float(ac / dc * 100.0), 2)}


def build_chart_waveform(ppg_array: np.ndarray, fs: float, target_points: int = 300) -> list[float]:
    """Sinh mảng 300 điểm sóng PPG chuẩn hóa [0, 100] phục vụ vẽ biểu đồ trên App/Web."""
    signal = np.asarray(ppg_array, dtype=float)
    if signal.ndim != 1 or len(signal) == 0 or not np.isfinite(fs) or fs <= 2.0:
        return []
    good = np.isfinite(signal)
    if good.sum() < 2:
        return []
    if not good.all():
        idx = np.arange(len(signal))
        signal = np.interp(idx, idx[good], signal[good])

    y_inverted = -1.0 * signal
    low_hz = 0.5
    high_hz = min(5.0, 0.45 * fs)
    if high_hz > low_hz:
        sos = sp_signal.butter(3, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
        min_len = 3 * (2 * sos.shape[0] + 1)
        y_clean = (
            sp_signal.sosfiltfilt(sos, y_inverted) if len(y_inverted) > min_len else y_inverted
        )
    else:
        y_clean = y_inverted

    y_resampled = (
        sp_signal.resample(y_clean, target_points) if len(y_clean) > target_points else y_clean
    )
    if not np.isfinite(y_resampled).all():
        return []
    y_min = float(np.min(y_resampled))
    y_max = float(np.max(y_resampled))
    y_norm = (
        100.0 * (y_resampled - y_min) / (y_max - y_min)
        if y_max > y_min
        else np.zeros_like(y_resampled)
    )
    return np.round(y_norm, 2).tolist()
