"""Đọc & chuẩn hóa file CSV PPG dùng chung giữa HTTP `/api/predict-csv` và RabbitMQ consumer.

Tách riêng để hai đường vào luôn parse cột thời gian, cột PPG, UTF-8 BOM, khoảng trắng
tên cột và chỉ số thiết bị (SpO2, Bpm) hoàn toàn giống nhau.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ParsedPpgCsv:
    time_values: np.ndarray
    ppg_values: np.ndarray
    device_metrics: dict[str, float]


def load_ppg_csv_bytes(content: bytes) -> ParsedPpgCsv:
    """Parse nội dung bytes của file CSV PPG; ném ValueError rõ ràng nếu file lỗi hoặc thiếu cột."""
    if not content or not content.strip():
        raise ValueError("File CSV trống, không có dữ liệu PPG.")

    try:
        df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Không thể đọc file CSV PPG: {exc}") from exc

    if df.empty:
        raise ValueError("File CSV không có dòng dữ liệu nào.")

    # Chuẩn hóa khoảng trắng thừa quanh tên cột (ví dụ " Time(ms) " -> "Time(ms)")
    df.columns = [str(col).strip() for col in df.columns]

    time_col = "Time(ms)" if "Time(ms)" in df.columns else "time"
    ppg_col = "IR" if "IR" in df.columns else "ppg"
    if time_col not in df.columns or ppg_col not in df.columns:
        raise ValueError(
            f"File CSV phải có cột thời gian và tín hiệu (VD: '{time_col}' và '{ppg_col}')"
        )

    time_values = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
    ppg_values = pd.to_numeric(df[ppg_col], errors="coerce").to_numpy(dtype=float)

    # SpO2 / Bpm do firmware tính sẵn (tham khảo; vài giây đầu ghi 0 nên chỉ lấy > 0)
    device_metrics: dict[str, float] = {}
    for col, key in (("SpO2", "deviceSpO2"), ("Bpm", "deviceBpm")):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if len(vals) >= 5:
                device_metrics[key] = round(float(np.median(vals)), 1)

    return ParsedPpgCsv(
        time_values=time_values,
        ppg_values=ppg_values,
        device_metrics=device_metrics,
    )
