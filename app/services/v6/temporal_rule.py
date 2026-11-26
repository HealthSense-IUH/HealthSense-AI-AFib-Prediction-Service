"""Bước 4 của pipeline V6: Trượt cửa sổ 30s/10s và Quy tắc bền vững thời gian (Global Rule V2).

Mỗi bản ghi 72 giây (sau khi bỏ 2 giây đầu còn 70 giây) được cắt thành 5 cửa sổ 30 giây trượt
mỗi 10 giây. Mỗi cửa sổ qua cổng SQI nhận xác suất `P_meta` và độ bất đồng `sigma_dis` giữa
3 base learners. Cảnh báo AF (`alert = True`) chỉ kích hoạt khi thỏa một trong hai nhánh:
- Nhánh bền vững 5 cửa sổ (70 giây): `P_meta >= 0.80` và `sigma_dis <= 0.05` ở 5 cửa sổ liên tiếp.
- Nhánh tin cậy cao 2 cửa sổ (40 giây): `P_meta >= 0.90` và `sigma_dis <= 0.05` ở 2 cửa sổ liên tiếp.
Một cửa sổ bị cổng SQI từ chối sẽ reset cả 2 bộ đếm về 0.
"""

from __future__ import annotations

from typing import Any, Protocol, TypedDict

import numpy as np

from app.services.v6.sqi_gate import PoorSignalQualityError

WINDOW_S = 30.0
STEP_S = 10.0


class _BranchSpec(TypedDict):
    name: str
    p_min: float
    sigma_max: float
    length: int


FIVE_WINDOW_BRANCH: _BranchSpec = {
    "name": "five_window_persistence",
    "p_min": 0.80,
    "sigma_max": 0.05,
    "length": 5,
}
TWO_WINDOW_BRANCH: _BranchSpec = {
    "name": "two_window_high_confidence",
    "p_min": 0.90,
    "sigma_max": 0.05,
    "length": 2,
}


class WindowPredictor(Protocol):
    def predict_with_base_probabilities(
        self, features: dict, /
    ) -> tuple[float, dict[str, float]]: ...


def window_slices(n_samples: int, fs: float) -> list[tuple[int, int]]:
    """Chỉ số cắt [start, stop) cho tất cả cửa sổ đủ 30 giây với bước nhảy 10 giây."""
    n_win = round(WINDOW_S * fs)
    n_step = round(STEP_S * fs)
    if n_win <= 0 or n_step <= 0 or n_samples < n_win:
        return []
    return [(start, start + n_win) for start in range(0, n_samples - n_win + 1, n_step)]


def evaluate_temporal_rule(windows: list[dict]) -> dict:
    """Áp dụng quy tắc bền vững thời gian 2 nhánh lên danh sách cửa sổ theo thứ tự thời gian."""
    runs = {FIVE_WINDOW_BRANCH["name"]: 0, TWO_WINDOW_BRANCH["name"]: 0}
    for window in windows:
        sigma = window.get("sigmaDis")
        if not window.get("accepted") or sigma is None:
            runs = dict.fromkeys(runs, 0)
            continue
        for branch in (TWO_WINDOW_BRANCH, FIVE_WINDOW_BRANCH):
            qualifies = window["pMeta"] >= branch["p_min"] and sigma <= branch["sigma_max"]
            runs[branch["name"]] = runs[branch["name"]] + 1 if qualifies else 0
            if runs[branch["name"]] >= branch["length"]:
                return {"alert": True, "alertBranch": branch["name"], "alertTimeS": window["endS"]}
    return {"alert": False, "alertBranch": None, "alertTimeS": None}


def classify_afib_label(mean_probability: float) -> str:
    """Ánh xạ xác suất trung bình sang nhãn sàng lọc trả về Core Service."""
    if mean_probability < 0.30:
        return "NORMAL"
    if mean_probability < 0.50:
        return "UNCERTAIN"
    if mean_probability < 0.70:
        return "AFIB_SUSPECTED"
    return "AFIB"


def analyse_recording(time_ms, ppg, fs: float, predictor: WindowPredictor) -> dict:
    """Chạy phân tích từng cửa sổ 30s, tính xác suất trung bình và đánh giá Temporal Rule V2."""
    from app.services.feature_engineering import extract_features_from_csv_data

    time_ms = np.asarray(time_ms, dtype=float)
    ppg = np.asarray(ppg, dtype=float)
    slices = window_slices(len(ppg), fs)
    if not slices:
        raise PoorSignalQualityError(
            f"Bản ghi quá ngắn: cần ít nhất {WINDOW_S:.0f} giây tín hiệu để phân tích."
        )

    windows = []
    for index, (start, stop) in enumerate(slices):
        window: dict[str, Any] = {
            "index": index,
            "startS": round(start / fs, 2),
            "endS": round(stop / fs, 2),
        }
        try:
            features = extract_features_from_csv_data(time_ms[start:stop], ppg[start:stop], fs=fs)
            p_meta, base = predictor.predict_with_base_probabilities(features)
            sigma = float(np.std(list(base.values()))) if len(base) > 1 else None
            window.update(
                accepted=True,
                pMeta=float(p_meta),
                sigmaDis=sigma,
                baseProbabilities={name: float(p) for name, p in base.items()},
            )
        except PoorSignalQualityError as error:
            window.update(accepted=False, reason=str(error))
        windows.append(window)

    accepted = [w for w in windows if w["accepted"]]
    if not accepted:
        raise PoorSignalQualityError(
            "Không cửa sổ 30 giây nào đạt chất lượng tín hiệu; vui lòng giữ yên tay và đo lại."
        )

    decision = evaluate_temporal_rule(windows)
    return {
        "windowSeconds": WINDOW_S,
        "stepSeconds": STEP_S,
        "windows": windows,
        "acceptedWindows": len(accepted),
        "rejectedWindows": len(windows) - len(accepted),
        "meanProbability": float(np.mean([w["pMeta"] for w in accepted])),
        "temporalRuleAvailable": all(w["sigmaDis"] is not None for w in accepted),
        **decision,
    }
