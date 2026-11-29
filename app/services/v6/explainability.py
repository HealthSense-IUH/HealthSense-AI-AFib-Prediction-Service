"""Bước 6 của pipeline V6: Giải thích quyết định AI (Explainable AI — Ensemble Tree Attribution).

Tính toán đóng góp cục bộ của từng đặc trưng sinh lý (HRV + PPG_AC) ngay trong thời gian suy luận
(< 5 ms, không cần cài thêm gói `shap`):
- XGBoost / LightGBM / CatBoost: Exact native TreeSHAP (`pred_contribs=True` / `pred_contrib=True`),
  quy đổi tuyến tính về thang xác suất [0, 1].
- RandomForest / ExtraTrees (scikit-learn): Exact Tree Path Attribution (Saabas) trên tập cây quyết định,
  thỏa mãn đẳng thức `base_value + sum(contributions) == predict_proba(x)[1]`.
- Tổng hợp các base learner theo trọng số dương của Meta-Learner (StandardScaler + LogisticRegression).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from app.services.v6.stacking_bundle import extract_feature_names

logger = logging.getLogger("uvicorn.error")

_CONSENSUS_HIGH_MAX = 0.05
_CONSENSUS_MODERATE_MAX = 0.12


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _positive_class_index(classes: Any) -> int:
    class_list = list(classes) if classes is not None else [0, 1]
    for idx, value in enumerate(class_list):
        if str(value).strip().lower() in ("1", "1.0", "afib", "true"):
            return idx
    return min(1, len(class_list) - 1)


def _unwrap_pipeline(estimator: Any, input_df: pd.DataFrame) -> tuple[Any, np.ndarray]:
    """Chạy các bước tiền xử lý (Imputer/Scaler...) nếu estimator là sklearn Pipeline."""
    if hasattr(estimator, "steps") and len(estimator.steps) >= 2:
        transformed: Any = input_df
        for _, step in estimator.steps[:-1]:
            if step is not None and step != "passthrough":
                transformed = step.transform(transformed)
        return estimator.steps[-1][1], np.asarray(transformed, dtype=float)
    return estimator, input_df.to_numpy(dtype=float)


def _scale_logodds_to_prob_contribs(phi: np.ndarray, bias: float) -> np.ndarray:
    """Quy đổi vector SHAP log-odds sang đóng góp xác suất sao cho sum(out) == p - sigmoid(bias)."""
    phi_arr = np.asarray(phi, dtype=float)
    total_phi = float(np.sum(phi_arr))
    if abs(total_phi) < 1e-12:
        return np.zeros_like(phi_arr)
    p_base = _sigmoid(float(bias))
    p_pred = _sigmoid(float(bias) + total_phi)
    return phi_arr * ((p_pred - p_base) / total_phi)


def _forest_tree_path_contribs(forest: Any, x_row: np.ndarray) -> np.ndarray | None:
    """Exact Tree Path Attribution cho RandomForestClassifier / ExtraTreesClassifier."""
    estimators = getattr(forest, "estimators_", None)
    if not estimators:
        return None

    pos_idx = _positive_class_index(getattr(forest, "classes_", [0, 1]))
    n_features = x_row.shape[0]
    total = np.zeros(n_features, dtype=float)
    valid_trees = 0

    for est in estimators:
        tree = getattr(est, "tree_", None)
        if tree is None:
            continue
        features = tree.feature
        thresholds = tree.threshold
        children_left = tree.children_left
        children_right = tree.children_right
        values = tree.value

        node = 0
        # Tính xác suất lớp dương tại node gốc
        root_counts = values[node, 0]
        root_sum = float(np.sum(root_counts))
        if root_sum <= 0:
            continue
        prev_prob = float(root_counts[pos_idx]) / root_sum

        while children_left[node] != children_right[node]:
            feat_idx = int(features[node])
            next_node = (
                int(children_left[node])
                if x_row[feat_idx] <= thresholds[node]
                else int(children_right[node])
            )
            counts = values[next_node, 0]
            denom = float(np.sum(counts))
            next_prob = float(counts[pos_idx]) / denom if denom > 0 else prev_prob
            if 0 <= feat_idx < n_features:
                total[feat_idx] += next_prob - prev_prob
            prev_prob = next_prob
            node = next_node
        valid_trees += 1

    if valid_trees == 0:
        return None
    return total / float(valid_trees)


def _explain_single_estimator(
    estimator: Any, input_df: pd.DataFrame, expected_features: list[str]
) -> np.ndarray | None:
    """Tính vector đóng góp độ dài len(expected_features) trên thang xác suất cho 1 model."""
    clf, x_arr = _unwrap_pipeline(estimator, input_df)
    if x_arr.ndim != 2 or x_arr.shape[1] != len(expected_features):
        return None

    # 1. XGBoost native exact TreeSHAP
    if hasattr(clf, "get_booster"):
        try:
            import xgboost as xgb

            booster = clf.get_booster()
            booster_names = booster.feature_names
            dmatrix = (
                xgb.DMatrix(x_arr, feature_names=booster_names)
                if booster_names and len(booster_names) == x_arr.shape[1]
                else xgb.DMatrix(x_arr)
            )
            raw = np.asarray(booster.predict(dmatrix, pred_contribs=True), dtype=float)[0]
            if len(raw) == len(expected_features) + 1:
                return _scale_logodds_to_prob_contribs(raw[:-1], float(raw[-1]))
        except Exception:
            logger.debug(
                "XGBoost native TreeSHAP failed; skipping XGBoost attribution.", exc_info=True
            )

    # 2. LightGBM native exact TreeSHAP
    if type(clf).__name__.startswith("LGBM"):
        try:
            raw = np.asarray(clf.predict(x_arr, pred_contrib=True), dtype=float)[0]
            if len(raw) == len(expected_features) + 1:
                return _scale_logodds_to_prob_contribs(raw[:-1], float(raw[-1]))
        except Exception:
            logger.debug(
                "LightGBM native TreeSHAP failed; skipping LGBM attribution.", exc_info=True
            )

    # 3. CatBoost native exact TreeSHAP
    if "CatBoost" in type(clf).__name__ and hasattr(clf, "get_feature_importance"):
        try:
            from catboost import Pool

            raw = np.asarray(
                clf.get_feature_importance(Pool(x_arr), type="ShapValues"), dtype=float
            )[0]
            if len(raw) == len(expected_features) + 1:
                return _scale_logodds_to_prob_contribs(raw[:-1], float(raw[-1]))
        except Exception:
            logger.debug(
                "CatBoost native TreeSHAP failed; skipping CatBoost attribution.", exc_info=True
            )

    # 4. scikit-learn RandomForest / ExtraTrees exact Tree Path Attribution
    if hasattr(clf, "estimators_"):
        contribs = _forest_tree_path_contribs(clf, x_arr[0])
        if contribs is not None:
            return contribs

    # 5. Linear model fallback (LogisticRegression / LinearSVC)
    if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
        coef = np.asarray(clf.coef_, dtype=float)
        if coef.ndim == 2 and coef.shape[1] == len(expected_features):
            w = coef[0]
            bias = float(np.asarray(clf.intercept_, dtype=float).ravel()[0])
            return _scale_logodds_to_prob_contribs(w * x_arr[0], bias)

    return None


def _compute_meta_weights(meta: Any, base_names: list[str]) -> dict[str, float]:
    """Trích trọng số tương đối của từng base model từ Meta-Learner (StandardScaler + LogisticRegression)."""
    if not base_names:
        return {}
    uniform = {name: 1.0 / len(base_names) for name in base_names}
    if not (hasattr(meta, "steps") and len(meta.steps) >= 2):
        return uniform

    try:
        clf = meta.steps[-1][1]
        if not hasattr(clf, "coef_"):
            return uniform
        coef = np.asarray(clf.coef_, dtype=float).ravel()
        meta_names = extract_feature_names(meta) or base_names
        if len(coef) != len(meta_names):
            return uniform

        scale = np.ones_like(coef)
        for _, step in meta.steps[:-1]:
            if hasattr(step, "scale_") and step.scale_ is not None:
                step_scale = np.asarray(step.scale_, dtype=float).ravel()
                if len(step_scale) == len(coef):
                    scale = np.where(step_scale > 1e-12, step_scale, 1.0)

        raw_weights = {
            name: max(0.0, float(c / s)) for name, c, s in zip(meta_names, coef, scale, strict=True)
        }
        filtered = {name: raw_weights.get(name, 0.0) for name in base_names}
        total = sum(filtered.values())
        if total <= 1e-12:
            return uniform
        return {name: val / total for name, val in filtered.items()}
    except Exception:
        return uniform


def _consensus_level(sigma_dis: float | None) -> str | None:
    if sigma_dis is None or not np.isfinite(sigma_dis):
        return None
    if sigma_dis <= _CONSENSUS_HIGH_MAX:
        return "high"
    if sigma_dis <= _CONSENSUS_MODERATE_MAX:
        return "moderate"
    return "low"


def explain_prediction(
    model: Any,
    expected_features: list[str],
    features_dict: dict[str, Any],
    *,
    top_k: int = 6,
    window_index: int | None = None,
    window_range_s: tuple[float, float] | None = None,
    p_meta: float | None = None,
    sigma_dis: float | None = None,
    base_probabilities: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Tạo đối tượng `xaiExplanation` gọn nhẹ, sẵn sàng nhúng vào `hrvFeaturesJson`."""
    if not model or not expected_features:
        return None
    if any(name not in features_dict for name in expected_features):
        return None

    values = [float(features_dict[name]) for name in expected_features]
    if not np.isfinite(values).all():
        return None
    input_df = pd.DataFrame([values], columns=expected_features)

    combined = np.zeros(len(expected_features), dtype=float)
    explained_weight = 0.0

    if isinstance(model, dict) and isinstance(model.get("base_models"), dict):
        bases: dict[str, Any] = model["base_models"]
        meta = model.get("meta")
        weights = _compute_meta_weights(meta, list(bases.keys()))
        for name, base_est in bases.items():
            contrib = _explain_single_estimator(base_est, input_df, expected_features)
            if contrib is not None and np.isfinite(contrib).all():
                w = weights.get(name, 1.0 / len(bases))
                combined += w * contrib
                explained_weight += w
    else:
        contrib = _explain_single_estimator(model, input_df, expected_features)
        if contrib is not None and np.isfinite(contrib).all():
            combined = contrib
            explained_weight = 1.0

    if explained_weight <= 0.0:
        return None

    combined = combined / explained_weight
    ranked_indices = np.argsort(-np.abs(combined))[: max(1, min(top_k, len(expected_features)))]

    top_factors = [
        {
            "feature": expected_features[i],
            "value": round(float(values[i]), 4),
            "contribution": round(float(combined[i]), 4),
            "direction": "afib" if float(combined[i]) >= 0.0 else "normal",
        }
        for i in ranked_indices
        if abs(float(combined[i])) >= 1e-4
    ]

    base_models_list = [
        {"name": str(name), "probability": round(float(prob), 4)}
        for name, prob in (base_probabilities or {}).items()
        if np.isfinite(prob)
    ]

    return {
        "method": "ensemble_tree_shap",
        "windowIndex": window_index,
        "windowRangeS": [round(float(window_range_s[0]), 1), round(float(window_range_s[1]), 1)]
        if window_range_s is not None
        else None,
        "pMeta": round(float(p_meta), 4) if p_meta is not None and np.isfinite(p_meta) else None,
        "sigmaDis": round(float(sigma_dis), 4)
        if sigma_dis is not None and np.isfinite(sigma_dis)
        else None,
        "consensus": _consensus_level(sigma_dis),
        "baseModels": base_models_list,
        "topFactors": top_factors,
    }
