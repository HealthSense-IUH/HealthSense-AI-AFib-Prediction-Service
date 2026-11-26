"""Bước 5 của pipeline V6: Kiểm định tính toàn vẹn (SHA-256) và suy luận V6C Stacking Bundle.

Kiểm tra file `.pkl` khớp SHA-256 trên model card JSON, kiểm tra đúng thứ tự 14 đặc trưng
của 3 base learners (ExtraTrees, RandomForest, XGBoost) và chạy suy luận 2 tầng:
14 đặc trưng -> 3 xác suất base learners -> Meta-Learner (StandardScaler + LogisticRegression) -> P_meta.
"""

import hashlib

import numpy as np
import pandas as pd

from app.services.v6.constants import SUPPORTED_FEATURE_NAMES


def extract_feature_names(model) -> list[str]:
    """Đọc danh sách và thứ tự tên đặc trưng mà model yêu cầu."""
    if isinstance(model, dict):
        features = model.get("features", [])
        if not isinstance(features, (list, tuple, np.ndarray)):
            return []
        return [str(name) for name in features]
    if hasattr(model, "feature_names_in_"):
        return [str(name) for name in model.feature_names_in_]
    if hasattr(model, "steps") and model.steps:
        for step in (model.steps[0][1], model.steps[-1][1]):
            if hasattr(step, "feature_names_in_"):
                return [str(name) for name in step.feature_names_in_]
    return []


def verify_artifact_sha256(file_path: str, expected_sha256: str) -> None:
    """Xác minh băm SHA-256 của file model `.pkl` khớp với model card."""
    with open(file_path, "rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != expected_sha256:
        raise ValueError("Model file SHA-256 does not match its card.")


def validate_model_bundle(model, filename: str) -> tuple[bool, str]:
    """Kiểm định schema của V6C stacking bundle (hoặc pipeline legacy) trước khi kích hoạt."""
    names = extract_feature_names(model)
    if not names or len(set(names)) != len(names):
        return False, f"'{filename}' must declare unique feature names."
    unknown = [name for name in names if name not in SUPPORTED_FEATURE_NAMES]
    if unknown:
        return False, f"'{filename}' requires unsupported features: {unknown}."

    if isinstance(model, dict):
        bases = model.get("base_models")
        meta = model.get("meta")
        if not isinstance(bases, dict) or not bases:
            return False, "Stacking bundle must contain fitted base_models."
        if not (hasattr(meta, "steps") and len(meta.steps) >= 2):
            return False, "Stacking meta model must include its preprocessing pipeline."
        if not hasattr(meta, "predict_proba"):
            return False, "Stacking meta model must support predict_proba."
        if getattr(meta, "n_features_in_", None) != len(bases):
            return False, "Stacking meta input count does not match the base models."
        if list(getattr(meta, "classes_", [])) != [0, 1]:
            return False, "Stacking meta model must use binary classes [0, 1]."
        meta_names = extract_feature_names(meta)
        if meta_names and set(meta_names) != set(bases):
            return False, "Stacking meta feature names do not match the base models."
        for name, base in bases.items():
            if not hasattr(base, "predict_proba"):
                return False, f"Base model '{name}' must support predict_proba."
            if extract_feature_names(base) != names:
                return False, f"Base model '{name}' feature order does not match the bundle."
            if list(getattr(base, "classes_", [])) != [0, 1]:
                return False, f"Base model '{name}' must use binary classes [0, 1]."
        return True, ""

    if not (hasattr(model, "steps") and len(getattr(model, "steps", [])) >= 2):
        return False, f"'{filename}' must include its preprocessing pipeline."
    return True, ""


def run_model_inference(
    model, expected_features: list[str], features_dict: dict
) -> tuple[float, dict[str, float]]:
    """Chạy suy luận V6C Stacking (hoặc legacy) và trả về `(P_meta, base_probabilities)`."""
    missing = [name for name in expected_features if name not in features_dict]
    if missing:
        raise ValueError(
            f"Missing required model features: {missing}. "
            "V6 needs raw PPG (CSV) or a supplied ppg_ac value; RR alone cannot provide PPG_AC."
        )
    input_df = pd.DataFrame(
        [[features_dict[name] for name in expected_features]],
        columns=expected_features,
    )
    if not np.isfinite(input_df.to_numpy(dtype=float)).all():
        raise ValueError("Model features must all be finite numbers.")

    base_output: dict[str, float] = {}
    if isinstance(model, dict):
        bases = model["base_models"]
        meta = model["meta"]
        base_probabilities = pd.DataFrame(
            {name: base.predict_proba(input_df)[:, 1] for name, base in bases.items()}
        )
        base_output = {name: float(base_probabilities[name].iloc[0]) for name in bases}
        meta_names = extract_feature_names(meta)
        meta_input = base_probabilities[meta_names] if meta_names else base_probabilities.to_numpy()
        probabilities = meta.predict_proba(meta_input)[0]
        classes = list(meta.classes_)
    elif hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
    else:
        predicted = str(model.predict(input_df)[0]).strip().lower()
        return float(predicted in ("1", "1.0", "afib", "true")), {}

    positive = [
        index
        for index, value in enumerate(classes)
        if str(value).strip().lower() in ("1", "1.0", "afib", "true")
    ]
    if len(positive) != 1:
        raise ValueError("Model must declare exactly one AFib class.")
    probability = float(probabilities[positive[0]])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Model returned an invalid probability.")
    return probability, base_output
