"""Quản lý vòng đời nạp model (thread-safe) — logic xác minh SHA-256 & suy luận V6 nằm tại `app/services/v6/stacking_bundle.py`."""

import glob
import json
import logging
import os
import threading

import joblib

from app.config import settings
from app.services.v6.explainability import explain_prediction
from app.services.v6.stacking_bundle import (
    extract_feature_names,
    run_model_inference,
    validate_model_bundle,
    verify_artifact_sha256,
)

logger = logging.getLogger("uvicorn.error")


class PredictionService:
    def __init__(self):
        self._lock = threading.RLock()
        self.model = None
        self.is_model_loaded = False
        self.active_model_file = settings.MODEL_FILE
        self.model_version = ""
        self.expected_features: list[str] = []
        self._models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
        )
        self.load_model(self.active_model_file)

    def _get_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    def get_state_snapshot(self) -> tuple[object, list[str], bool, str, str]:
        """Đọc ảnh chụp nhất quán của model đang active dưới lock."""
        with self._get_lock():
            return (
                self.model,
                list(self.expected_features),
                self.is_model_loaded,
                self.active_model_file,
                self.model_version,
            )

    def _extract_feature_names(self, model) -> list[str]:
        return extract_feature_names(model)

    def _validate(self, model, filename: str) -> tuple[bool, str]:
        return validate_model_bundle(model, filename)

    def _read_card(self, model_filename: str) -> dict:
        path = os.path.join(self._models_dir, f"{os.path.splitext(model_filename)[0]}.json")
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as stream:
            card = json.load(stream)
        if not isinstance(card, dict):
            raise ValueError("Model card must be a JSON object.")
        return card

    def load_model(self, model_filename: str) -> bool:
        """Chỉ thay thế model đang chạy sau khi tải, xác minh SHA-256 và kiểm định schema thành công."""
        try:
            if os.path.basename(model_filename) != model_filename:
                raise ValueError("Model must be a file name inside app/models.")
            path = os.path.join(self._models_dir, model_filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Model file not found: {model_filename}")
            card = self._read_card(model_filename)
            if model_filename == "v6_stacking.pkl" and not card.get("sha256"):
                raise ValueError("V6 requires its model card with an artifact SHA-256.")
            if card.get("sha256"):
                verify_artifact_sha256(path, card["sha256"])
            loaded = joblib.load(path)
            ok, reason = self._validate(loaded, model_filename)
            if not ok:
                raise ValueError(reason)
            features = self._extract_feature_names(loaded)
            if isinstance(loaded, dict) and card.get("features") != features:
                raise ValueError("Stacking bundle feature order does not match its model card.")
            version = str(card.get("version") or "").strip().lstrip("vV")
            freeze_version = str(card.get("freeze_version") or "").strip()
            resolved_version = (
                f"v{version}"
                if version
                else (freeze_version or os.path.splitext(model_filename)[0])
            )
            with self._get_lock():
                self.model = loaded
                self.active_model_file = model_filename
                self.model_version = resolved_version
                self.expected_features = features
                self.is_model_loaded = True
            logger.info(
                "Loaded model '%s' (%s, %d features)",
                model_filename,
                resolved_version,
                len(features),
            )
            return True
        except Exception:
            logger.exception("Could not load model '%s'; keeping the active model", model_filename)
            return False

    def list_available_models(self) -> list[dict]:
        paths = glob.glob(os.path.join(self._models_dir, "*.pkl")) + glob.glob(
            os.path.join(self._models_dir, "*.joblib")
        )
        active_model, active_features, is_loaded, active_file, _ = self.get_state_snapshot()
        result = []
        for path in sorted(paths):
            filename = os.path.basename(path)
            active = filename == active_file and is_loaded
            card = self._read_card(filename)
            features = active_features if active else card.get("features")
            model_type = None
            if active:
                model_type = (
                    "StackingEnsembleBundle"
                    if isinstance(active_model, dict)
                    else type(active_model).__name__
                )
            result.append(
                {
                    "filename": filename,
                    "is_active": active,
                    "size_kb": round(os.path.getsize(path) / 1024, 2),
                    "feature_count": len(features) if features else None,
                    "expected_features": features,
                    "model_type": model_type,
                }
            )
        return result

    def predict(self, features_dict: dict) -> tuple[str, float]:
        probability, _ = self.predict_with_base_probabilities(features_dict)
        return "AFib_Probability", round(probability, 4)

    def predict_with_base_probabilities(
        self, features_dict: dict
    ) -> tuple[float, dict[str, float]]:
        """Trả về `(P_meta, base_probabilities)` của V6 Stacking (dùng tính `sigma_dis`)."""
        model, expected_features, is_loaded, active_model_file, _ = self.get_state_snapshot()
        if not is_loaded or model is None:
            raise RuntimeError(f"Model '{active_model_file}' is not loaded.")
        return run_model_inference(model, expected_features, features_dict)

    def explain(
        self,
        features_dict: dict,
        *,
        window_index: int | None = None,
        window_range_s: tuple[float, float] | None = None,
        p_meta: float | None = None,
        sigma_dis: float | None = None,
        base_probabilities: dict[str, float] | None = None,
    ) -> dict | None:
        """Tính giải thích XAI (Ensemble TreeSHAP / Tree Path Attribution) cho cửa sổ quyết định."""
        model, expected_features, is_loaded, _, _ = self.get_state_snapshot()
        if not is_loaded or model is None:
            return None
        try:
            return explain_prediction(
                model,
                expected_features,
                features_dict,
                window_index=window_index,
                window_range_s=window_range_s,
                p_meta=p_meta,
                sigma_dis=sigma_dis,
                base_probabilities=base_probabilities,
            )
        except Exception:
            logger.warning(
                "XAI explanation failed; continuing without xaiExplanation.", exc_info=True
            )
            return None


prediction_service = PredictionService()
