"""HTTP API integration tests for AI Service routes, security guards, readiness, and upload limits."""

import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.routers import prediction as prediction_router
from app.services import consumer as consumer_module


def _synthetic_ppg_csv(seconds: float = 72.0, fs: float = 100.0) -> bytes:
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * fs)) / fs
    rr = np.clip(rng.normal(60.0 / 72.0, 0.015, size=int(seconds * 1.5) + 10), 0.5, 1.5)
    phase = np.interp(t, np.concatenate([[0.0], np.cumsum(rr)]), np.arange(len(rr) + 1))
    ppg = 100000.0 + 1200.0 * (np.sin(2 * np.pi * phase) + 0.25 * np.sin(4 * np.pi * phase))
    lines = ["Time(ms),IR,Bpm,SpO2"]
    for ti, vi in zip(t * 1000.0, ppg, strict=True):
        lines.append(f"{ti:.1f},{vi:.2f},72,98")
    return ("\n".join(lines) + "\n").encode("utf-8")


class ApiEndpointsTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_root_returns_service_metadata_and_request_id(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("X-Request-ID", response.headers)
        self.assertEqual(response.json()["service"], "HealthSense AI AFib Prediction Service")

    def test_readiness_returns_503_when_rabbitmq_configured_but_disconnected(self):
        fake_snapshot = (object(), ["HR_mean", "PPG_AC"], True, "v6_stacking.pkl", "v6.0.0")
        with (
            patch.object(
                prediction_router.prediction_service,
                "get_state_snapshot",
                return_value=fake_snapshot,
            ),
            patch.object(consumer_module.settings, "RABBITMQ_URL", "amqp://broker:5672/"),
            patch.object(prediction_router.consumer, "_is_running", False),
            patch.object(prediction_router.consumer, "connection", None),
        ):
            health = self.client.get("/api/health")
            ready = self.client.get("/api/ready")

        self.assertEqual(health.status_code, 200)
        self.assertFalse(health.json()["rabbitmq_connected"])
        self.assertEqual(ready.status_code, 503)

    def test_switch_model_requires_admin_key_and_rejects_unauthorized(self):
        with (
            patch.object(prediction_router.settings, "AI_ADMIN_API_KEY", "top-secret-admin"),
            patch.object(prediction_router.settings, "ALLOW_UNAUTHENTICATED_MODEL_SWITCH", False),
        ):
            no_header = self.client.post("/api/models/active", json={"model_file": "v4.pkl"})
            wrong_header = self.client.post(
                "/api/models/active",
                json={"model_file": "v4.pkl"},
                headers={"X-AI-Admin-Key": "wrong-key"},
            )
            with patch.object(
                prediction_router.prediction_service, "load_model", return_value=False
            ):
                right_header_bad_file = self.client.post(
                    "/api/models/active",
                    json={"model_file": "missing.pkl"},
                    headers={"X-AI-Admin-Key": "top-secret-admin"},
                )

        self.assertEqual(no_header.status_code, 403)
        self.assertEqual(wrong_header.status_code, 403)
        self.assertEqual(right_header_bad_file.status_code, 400)

    def test_predict_muted_during_workout_and_rejects_short_rr(self):
        muted = self.client.post(
            "/api/predict", json={"rr_intervals": [800.0] * 3, "is_workout_active": True}
        )
        short = self.client.post("/api/predict", json={"rr_intervals": [800.0] * 5})

        self.assertEqual(muted.status_code, 200)
        self.assertEqual(muted.json()["prediction"], "MUTED_DURING_WORKOUT")
        self.assertEqual(short.status_code, 400)

    def test_predict_csv_rejects_bad_extension_missing_columns_and_oversized_file(self):
        bad_ext = self.client.post(
            "/api/predict-csv",
            files={"file": ("notes.txt", b"Time(ms),IR\n0,100\n", "text/plain")},
        )
        missing_cols = self.client.post(
            "/api/predict-csv",
            files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")},
        )
        with patch.object(prediction_router.settings, "MAX_CSV_BYTES", 1024):
            too_large = self.client.post(
                "/api/predict-csv",
                files={"file": ("huge.csv", b"a" * 2048, "text/csv")},
            )

        self.assertEqual(bad_ext.status_code, 400)
        self.assertEqual(missing_cols.status_code, 400)
        self.assertEqual(too_large.status_code, 413)

    def test_predict_csv_succeeds_with_clean_72s_recording(self):
        csv_bytes = _synthetic_ppg_csv(seconds=72.0, fs=100.0)
        fake_snapshot = (object(), ["HR_mean", "PPG_AC"], True, "v6_stacking.pkl", "v6.0.0")
        with (
            patch.object(
                prediction_router.prediction_service,
                "get_state_snapshot",
                return_value=fake_snapshot,
            ),
            patch.object(
                prediction_router.prediction_service,
                "predict_with_base_probabilities",
                return_value=(0.12, {"ExtraTrees": 0.11, "RandomForest": 0.12, "XGBoost": 0.13}),
            ),
        ):
            response = self.client.post(
                "/api/predict-csv",
                files={"file": ("clean_72s.csv", csv_bytes, "text/csv")},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model_version"], "v6.0.0")
        self.assertAlmostEqual(body["confidence"], 0.12, places=3)
        self.assertEqual(body["window_analysis"]["acceptedWindows"], 5)
        self.assertFalse(body["window_analysis"]["alert"])
        self.assertFalse(body["af_alert"])
        self.assertEqual(body["risk_label"], "NORMAL")

    def test_predict_csv_survives_partial_motion_burst_using_clean_windows(self):
        # 52s clean PPG followed by 20s severe high-frequency motion noise:
        # whole-recording SQI fails, yet the first 3 sliding 30s windows are clean and valid!
        rng = np.random.default_rng(42)
        fs = 100.0
        t = np.arange(int(72.0 * fs)) / fs
        rr = np.clip(rng.normal(60.0 / 72.0, 0.015, size=120), 0.5, 1.5)
        phase = np.interp(t, np.concatenate([[0.0], np.cumsum(rr)]), np.arange(len(rr) + 1))
        ppg = 100000.0 + 1200.0 * (np.sin(2 * np.pi * phase) + 0.25 * np.sin(4 * np.pi * phase))
        # Inject strong high-frequency noise into the last 20 seconds (52s..72s)
        ppg[int(52.0 * fs) :] = 100000.0 + rng.normal(0.0, 25000.0, size=int(20.0 * fs))
        lines = ["Time(ms),IR"] + [
            f"{ti:.1f},{vi:.2f}" for ti, vi in zip(t * 1000.0, ppg, strict=True)
        ]
        csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        fake_snapshot = (object(), ["HR_mean", "PPG_AC"], True, "v6_stacking.pkl", "v6.0.0")
        with (
            patch.object(
                prediction_router.prediction_service,
                "get_state_snapshot",
                return_value=fake_snapshot,
            ),
            patch.object(
                prediction_router.prediction_service,
                "predict_with_base_probabilities",
                return_value=(0.15, {"ExtraTrees": 0.14, "RandomForest": 0.15, "XGBoost": 0.16}),
            ),
        ):
            response = self.client.post(
                "/api/predict-csv",
                files={"file": ("partial_motion_72s.csv", csv_bytes, "text/csv")},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertGreaterEqual(body["window_analysis"]["acceptedWindows"], 2)
        self.assertGreaterEqual(body["window_analysis"]["rejectedWindows"], 1)
        self.assertEqual(body["risk_label"], "NORMAL")
        self.assertIsNotNone(body["features"]["HR_mean"])


if __name__ == "__main__":
    unittest.main()
