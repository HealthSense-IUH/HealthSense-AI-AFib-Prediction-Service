"""Unit tests for AI Service P1 resilience: fail URL, callback pooling, healthcheck, and thread-safe model snapshot."""

import unittest
from unittest.mock import MagicMock, patch

from app.routers import prediction as prediction_router
from app.services import consumer as consumer_module
from app.services.consumer import (
    RabbitMQConsumer,
    _build_fail_callback_url,
    _send_callback_with_retry,
)


class ServiceResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_build_fail_callback_url_strips_trailing_slash(self):
        self.assertEqual(
            _build_fail_callback_url("https://api.example.com/api/health-records/ai-callback/"),
            "https://api.example.com/api/health-records/ai-callback/fail",
        )
        self.assertEqual(
            _build_fail_callback_url("https://api.example.com/api/health-records/ai-callback"),
            "https://api.example.com/api/health-records/ai-callback/fail",
        )
        self.assertEqual(_build_fail_callback_url("   "), "")

    def test_send_callback_reuses_injected_http_client(self):
        fake_client = MagicMock()
        fake_response = MagicMock(status_code=200)
        fake_client.patch.return_value = fake_response

        ok = _send_callback_with_retry(
            "https://api.example.com/callback",
            {"recordId": 1},
            record_id=1,
            status_or_label="NORMAL",
            http_client=fake_client,
        )

        self.assertTrue(ok)
        fake_client.patch.assert_called_once()
        fake_client.close.assert_not_called()

    async def test_health_check_exposes_rabbitmq_status(self):
        fake_snapshot = (object(), ["HR_mean", "PPG_AC"], True, "v6_stacking.pkl", "v6.0.0")
        with (
            patch.object(
                prediction_router.prediction_service,
                "get_state_snapshot",
                return_value=fake_snapshot,
            ),
            patch.object(consumer_module.settings, "RABBITMQ_URL", "amqp://broker:5672/"),
            patch.object(prediction_router.consumer, "_is_running", True),
            patch.object(
                prediction_router.consumer,
                "connection",
                MagicMock(is_closed=False),
            ),
        ):
            res = await prediction_router.health_check()

        self.assertEqual(res.status, "ok")
        self.assertEqual(res.model_version, "v6.0.0")
        self.assertEqual(res.feature_count, 2)
        self.assertTrue(res.rabbitmq_connected)

    async def test_consumer_stop_closes_shared_http_client(self):
        c = RabbitMQConsumer()
        fake_http = MagicMock(is_closed=False)
        c._http_client = fake_http
        await c.stop()
        fake_http.close.assert_called_once()
        self.assertIsNone(c._http_client)

    def test_consumer_syncs_callback_label_with_temporal_rule_and_survives_partial_noise(self):
        import json

        import numpy as np

        rng = np.random.default_rng(11)
        fs = 100.0
        t = np.arange(int(72.0 * fs)) / fs
        rr = np.clip(rng.normal(60.0 / 72.0, 0.015, size=120), 0.5, 1.5)
        phase = np.interp(t, np.concatenate([[0.0], np.cumsum(rr)]), np.arange(len(rr) + 1))
        ppg = 100000.0 + 1200.0 * (np.sin(2 * np.pi * phase) + 0.25 * np.sin(4 * np.pi * phase))
        # Make last 20s severe noise so whole-recording SQI fails while first 3 windows pass
        ppg[int(52.0 * fs) :] = 100000.0 + rng.normal(0.0, 25000.0, size=int(20.0 * fs))
        csv_bytes = (
            "Time(ms),IR\n"
            + "\n".join(f"{ti:.1f},{vi:.2f}" for ti, vi in zip(t * 1000.0, ppg, strict=True))
            + "\n"
        ).encode("utf-8")

        # Paroxysmal AF: first 2 windows >= 0.90 (alert=True), third window 0.10 -> mean ~0.64 (< 0.70)
        outputs = iter(
            [
                (0.92, {"ExtraTrees": 0.91, "RandomForest": 0.92, "XGBoost": 0.93}),
                (0.91, {"ExtraTrees": 0.90, "RandomForest": 0.91, "XGBoost": 0.92}),
                (0.10, {"ExtraTrees": 0.09, "RandomForest": 0.10, "XGBoost": 0.11}),
                (0.10, {"ExtraTrees": 0.09, "RandomForest": 0.10, "XGBoost": 0.11}),
                (0.10, {"ExtraTrees": 0.09, "RandomForest": 0.10, "XGBoost": 0.11}),
            ]
        )

        captured_payloads = []

        def fake_send(url, payload, record_id, status_or_label, http_client=None):
            captured_payloads.append((url, payload, status_or_label))
            return True

        c = RabbitMQConsumer()
        fake_snapshot = (object(), ["HR_mean", "PPG_AC"], True, "v6_stacking.pkl", "v6.0.0")
        with (
            patch.object(
                consumer_module.s3_client, "download_file_as_bytes", return_value=csv_bytes
            ),
            patch.object(
                consumer_module.prediction_service,
                "get_state_snapshot",
                return_value=fake_snapshot,
            ),
            patch.object(
                consumer_module.prediction_service,
                "predict_with_base_probabilities",
                side_effect=lambda _f: next(outputs),
            ),
            patch.object(consumer_module, "_send_callback_with_retry", side_effect=fake_send),
            patch.object(
                consumer_module.settings,
                "CORE_CALLBACK_URL",
                "https://core.example.com/api/health-records/ai-callback",
            ),
        ):
            c._process_record_sync(42, "records/partial.csv", 7)

        self.assertEqual(len(captured_payloads), 1)
        url, payload, status_or_label = captured_payloads[0]
        self.assertNotIn("/fail", url)
        self.assertTrue(payload["afAlert"])
        # Even though meanProbability < 0.70, afAlert=True promotes label to AFIB consistently
        self.assertEqual(payload["predictionLabel"], "AFIB")
        self.assertEqual(status_or_label, "AFIB")
        hrv = json.loads(payload["hrvFeaturesJson"])
        self.assertEqual(hrv["displayFeaturesSource"], "best_accepted_window")
        self.assertGreaterEqual(hrv["windowAnalysis"]["acceptedWindows"], 2)


if __name__ == "__main__":
    unittest.main()
