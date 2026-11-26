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


if __name__ == "__main__":
    unittest.main()
