"""RabbitMQ consumer phải tự thử lại khi broker chưa sẵn sàng lúc khởi động, và dừng sạch khi tắt."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services import consumer as consumer_module
from app.services.consumer import RabbitMQConsumer


def _fake_connection():
    connection = MagicMock()
    connection.is_closed = False
    connection.close = AsyncMock()
    channel = MagicMock()
    channel.set_qos = AsyncMock()
    queue = MagicMock()
    queue.consume = AsyncMock()
    channel.declare_queue = AsyncMock(return_value=queue)
    connection.channel = AsyncMock(return_value=channel)
    return connection, queue


class ConsumerStartupRetryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patchers = [
            patch.object(consumer_module.settings, "RABBITMQ_URL", "amqp://user:pw@broker:5672/"),
            patch.object(consumer_module, "STARTUP_RETRY_BASE_DELAY", 0.0),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_start_does_not_block_and_retries_until_connected(self):
        connection, queue = _fake_connection()
        connect = AsyncMock(
            side_effect=[ConnectionError("refused"), ConnectionError("refused"), connection]
        )
        consumer = RabbitMQConsumer()
        with patch.object(consumer_module.aio_pika, "connect_robust", connect):
            await consumer.start()
            self.assertIsNotNone(consumer._connect_task)
            await asyncio.wait_for(consumer._connect_task, timeout=2)

        self.assertEqual(connect.await_count, 3)
        queue.consume.assert_awaited_once()
        self.assertTrue(consumer._is_running)
        await consumer.stop()
        connection.close.assert_awaited_once()
        self.assertIsNone(consumer.connection)

    async def test_failed_channel_setup_closes_connection_before_retrying(self):
        broken, _ = _fake_connection()
        broken.channel = AsyncMock(side_effect=RuntimeError("channel setup failed"))
        healthy, queue = _fake_connection()
        connect = AsyncMock(side_effect=[broken, healthy])
        consumer = RabbitMQConsumer()
        with patch.object(consumer_module.aio_pika, "connect_robust", connect):
            await consumer.start()
            await asyncio.wait_for(consumer._connect_task, timeout=2)

        broken.close.assert_awaited_once()
        queue.consume.assert_awaited_once()
        await consumer.stop()

    async def test_stop_cancels_pending_retries(self):
        connect = AsyncMock(side_effect=ConnectionError("refused"))
        consumer = RabbitMQConsumer()
        with patch.object(consumer_module.aio_pika, "connect_robust", connect):
            await consumer.start()
            task = consumer._connect_task
            while connect.await_count < 2:
                await asyncio.sleep(0)
            await asyncio.wait_for(consumer.stop(), timeout=2)

        self.assertTrue(task.cancelled())
        self.assertIsNone(consumer._connect_task)
        self.assertFalse(consumer._is_running)

    async def test_start_is_noop_without_broker_url(self):
        consumer = RabbitMQConsumer()
        connect = AsyncMock()
        with (
            patch.object(consumer_module.settings, "RABBITMQ_URL", ""),
            patch.object(consumer_module.aio_pika, "connect_robust", connect),
        ):
            await consumer.start()

        self.assertIsNone(consumer._connect_task)
        connect.assert_not_awaited()
        await consumer.stop()


if __name__ == "__main__":
    unittest.main()
