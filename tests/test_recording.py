"""Bỏ 2 giây đầu và ước lượng fs (app/services/recording.py), dùng chung cho consumer và endpoint."""

import io
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from app.services.hrv_v4 import PoorSignalQualityError
from app.services.recording import TARGET_FS, WARMUP_MS, prepare_recording, resample_to_target_fs
from app.services.v6.signal_processing import bandpass_filter, beats_to_nn, detect_beats
from app.services.windowing import window_slices

FS = 100.0
SECONDS = 72.0  # thời lượng đo của ứng dụng di động


def device_csv(seconds: float = SECONDS, fs: float = FS) -> bytes:
    t_ms = np.arange(int(seconds * fs)) * 1000.0 / fs
    ppg = np.sin(2 * np.pi * 1.2 * t_ms / 1000.0)
    frame = pd.DataFrame({"Time(ms)": t_ms, "IR": ppg})
    return frame.to_csv(index=False).encode()


class PrepareRecordingTest(unittest.TestCase):
    def test_72_s_recording_gives_70_s_and_five_windows(self):
        t_ms = np.arange(int(SECONDS * FS)) * 1000.0 / FS
        time_ms, ppg, fs = prepare_recording(t_ms, np.zeros_like(t_ms))
        self.assertAlmostEqual(fs, FS)
        self.assertEqual(time_ms[0], WARMUP_MS)
        self.assertEqual(len(ppg), int((SECONDS - 2) * FS))
        self.assertEqual(len(window_slices(len(ppg), fs)), 5)

    def test_time_in_seconds_is_converted_to_ms(self):
        t_s = np.arange(int(10 * FS)) / FS
        time_ms, _, fs = prepare_recording(t_s, np.zeros_like(t_s))
        self.assertAlmostEqual(fs, FS)
        self.assertEqual(time_ms[0], WARMUP_MS)

    def test_broken_time_column_falls_back_to_sample_count(self):
        n = 1000
        time_ms, ppg, fs = prepare_recording(np.zeros(n), np.arange(n, dtype=float))
        self.assertEqual(fs, 125.0)  # không ước lượng được fs
        self.assertEqual(len(ppg), n - 250)  # bỏ 2 s x 125 Hz mẫu
        self.assertEqual(ppg[0], 250.0)

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_recording(np.arange(10.0), np.arange(9.0))

    def test_multi_adapter_uniform_rates_resample_to_100hz_preserving_hr(self):
        """Các adapter khác tần số (25/50/64/125/135/250 Hz) đều chuẩn hóa về 100 Hz và giữ đúng nhịp tim."""
        expected_bpm = 72.0  # 1.2 Hz
        for fs_in in (25.0, 50.0, 64.0, 125.0, 135.0, 250.0):
            with self.subTest(fs_in=fs_in):
                t_ms = np.arange(int(SECONDS * fs_in), dtype=float) * (1000.0 / fs_in)
                # Mô phỏng tín hiệu cảm biến MAX30102 có DC offset lớn (100,000) + sóng mạch 1.2 Hz
                ppg = 100000.0 + 500.0 * np.sin(2.0 * np.pi * (expected_bpm / 60.0) * t_ms / 1000.0)
                out_t, out_ppg, out_fs = prepare_recording(t_ms, ppg)

                self.assertAlmostEqual(out_fs, TARGET_FS, places=3)
                self.assertEqual(len(window_slices(len(out_ppg), out_fs)), 5)
                self.assertAlmostEqual(float(np.mean(out_ppg)), 100000.0, delta=50.0)
                self.assertTrue(np.isfinite(out_t).all())
                self.assertTrue(np.isfinite(out_ppg).all())

                filtered = bandpass_filter(out_ppg, out_fs)
                beats = detect_beats(filtered, out_fs)
                nn_ms, _ = beats_to_nn(beats)
                measured_bpm = 60000.0 / float(np.mean(nn_ms))
                self.assertAlmostEqual(measured_bpm, expected_bpm, delta=1.0)

    def test_ble_jitter_and_packet_loss_resample_uniformly_via_pchip(self):
        """Timestamp BLE bị jitter + rớt gói + trùng mốc vẫn nội suy mượt về lưới đều 100 Hz."""
        rng = np.random.default_rng(42)
        fs_in = 50.0
        n = int(SECONDS * fs_in)
        base_t = np.arange(n, dtype=float) * (1000.0 / fs_in)
        jitter = rng.uniform(-3.0, 3.0, size=n)
        t_jittered = np.maximum.accumulate(base_t + jitter)
        t_jittered[150] = t_jittered[149]  # duplicate timestamp
        # Mô phỏng rớt 5 gói ở giữa bản ghi
        keep = np.ones(n, dtype=bool)
        keep[600:605] = False
        t_jittered = t_jittered[keep]
        ppg = 80000.0 + 400.0 * np.sin(2.0 * np.pi * 1.2 * t_jittered / 1000.0)

        out_t, out_ppg, out_fs = prepare_recording(t_jittered, ppg)
        self.assertAlmostEqual(out_fs, TARGET_FS, places=3)
        dt = np.diff(out_t)
        self.assertAlmostEqual(float(np.median(dt)), 10.0, places=3)
        self.assertLess(float(np.std(dt)), 1e-3)

        filtered = bandpass_filter(out_ppg, out_fs)
        nn_ms, _ = beats_to_nn(detect_beats(filtered, out_fs))
        self.assertAlmostEqual(60000.0 / float(np.mean(nn_ms)), 72.0, delta=1.5)

    def test_low_sampling_rate_adapter_is_rejected(self):
        """Thiết bị tần số quá thấp (<25 Hz, vd 10 Hz) phải bị từ chối rõ ràng."""
        t_ms = np.arange(720, dtype=float) * 100.0  # 10 Hz
        ppg = np.sin(2.0 * np.pi * 1.2 * t_ms / 1000.0)
        with self.assertRaises(ValueError):
            prepare_recording(t_ms, ppg)
        with self.assertRaises(ValueError):
            resample_to_target_fs(t_ms, ppg, fs_in=10.0)


class SameInputForBothEntryPointsTest(unittest.TestCase):
    """Endpoint /api/predict-csv và consumer RabbitMQ phải đưa cùng một tín hiệu vào phân tích."""

    def capture(self):
        captured = {}

        def fake_analyse(time_ms, ppg, fs, predictor):
            captured.update(time_ms=np.asarray(time_ms), ppg=np.asarray(ppg), fs=fs)
            raise PoorSignalQualityError("stop after capture")

        return captured, fake_analyse

    def test_endpoint_and_consumer_trim_identically(self):
        from fastapi.testclient import TestClient

        from app.main import app
        from app.services.consumer import consumer

        content = device_csv()

        endpoint, fake = self.capture()
        with patch("app.routers.prediction.analyse_recording_with_features", side_effect=fake):
            response = TestClient(app).post(
                "/api/predict-csv", files={"file": ("rec.csv", io.BytesIO(content), "text/csv")}
            )
        self.assertEqual(response.status_code, 422)

        queue, fake = self.capture()
        with (
            patch("app.services.consumer.s3_client.download_file_as_bytes", return_value=content),
            patch("app.services.consumer.analyse_recording_with_features", side_effect=fake),
            patch("app.services.consumer.httpx.Client", MagicMock()),
        ):
            consumer._process_record_sync(1, "records/rec.csv", 1)

        for captured in (endpoint, queue):
            self.assertEqual(captured["time_ms"][0], WARMUP_MS)
            self.assertEqual(len(captured["ppg"]), int((SECONDS - 2) * FS))
        np.testing.assert_array_equal(endpoint["ppg"], queue["ppg"])
        self.assertAlmostEqual(endpoint["fs"], queue["fs"])


if __name__ == "__main__":
    unittest.main()
