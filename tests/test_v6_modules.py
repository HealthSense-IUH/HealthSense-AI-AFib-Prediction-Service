"""Unit tests for modular app/services/v6 components and S3 bounded download."""

import unittest
from unittest.mock import MagicMock

import numpy as np

from app.services.s3_client import S3Client
from app.services.v6.csv_loader import load_ppg_csv_bytes
from app.services.v6.display_metrics import build_chart_waveform, hr_range, stress_score
from app.services.v6.signal_processing import bandpass_filter, prepare_recording
from app.services.v6.temporal_rule import classify_afib_label


class V6ModulesUnitTests(unittest.TestCase):
    def test_csv_loader_handles_utf8_bom_whitespace_headers_and_device_metrics(self):
        raw = "\ufeff Time(ms) , IR , Bpm , SpO2 \n0,1000,0,0\n10,1010,72,98\n20,1020,74,99\n30,1030,73,98\n40,1040,75,97\n50,1050,71,98\n".encode()
        parsed = load_ppg_csv_bytes(raw)
        self.assertEqual(len(parsed.time_values), 6)
        self.assertEqual(parsed.device_metrics["deviceBpm"], 73.0)
        self.assertEqual(parsed.device_metrics["deviceSpO2"], 98.0)

    def test_csv_loader_rejects_empty_or_missing_columns(self):
        with self.assertRaises(ValueError):
            load_ppg_csv_bytes(b"   ")
        with self.assertRaises(ValueError):
            load_ppg_csv_bytes(b"a,b\n1,2\n")

    def test_bandpass_filter_rejects_low_fs_and_too_short_signal(self):
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(100), fs=12.0)
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(10), fs=100.0)

    def test_prepare_recording_uses_robust_median_fs_against_timestamp_glitches(self):
        t_ms = np.arange(7200, dtype=float) * 10.0  # 100 Hz
        t_ms[5] = np.nan
        t_ms[12] = t_ms[11]  # duplicate timestamp (dt = 0)
        t_ms[25] = 9999.0  # outlier timestamp spike in first 100 samples
        ppg = np.sin(2 * np.pi * 1.2 * np.arange(7200) / 100.0)
        trimmed_t, trimmed_ppg, fs = prepare_recording(t_ms, ppg)
        self.assertAlmostEqual(fs, 100.0, places=3)
        self.assertGreater(len(trimmed_ppg), 6900)
        self.assertTrue(np.isfinite(trimmed_t).all())

    def test_classify_afib_label_thresholds_and_temporal_rule_sync(self):
        # Legacy mode (af_alert=None)
        self.assertEqual(classify_afib_label(0.0), "NORMAL")
        self.assertEqual(classify_afib_label(0.2999), "NORMAL")
        self.assertEqual(classify_afib_label(0.30), "UNCERTAIN")
        self.assertEqual(classify_afib_label(0.50), "AFIB_SUSPECTED")
        self.assertEqual(classify_afib_label(0.70), "AFIB")

        # Global Rule V2 triggered (e.g. paroxysmal 2-window burst with lower 5-window mean)
        self.assertEqual(classify_afib_label(0.44, af_alert=True), "AFIB")
        self.assertEqual(classify_afib_label(0.92, af_alert=True), "AFIB")

        # Global Rule V2 NOT triggered (e.g. high disagreement sigma > 0.05) -> cap at AFIB_SUSPECTED
        self.assertEqual(classify_afib_label(0.78, af_alert=False), "AFIB_SUSPECTED")
        self.assertEqual(classify_afib_label(0.15, af_alert=False), "NORMAL")

    def test_display_metrics_and_chart_waveform_handle_nan_and_low_fs(self):
        t = np.arange(1000) / 100.0
        ppg = 100000.0 + 500.0 * np.sin(2 * np.pi * 1.2 * t)
        ppg[50] = np.nan
        ppg[51] = np.inf
        waveform = build_chart_waveform(ppg, fs=100.0, target_points=300)
        self.assertEqual(len(waveform), 300)
        self.assertTrue(np.isfinite(waveform).all())
        self.assertGreaterEqual(min(waveform), 0.0)
        self.assertLessEqual(max(waveform), 100.0)

        # Low sampling rate (e.g. 8 Hz) must not crash butter bandpass
        low_fs_wave = build_chart_waveform(ppg[:200], fs=8.0, target_points=100)
        self.assertEqual(len(low_fs_wave), 100)
        self.assertTrue(np.isfinite(low_fs_wave).all())

        nn = np.array([800.0, 820.0, 790.0, 810.0, 830.0, 805.0, 795.0, 815.0, 825.0, 800.0])
        self.assertIn("hrMin", hr_range(nn))
        self.assertIn("stressScore", stress_score(nn))

    def test_s3_client_rejects_oversized_object(self):
        client = S3Client.__new__(S3Client)
        client.bucket = "test-bucket"
        body = MagicMock()
        body.read.return_value = b"x" * 200
        mock_boto = MagicMock()
        mock_boto.get_object.return_value = {"ContentLength": 500, "Body": body}
        client.client = mock_boto

        with self.assertRaises(ValueError):
            client.download_file_as_bytes("records/big.csv", max_bytes=100)
        body.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
