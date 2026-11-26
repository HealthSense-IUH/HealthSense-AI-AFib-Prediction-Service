"""Docker build smoke check for the configured model and full V6 72s windowing inference."""

import numpy as np

from app.services.feature_engineering import extract_features_from_csv_data
from app.services.prediction import prediction_service
from app.services.recording import prepare_recording
from app.services.windowing import analyse_recording


def main() -> None:
    if not prediction_service.is_model_loaded:
        raise RuntimeError("Configured model failed to load; refuse to publish this image.")
    fs = 100.0
    time_s = np.arange(72 * int(fs), dtype=float) / fs
    signal = 100000.0 + 1200.0 * (
        np.sin(2 * np.pi * 1.2 * time_s) + 0.2 * np.sin(2 * np.pi * 2.4 * time_s)
    )

    # 1. Single 30s window smoke check
    features = extract_features_from_csv_data(
        time_s[: 30 * int(fs)] * 1000.0, signal[: 30 * int(fs)], fs
    )
    label, probability = prediction_service.predict(features)
    if label != "AFib_Probability" or not 0 <= probability <= 1:
        raise RuntimeError("Configured model failed the single-window inference smoke check.")

    # 2. Full 72s recording (2s trim -> 70s -> 5 sliding windows + Global Rule V2) smoke check
    trimmed_t, trimmed_ppg, estimated_fs = prepare_recording(time_s * 1000.0, signal)
    analysis = analyse_recording(trimmed_t, trimmed_ppg, estimated_fs, prediction_service)
    if analysis["acceptedWindows"] != 5 or not 0 <= analysis["meanProbability"] <= 1:
        raise RuntimeError("Configured model failed the 72s windowing smoke check.")

    print(
        f"Model smoke check passed: {prediction_service.active_model_file}, "
        f"{prediction_service.model_version}, {len(prediction_service.expected_features)} features, "
        f"{analysis['acceptedWindows']}/5 windows, temporal_rule={analysis['temporalRuleAvailable']}."
    )


if __name__ == "__main__":
    main()
