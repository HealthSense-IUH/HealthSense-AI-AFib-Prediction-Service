"""Unit tests for V6 Explainable AI (Ensemble TreeSHAP & Exact Tree Path Attribution)."""

import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.services.v6.constants import V6_FEATURE_NAMES
from app.services.v6.explainability import (
    _forest_tree_path_contribs,
    explain_prediction,
)


def _synthetic_dataset(n: int = 160, seed: int = 7) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = list(V6_FEATURE_NAMES)
    x = rng.normal(0.0, 1.0, size=(n, len(features)))
    df = pd.DataFrame(x, columns=features)
    # Làm cho PPG_AC thấp và RMSSD cao là 2 đặc trưng phân tách mạnh AFib vs Normal
    y = ((df["RMSSD"] - df["PPG_AC"]) > 0.0).astype(int).to_numpy()
    df["RMSSD"] = np.where(y == 1, rng.normal(110.0, 15.0, n), rng.normal(30.0, 6.0, n))
    df["PPG_AC"] = np.where(y == 1, rng.normal(0.15, 0.04, n), rng.normal(0.65, 0.06, n))
    return df, y


class ExplainabilityTests(unittest.TestCase):
    def test_forest_tree_path_contribs_exact_probability_decomposition(self):
        df, y = _synthetic_dataset()
        rf = RandomForestClassifier(n_estimators=25, max_depth=4, random_state=42).fit(df, y)
        sample = df.iloc[0].to_numpy(dtype=float)

        contribs = _forest_tree_path_contribs(rf, sample)
        self.assertIsNotNone(contribs)
        assert contribs is not None

        # Xác suất gốc trung bình tại node root của tất cả các cây
        root_probs = [
            float(est.tree_.value[0, 0, 1]) / float(np.sum(est.tree_.value[0, 0]))
            for est in rf.estimators_
        ]
        expected_p = float(rf.predict_proba(df.iloc[[0]])[0, 1])
        reconstructed_p = float(np.mean(root_probs)) + float(np.sum(contribs))
        self.assertAlmostEqual(reconstructed_p, expected_p, places=6)

    def test_v6_stacking_bundle_xai_highlights_discriminative_features(self):
        df, y = _synthetic_dataset()
        features = list(V6_FEATURE_NAMES)

        et = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", ExtraTreesClassifier(n_estimators=20, max_depth=4, random_state=1)),
            ]
        ).fit(df, y)
        rf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=20, max_depth=4, random_state=2)),
            ]
        ).fit(df, y)
        xgb = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=20, max_depth=3, random_state=3, eval_metric="logloss"
                    ),
                ),
            ]
        ).fit(df, y)

        base_df = pd.DataFrame(
            {
                "ExtraTrees": et.predict_proba(df)[:, 1],
                "RandomForest": rf.predict_proba(df)[:, 1],
                "XGBoost": xgb.predict_proba(df)[:, 1],
            }
        )
        meta = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression()),
            ]
        ).fit(base_df, y)

        bundle = {
            "features": features,
            "base_models": {"ExtraTrees": et, "RandomForest": rf, "XGBoost": xgb},
            "meta": meta,
        }

        afib_idx = int(np.where(y == 1)[0][0])
        sample_dict = {col: float(df.iloc[afib_idx][col]) for col in features}
        base_probs = {
            "ExtraTrees": float(et.predict_proba(df.iloc[[afib_idx]])[0, 1]),
            "RandomForest": float(rf.predict_proba(df.iloc[[afib_idx]])[0, 1]),
            "XGBoost": float(xgb.predict_proba(df.iloc[[afib_idx]])[0, 1]),
        }
        sigma = float(np.std(list(base_probs.values())))

        xai = explain_prediction(
            bundle,
            features,
            sample_dict,
            top_k=5,
            window_index=1,
            window_range_s=(10.0, 40.0),
            p_meta=0.92,
            sigma_dis=sigma,
            base_probabilities=base_probs,
        )
        self.assertIsNotNone(xai)
        assert xai is not None
        self.assertEqual(xai["method"], "ensemble_tree_shap")
        self.assertEqual(xai["windowIndex"], 1)
        self.assertEqual(xai["windowRangeS"], [10.0, 40.0])
        self.assertEqual(len(xai["baseModels"]), 3)
        self.assertGreaterEqual(len(xai["topFactors"]), 2)

        top_names = [item["feature"] for item in xai["topFactors"][:3]]
        self.assertTrue("RMSSD" in top_names or "PPG_AC" in top_names, f"Got {top_names}")
        for item in xai["topFactors"]:
            self.assertIn(item["direction"], ("afib", "normal"))
            if item["contribution"] >= 0:
                self.assertEqual(item["direction"], "afib")
            else:
                self.assertEqual(item["direction"], "normal")


if __name__ == "__main__":
    unittest.main()
