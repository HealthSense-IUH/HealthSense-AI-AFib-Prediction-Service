"""Re-export `ppg_autocorrelation` từ `app.services.v6.ppg_features` (giữ tương thích import cũ)."""

from app.services.v6.ppg_features import ppg_autocorrelation

__all__ = ["ppg_autocorrelation"]
