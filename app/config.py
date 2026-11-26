"""Cấu hình ứng dụng HealthSense AI AFib Prediction Service."""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App Config
    APP_NAME: str = "HealthSense AI AFib Prediction Service"
    DEBUG: bool = False

    # CORS & Admin Security
    CORS_ALLOWED_ORIGINS: str = "*"
    AI_ADMIN_API_KEY: str = ""
    ALLOW_UNAUTHENTICATED_MODEL_SWITCH: bool = False

    # Giới hạn dung lượng file CSV (HTTP upload & S3 download) chống OOM — mặc định 25 MB
    MAX_CSV_BYTES: int = 25 * 1024 * 1024

    # RabbitMQ Config
    RABBITMQ_URL: str = ""
    RABBITMQ_QUEUE: str = "health.record.processing.queue"
    AI_MAX_WORKERS: int = 2

    # AWS S3 / MinIO Config (Không hardcode credentials trên mã nguồn để đảm bảo bảo mật tuyệt đối)
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_S3_BUCKET: str = ""
    AWS_S3_REGION: str = "us-east-1"
    AWS_S3_ENDPOINT_URL: str = ""

    # V6C stacking bundle and matching JSON card, downloaded before Docker build.
    MODEL_FILE: str = "v6_stacking.pkl"

    # Core Service Webhook URL & Secret
    CORE_CALLBACK_URL: str = ""
    AI_CALLBACK_SECRET: str = ""

    @field_validator("AI_MAX_WORKERS", mode="before")
    @classmethod
    def _coerce_workers(cls, value):
        if value is None or str(value).strip() == "":
            return 2
        return max(1, int(value))

    @field_validator("MAX_CSV_BYTES", mode="before")
    @classmethod
    def _coerce_max_csv_bytes(cls, value):
        if value is None or str(value).strip() == "":
            return 25 * 1024 * 1024
        return max(1024, int(value))

    @property
    def cors_origins_list(self) -> list[str]:
        raw = (self.CORS_ALLOWED_ORIGINS or "*").strip()
        origins = [item.strip() for item in raw.split(",") if item.strip()]
        return origins or ["*"]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
