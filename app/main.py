"""HealthSense AI AFib Prediction Service - FastAPI Application.

Microservice chuyên phục vụ ML inference cho dự án HealthSense.
Nhận dữ liệu cảm biến PPG, trích xuất 14 đặc trưng V6 (13 HRV + PPG_AC),
và trả về xác suất rung nhĩ (AFib) kèm quy tắc bền vững thời gian Global Rule V2.
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import prediction
from app.services.consumer import consumer

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Khởi động RabbitMQ consumer
    await consumer.start()
    yield
    # Shutdown: Đóng kết nối RabbitMQ và HTTP pool
    await consumer.stop()


app = FastAPI(
    title="HealthSense AI AFib Prediction Service",
    description=(
        "PPG-based suspected-AF screening using V6C stacking "
        "(ExtraTrees, RandomForest, XGBoost and a scaled logistic meta model). "
        "The model uses 14 features including PPG autocorrelation."
    ),
    version="0.4.0-v6-model",
    lifespan=lifespan,
)

# CORS đúng chuẩn: không bật allow_credentials=True khi origin là wildcard "*"
cors_origins = settings.cors_origins_list
allow_credentials = "*" not in cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    """Gắn X-Request-ID và ghi thời gian xử lý từng HTTP request để theo dõi độ trễ."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    response.headers["X-Request-ID"] = request_id
    if request.url.path not in ("/api/health", "/api/ready"):
        logger.info(
            "[%s] %s %s -> %d (%.1f ms)",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
    return response


# Đăng ký Router
app.include_router(prediction.router)
app.include_router(prediction.models_router)


@app.get("/", tags=["Root"])
async def root():
    """Trang chủ API."""
    return {
        "service": "HealthSense AI AFib Prediction Service",
        "version": "0.4.0-v6-model",
        "docs": "/docs",
    }
