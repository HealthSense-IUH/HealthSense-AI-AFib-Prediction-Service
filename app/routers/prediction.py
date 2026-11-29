"""Router cho API dự đoán rung tâm nhĩ (AFib) và quản lý mô hình V6."""

import asyncio
import hmac

from fastapi import APIRouter, File, Header, HTTPException, UploadFile

from app.config import settings
from app.schemas.health_data import (
    HealthCheckResponse,
    HRVFeatures,
    ModelListResponse,
    PredictionResponse,
    SelectModelRequest,
    SensorDataRequest,
)
from app.services.consumer import consumer
from app.services.feature_engineering import (
    PoorSignalQualityError,
    extract_features_from_csv_data,
    extract_hrv_features,
)
from app.services.prediction import prediction_service
from app.services.recording import prepare_recording
from app.services.v6.csv_loader import load_ppg_csv_bytes
from app.services.v6.temporal_rule import classify_afib_label
from app.services.windowing import analyse_recording_with_features

router = APIRouter(prefix="/api", tags=["Prediction"])

# Router riêng cho quản lý model để Swagger không hiện trùng tag.
models_router = APIRouter(prefix="/api", tags=["Model Management"])


def _verify_model_switch_auth(admin_key: str | None) -> None:
    """Bảo vệ endpoint đổi nóng model: chỉ cho phép khi khớp X-AI-Admin-Key (hoặc dev flag)."""
    configured_key = (settings.AI_ADMIN_API_KEY or settings.AI_CALLBACK_SECRET or "").strip()
    if configured_key:
        provided = (admin_key or "").strip()
        if not provided or not hmac.compare_digest(provided, configured_key):
            raise HTTPException(
                status_code=403,
                detail="Thiếu hoặc sai header X-AI-Admin-Key để đổi mô hình.",
            )
        return
    if not settings.ALLOW_UNAUTHENTICATED_MODEL_SWITCH:
        raise HTTPException(
            status_code=403,
            detail="Đổi nóng mô hình đang bị khóa (chưa cấu hình AI_ADMIN_API_KEY).",
        )


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Liveness/Health check: kiểm tra model AI đang nạp và trạng thái RabbitMQ consumer."""
    _, expected_features, is_loaded, active_model_file, model_version = (
        prediction_service.get_state_snapshot()
    )
    if not is_loaded:
        raise HTTPException(status_code=503, detail="Configured AI model is not loaded.")
    rabbitmq_status = consumer.is_connected if consumer.is_rabbitmq_configured else None
    return HealthCheckResponse(
        status="ok",
        model_loaded=is_loaded,
        model_version=model_version,
        active_model_file=active_model_file,
        feature_count=len(expected_features),
        rabbitmq_connected=rabbitmq_status,
    )


@router.get("/ready", response_model=HealthCheckResponse)
async def readiness_check():
    """Readiness probe: trả 503 nếu model chưa nạp hoặc RabbitMQ đã cấu hình nhưng mất kết nối."""
    res = await health_check()
    if consumer.is_rabbitmq_configured and not consumer.is_connected:
        raise HTTPException(status_code=503, detail="RabbitMQ consumer is not connected yet.")
    return res


@models_router.get("/models", response_model=ModelListResponse)
async def list_models():
    """Liệt kê danh sách tất cả các mô hình có sẵn trong thư mục app/models."""
    models = prediction_service.list_available_models()
    return ModelListResponse(
        active_model=prediction_service.active_model_file,
        available_models=models,
    )


@models_router.post("/models/active", response_model=HealthCheckResponse)
async def switch_model(
    request: SelectModelRequest,
    x_ai_admin_key: str | None = Header(default=None, alias="X-AI-Admin-Key"),
):
    """Chuyển đổi nóng mô hình AI đang chạy (được bảo vệ bởi X-AI-Admin-Key)."""
    _verify_model_switch_auth(x_ai_admin_key)
    success = await asyncio.to_thread(prediction_service.load_model, request.model_file)
    if not success:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể nạp mô hình '{request.model_file}'. Vui lòng kiểm tra file tồn tại trong thư mục app/models.",
        )
    return await health_check()


def _predict_rr_sync(request: SensorDataRequest) -> PredictionResponse:
    # Lọc sinh lý + SQI nằm trong extract_hrv_features
    features = extract_hrv_features(request.rr_intervals)
    if request.ppg_ac is not None:
        features["PPG_AC"] = request.ppg_ac
    prediction_label, confidence = prediction_service.predict(features)
    _, _, _, _, model_version = prediction_service.get_state_snapshot()
    return PredictionResponse(
        prediction=prediction_label,
        confidence=round(confidence, 4),
        features=HRVFeatures(**features),
        model_version=model_version,
    )


def _predict_csv_sync(content: bytes) -> PredictionResponse:
    parsed = load_ppg_csv_bytes(content)

    # Đổi đơn vị thời gian, ước lượng fs và bỏ 2 giây đầu, giống hệt consumer RabbitMQ
    time_ms_array, ppg_array, fs = prepare_recording(parsed.time_values, parsed.ppg_values)

    # Dự đoán theo cửa sổ 30 s / bước 10 s trước để 1 đoạn rung tay cục bộ không làm rớt oan bản ghi
    analysis, best_window_features = analyse_recording_with_features(
        time_ms_array, ppg_array, fs, prediction_service
    )
    try:
        features = extract_features_from_csv_data(time_ms_array, ppg_array, fs=fs)
    except PoorSignalQualityError:
        features = dict(best_window_features)

    _, _, _, _, model_version = prediction_service.get_state_snapshot()
    afib_probability = round(analysis["meanProbability"], 4)
    rule_alert = bool(analysis["alert"]) if analysis.get("temporalRuleAvailable") else None
    risk_label = classify_afib_label(afib_probability, af_alert=rule_alert)

    return PredictionResponse(
        prediction="AFib_Probability",
        confidence=afib_probability,
        features=HRVFeatures(**features),
        model_version=model_version,
        window_analysis=analysis,
        af_alert=bool(analysis["alert"]),
        risk_label=risk_label,
        xai_explanation=analysis.get("xaiExplanation"),
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: SensorDataRequest):
    if request.is_workout_active:
        return PredictionResponse(
            prediction="MUTED_DURING_WORKOUT",
            confidence=0.0,
            features=HRVFeatures(),
            model_version="muted",
        )

    if len(request.rr_intervals) < 10:
        raise HTTPException(
            status_code=400,
            detail=f"Dữ liệu quá ngắn ({len(request.rr_intervals)} nhịp). Cần tối thiểu 10 nhịp tim để phân tích.",
        )

    try:
        return await asyncio.to_thread(_predict_rr_sync, request)
    except HTTPException:
        raise
    except PoorSignalQualityError as pe:
        raise HTTPException(status_code=422, detail=str(pe)) from pe
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve)) from ve
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi xử lý dữ liệu: {str(e)}",
        ) from e


@router.post("/predict-csv", response_model=PredictionResponse)
async def predict_from_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên file định dạng CSV.")

    try:
        max_bytes = settings.MAX_CSV_BYTES
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File CSV vượt quá giới hạn tối đa ({max_bytes // (1024 * 1024)} MB).",
            )
        return await asyncio.to_thread(_predict_csv_sync, content)
    except HTTPException:
        raise
    except PoorSignalQualityError as pe:
        raise HTTPException(status_code=422, detail=str(pe)) from pe
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý dữ liệu: {str(e)}") from e
