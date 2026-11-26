"""Router cho API dự đoán rung tâm nhĩ (AFib)."""

import asyncio
import io

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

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
from app.services.windowing import analyse_recording

router = APIRouter(prefix="/api", tags=["Prediction"])

# Router riêng cho quản lý model.
#
# FastAPI CỘNG DỒN tag của route vào tag của router chứ không ghi đè. Trước đây
# hai route /models và /models/active nằm chung `router` (tag "Prediction") rồi
# tự khai thêm tags=["Model Management"], nên chúng mang CẢ HAI tag và Swagger
# vẽ chúng ở cả hai mục — nhìn như service có endpoint trùng lặp. Tách thành
# router riêng là cách duy nhất cho mỗi route đúng một tag.
models_router = APIRouter(prefix="/api", tags=["Model Management"])


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Kiểm tra trạng thái hoạt động của AI AFib Prediction Service và model hiện tại."""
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


@models_router.get("/models", response_model=ModelListResponse)
async def list_models():
    """Liệt kê danh sách tất cả các mô hình có sẵn trong thư mục app/models."""
    models = prediction_service.list_available_models()
    return ModelListResponse(
        active_model=prediction_service.active_model_file,
        available_models=models,
    )


@models_router.post("/models/active", response_model=HealthCheckResponse)
async def switch_model(request: SelectModelRequest):
    """Chuyển đổi nóng mô hình AI đang chạy mà không cần restart server."""
    success = prediction_service.load_model(request.model_file)
    if not success:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể nạp mô hình '{request.model_file}'. Vui lòng kiểm tra file tồn tại trong thư mục app/models.",
        )
    return await health_check()


def _predict_rr_sync(request: SensorDataRequest) -> PredictionResponse:
    # Lọc sinh lý + SQI nằm trong extract_hrv_features (pipeline v4)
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
    df = pd.read_csv(io.BytesIO(content))

    # Hỗ trợ cả Time(ms) và time, IR hoặc ppg
    time_col = "Time(ms)" if "Time(ms)" in df.columns else "time"
    ppg_col = "IR" if "IR" in df.columns else "ppg"

    if time_col not in df.columns or ppg_col not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"File CSV phải có cột thời gian và tín hiệu (VD: '{time_col}' và '{ppg_col}')",
        )

    # Đổi đơn vị thời gian, ước lượng fs và bỏ 2 giây đầu, giống hệt consumer RabbitMQ
    time_ms_array, ppg_array, fs = prepare_recording(
        df[time_col].to_numpy(dtype=float), df[ppg_col].to_numpy(dtype=float)
    )

    # Đặc trưng của cả bản ghi (hiển thị) + dự đoán theo cửa sổ 30 s / bước 10 s
    features = extract_features_from_csv_data(time_ms_array, ppg_array, fs=fs)
    analysis = analyse_recording(time_ms_array, ppg_array, fs, prediction_service)
    _, _, _, _, model_version = prediction_service.get_state_snapshot()

    return PredictionResponse(
        prediction="AFib_Probability",
        confidence=round(analysis["meanProbability"], 4),
        features=HRVFeatures(**features),
        model_version=model_version,
        window_analysis=analysis,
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
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên file định dạng CSV.")

    try:
        content = await file.read()
        return await asyncio.to_thread(_predict_csv_sync, content)
    except HTTPException:
        raise
    except PoorSignalQualityError as pe:
        raise HTTPException(status_code=422, detail=str(pe)) from pe
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý dữ liệu: {str(e)}") from e
