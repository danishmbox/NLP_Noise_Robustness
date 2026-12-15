"""Prediction, multi-model comparison, and clean-vs-noisy comparison endpoints."""

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.dependencies import ServiceContainer, get_container
from app.schemas.common import InferenceStatus
from app.schemas.prediction import (
    CompareRequest,
    CompareResponse,
    PredictRequest,
    StandardPredictionResponse,
    WithNoiseRequest,
    WithNoiseResponse,
)
from app.services.noise_service import NoiseEngineUnavailableError
from app.utils.security import verify_api_key

router = APIRouter(tags=["Prediction"], dependencies=[Depends(verify_api_key)])


def _request_id_from(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


@router.post(
    "/predict",
    response_model=StandardPredictionResponse,
    summary="Single-model sentiment prediction",
)
def predict_single(
    payload: PredictRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    result = container.inference.predict_single(
        model_id=payload.model_id,
        text=payload.text,
        request_id=_request_id_from(request),
    )
    if result.status == InferenceStatus.SUCCESS:
        return result

    http_status = status.HTTP_503_SERVICE_UNAVAILABLE
    if result.status == InferenceStatus.TIMEOUT:
        http_status = status.HTTP_504_GATEWAY_TIMEOUT
    elif result.status == InferenceStatus.INFERENCE_FAILED:
        http_status = status.HTTP_500_INTERNAL_SERVER_ERROR
    return JSONResponse(status_code=http_status, content=result.model_dump())


@router.post(
    "/predict/compare",
    response_model=CompareResponse,
    summary="Multi-model sentiment comparison",
)
def predict_compare(
    payload: CompareRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    return container.inference.compare_models(
        text=payload.text,
        model_ids=payload.model_ids or [],
        request_id=_request_id_from(request),
    )


@router.post(
    "/predict/with-noise",
    response_model=WithNoiseResponse,
    summary="Clean vs noisy text comparison across models",
)
def predict_with_noise(
    payload: WithNoiseRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    try:
        return container.inference.predict_with_noise(
            payload=payload,
            request_id=_request_id_from(request),
        )
    except NoiseEngineUnavailableError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "code": "NOISE_ENGINE_UNAVAILABLE",
                    "message": str(exc),
                    "retryable": False,
                },
                "request_id": _request_id_from(request),
            },
        )
