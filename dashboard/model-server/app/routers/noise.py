"""Noise generation endpoint wrapping src/noise/engine.py."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.dependencies import ServiceContainer, get_container
from app.schemas.noise import NoiseGenerateRequest, NoiseGenerateResponse
from app.services.noise_service import NoiseEngineUnavailableError
from app.utils.security import verify_api_key

router = APIRouter(prefix="/noise", tags=["Noise Generation"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/generate",
    response_model=NoiseGenerateResponse,
    summary="Generate controlled linguistic noise using research NoiseEngine",
)
def generate_noise(
    payload: NoiseGenerateRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    try:
        generated = container.noise.generate_noisy_text(
            text=payload.text,
            noise_type=payload.noise_type.value,
            severity=payload.severity,
            seed=payload.seed,
        )
        return NoiseGenerateResponse(
            request_id=getattr(request.state, "request_id", "unknown"),
            **generated,
        )
    except NoiseEngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
