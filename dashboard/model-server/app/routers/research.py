"""Research artifact and robustness metrics endpoints."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from app.dependencies import ServiceContainer, get_container
from app.schemas.common import ALLOWED_MODEL_IDS
from app.schemas.research import ResearchGenericResponse, ResearchOverviewResponse
from app.utils.security import verify_api_key

router = APIRouter(prefix="/research", tags=["Research Data"], dependencies=[Depends(verify_api_key)])


@router.get("/overview", response_model=ResearchOverviewResponse, summary="Research project overview")
def research_overview(container: ServiceContainer = Depends(get_container)):
    return container.research.get_overview()


@router.get("/clean-results", response_model=ResearchGenericResponse, summary="Clean development-set validation metrics")
def research_clean_results(container: ServiceContainer = Depends(get_container)):
    return container.research.get_clean_results()


@router.get("/robustness", response_model=ResearchGenericResponse, summary="Noise robustness benchmark & degradation metrics")
def research_robustness(
    model_id: Optional[str] = Query(default=None),
    noise_type: Optional[str] = Query(default=None),
    container: ServiceContainer = Depends(get_container),
):
    if model_id is not None and model_id not in ALLOWED_MODEL_IDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid model_id '{model_id}'. Allowed: {ALLOWED_MODEL_IDS}",
        )
    if noise_type is not None and noise_type not in {"clean", "typo", "transliteration"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid noise_type. Allowed: clean, typo, transliteration",
        )
    return container.research.get_robustness_results(model_id_filter=model_id, noise_type_filter=noise_type)


@router.get("/per-class-metrics", response_model=ResearchGenericResponse, summary="Per-class precision, recall, F1, and support")
def research_per_class(container: ServiceContainer = Depends(get_container)):
    return container.research.get_per_class_metrics()


@router.get("/confusion-matrices", response_model=ResearchGenericResponse, summary="Validation confusion matrices")
def research_confusion_matrices(container: ServiceContainer = Depends(get_container)):
    return container.research.get_confusion_matrices()


@router.get("/confusion-matrices/{model_id}/image", summary="Serve verified confusion matrix PNG artifact")
def research_confusion_matrix_image(model_id: str, container: ServiceContainer = Depends(get_container)):
    if model_id not in ALLOWED_MODEL_IDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid model_id '{model_id}'.",
        )
    img_path = container.research.get_confusion_matrix_image_path(model_id)
    if img_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Confusion matrix image artifact for '{model_id}' is not available in results/validation/.",
        )
    return FileResponse(path=str(img_path), media_type="image/png", filename=img_path.name)


@router.get("/hyperparameters", response_model=ResearchGenericResponse, summary="Model configurations, truncation stats, and epoch history")
def research_hyperparameters(container: ServiceContainer = Depends(get_container)):
    return container.research.get_hyperparameters()


@router.get("/tuning", response_model=ResearchGenericResponse, summary="Hyperparameter tuning results and missing-artifact provenance")
def research_tuning(container: ServiceContainer = Depends(get_container)):
    return container.research.get_tuning_results()


@router.get("/limitations", response_model=ResearchGenericResponse, summary="Explicit research limitations and methodological caveats")
def research_limitations(container: ServiceContainer = Depends(get_container)):
    return container.research.get_limitations()
