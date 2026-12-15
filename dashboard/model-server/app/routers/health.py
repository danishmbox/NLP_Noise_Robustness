"""Health, model registry, and model status endpoints."""

from fastapi import APIRouter, Depends

from app.dependencies import ServiceContainer, get_container
from app.utils.security import verify_api_key

router = APIRouter(tags=["Health & Models"])


@router.get("/health", summary="Service health and inference readiness")
def get_health(container: ServiceContainer = Depends(get_container)):
    """
    Returns process health, device availability, registry count, and readiness status
    without downloading or loading any models.
    """
    settings = container.settings
    device_info = container.loader.get_device_info()
    cache_info = container.loader.cache_snapshot()
    entries = container.registry.list_entries()
    configured_count = sum(1 for e in entries if e.is_configured(settings))
    hf_token_present = bool(settings.hf_token and settings.hf_token.strip())
    any_local = any(e.resolved_local_path(settings) is not None for e in entries)

    inference_mode = (
        "local_and_hf_hub"
        if (hf_token_present and any_local)
        else ("hf_hub_private" if hf_token_present else ("local_only" if any_local else "lazy_unauthenticated_hf"))
    )

    readiness = "ready" if (hf_token_present or any_local) else "degraded_missing_credentials_or_local_models"

    return {
        "status": "ok",
        "process_status": "alive",
        "inference_readiness": readiness,
        "service_version": settings.app_version,
        "environment": settings.app_env,
        "device": device_info,
        "model_registry_count": container.registry.count(),
        "configured_models_count": configured_count,
        "configured_inference_mode": inference_mode,
        "noise_engine_available": container.noise.available,
        "lazy_loading": True,
        "cache": cache_info,
        "hf_repo_id": settings.hf_repo_id,
        "hf_token_configured": hf_token_present,
    }


@router.get(
    "/models",
    summary="List registered models",
    dependencies=[Depends(verify_api_key)],
)
def list_models(container: ServiceContainer = Depends(get_container)):
    """Returns metadata for all five allowlisted models without triggering downloads."""
    models = []
    for entry in container.registry.list_entries():
        models.append(
            entry.to_public_dict(
                settings=container.settings,
                is_cached=container.loader.is_cached(entry.model_id),
                is_loading=container.loader.is_loading(entry.model_id),
                active_inferences=container.loader.active_inferences_for(entry.model_id),
            )
        )
    return {
        "count": len(models),
        "hf_repo_id": container.settings.hf_repo_id,
        "canonical_label_mapping": {"0": "negative", "1": "neutral", "2": "positive"},
        "models": models,
    }


@router.get(
    "/models/status",
    summary="Model loading and availability status",
    dependencies=[Depends(verify_api_key)],
)
def get_models_status(container: ServiceContainer = Depends(get_container)):
    """Returns current known availability and cache state without downloading weights."""
    statuses = []
    for entry in container.registry.list_entries():
        statuses.append(
            {
                "model_id": entry.model_id,
                "model_name": entry.model_name,
                "model_family": entry.model_family,
                "configured": entry.is_configured(container.settings),
                "local_artifact_detected": entry.resolved_local_path(container.settings) is not None,
                "cache_status": (
                    "loaded"
                    if container.loader.is_cached(entry.model_id)
                    else ("loading" if container.loader.is_loading(entry.model_id) else "not_loaded")
                ),
                "active_inferences": container.loader.active_inferences_for(entry.model_id),
                "last_known_availability": entry.last_known_availability,
                "last_error": entry.last_error,
            }
        )
    return {
        "cache": container.loader.cache_snapshot(),
        "device": container.loader.get_device_info(),
        "models": statuses,
    }
