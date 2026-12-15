"""Labelled dataset evaluation router supporting both CSV upload and JSON rows."""

import json
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError

from app.dependencies import ServiceContainer, get_container
from app.schemas.evaluation import (
    DatasetEvaluationJsonRequest,
    DatasetEvaluationNoiseMode,
    DatasetEvaluationResponse,
)
from app.services.evaluation_service import parse_csv_dataset_bytes
from app.services.noise_service import NoiseEngineUnavailableError
from app.utils.security import verify_api_key

router = APIRouter(prefix="/evaluate", tags=["Dataset Evaluation"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/dataset",
    response_model=DatasetEvaluationResponse,
    summary="Evaluate labelled dataset (CSV upload or JSON rows)",
)
async def evaluate_dataset(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """
    Accepts either:
    1. `multipart/form-data` with CSV `file` (`text,sentiment` or `text,noisy_text,sentiment`), plus optional `model_ids`, `noise_mode`, `severity`, `seed`.
    2. `application/json` matching `DatasetEvaluationJsonRequest`.
    Uploaded data is processed strictly in memory and never retained on disk.
    """
    content_type = request.headers.get("content-type", "").lower()
    request_id = getattr(request.state, "request_id", "unknown")

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Multipart form upload requires a 'file' CSV field.",
                )

            raw_bytes = await upload.read()
            max_bytes = container.settings.max_dataset_file_bytes
            if len(raw_bytes) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Uploaded CSV exceeds maximum file size of {max_bytes} bytes.",
                )

            raw_noise_mode = str(form.get("noise_mode") or "clean").strip().lower()
            try:
                noise_mode = DatasetEvaluationNoiseMode(raw_noise_mode)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid noise_mode '{raw_noise_mode}'.",
                ) from exc

            raw_model_ids = form.get("model_ids")
            parsed_model_ids: Optional[List[str]] = None
            if raw_model_ids:
                raw_str = str(raw_model_ids).strip()
                if raw_str.startswith("["):
                    parsed_model_ids = json.loads(raw_str)
                else:
                    parsed_model_ids = [m.strip() for m in raw_str.split(",") if m.strip()]

            raw_sev = form.get("severity")
            severity = float(raw_sev) if raw_sev not in (None, "") else 0.10
            raw_seed = form.get("seed")
            seed = int(raw_seed) if raw_seed not in (None, "") else container.settings.default_random_seed

            rows = parse_csv_dataset_bytes(
                raw_bytes=raw_bytes,
                max_rows=container.settings.max_dataset_rows,
                noise_mode=noise_mode,
            )
            eval_req = DatasetEvaluationJsonRequest(
                rows=rows,
                model_ids=parsed_model_ids,
                noise_mode=noise_mode,
                severity=severity,
                seed=seed,
            )
        else:
            body = await request.json()
            eval_req = DatasetEvaluationJsonRequest(**body)

        return container.evaluation.evaluate(request_data=eval_req, request_id=request_id)

    except HTTPException:
        raise
    except (ValueError, ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except NoiseEngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
