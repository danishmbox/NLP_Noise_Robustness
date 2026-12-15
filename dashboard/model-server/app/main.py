"""
FastAPI Model Inference Server Entrypoint.
Wires settings, structured logging, request IDs, CORS, routers, and safe exception handlers.
"""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.dependencies import get_container
from app.routers import evaluation, health, noise, predict, research
from app.utils.logging import configure_logging, get_logger, request_id_ctx
from app.utils.security import redact_secrets

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    container = get_container()
    settings = container.settings
    configure_logging(settings.log_level)
    logger.info(
        "Model inference server started (lazy loading enabled)",
        extra={"extra_fields": settings.safe_summary()},
    )
    yield
    logger.info("Model inference server shutting down")


def create_app() -> FastAPI:
    container = get_container()
    settings = container.settings

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Lazy-loading ML inference server for NLP_Noise_Robustness "
            "(Classical TF-IDF + LinearSVC, MuRIL, XLM-RoBERTa, mBERT), "
            "Hinglish linguistic noise generation, research artifacts, and dataset evaluation."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.info(
                "HTTP request completed",
                extra={
                    "extra_fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "duration_ms": duration_ms,
                    }
                },
            )
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        safe_errors = []
        for err in exc.errors():
            clean_err = {k: v for k, v in err.items() if k != "ctx"}
            if "ctx" in err and isinstance(err["ctx"], dict):
                clean_err["ctx"] = {ck: str(cv) for ck, cv in err["ctx"].items()}
            safe_errors.append(clean_err)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "request_id": getattr(request.state, "request_id", "unknown"),
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed.",
                    "details": jsonable_encoder(safe_errors),
                },
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled server exception")
        message = (
            "Internal model server error."
            if settings.is_production
            else redact_secrets(str(exc), [settings.hf_token, settings.model_server_api_key])
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "request_id": getattr(request.state, "request_id", "unknown"),
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": message,
                },
            },
        )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(noise.router)
    app.include_router(research.router)
    app.include_router(evaluation.router)

    return app


app = create_app()
