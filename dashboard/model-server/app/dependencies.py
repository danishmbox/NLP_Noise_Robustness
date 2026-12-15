"""Shared application service singletons stored on app.state / module container."""

from dataclasses import dataclass
from typing import Optional

from app.config import Settings, get_settings
from app.services.evaluation_service import DatasetEvaluationService
from app.services.inference import InferenceService
from app.services.model_loader import LazyModelManager
from app.services.model_registry import ModelRegistryService
from app.services.noise_service import NoiseService
from app.services.research_service import ResearchArtifactService


@dataclass
class ServiceContainer:
    settings: Settings
    registry: ModelRegistryService
    loader: LazyModelManager
    noise: NoiseService
    inference: InferenceService
    research: ResearchArtifactService
    evaluation: DatasetEvaluationService


_container: Optional[ServiceContainer] = None


def create_container(settings: Optional[Settings] = None) -> ServiceContainer:
    cfg = settings or get_settings()
    registry = ModelRegistryService(cfg)
    loader = LazyModelManager(cfg, registry)
    noise = NoiseService()
    inference = InferenceService(cfg, registry, loader, noise)
    research = ResearchArtifactService(cfg)
    evaluation = DatasetEvaluationService(cfg, inference, noise)
    return ServiceContainer(
        settings=cfg,
        registry=registry,
        loader=loader,
        noise=noise,
        inference=inference,
        research=research,
        evaluation=evaluation,
    )


def get_container() -> ServiceContainer:
    global _container
    if _container is None:
        _container = create_container()
    return _container


def set_container(container: Optional[ServiceContainer]) -> None:
    global _container
    _container = container
