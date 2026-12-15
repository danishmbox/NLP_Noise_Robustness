"""Schemas for research dashboard endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ResearchOverviewResponse(BaseModel):
    project_title: str
    research_title: str
    dataset: Dict[str, Any]
    canonical_label_mapping: Dict[str, str]
    models_summary: List[Dict[str, Any]]
    artifacts_inventory: Dict[str, Any]
    warnings: List[str] = Field(default_factory=list)


class ResearchGenericResponse(BaseModel):
    evaluation_split: str
    is_final_test_evaluation: bool = False
    data_status: str
    source_artifacts: List[str]
    data: Any
    warnings: List[str] = Field(default_factory=list)
    historical_reference: Optional[Any] = None
