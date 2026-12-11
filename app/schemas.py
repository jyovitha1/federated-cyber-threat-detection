"""Pydantic request models for the API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class OrganizationCreate(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    sector: str = Field(min_length=2, max_length=60)
    description: str = Field(default="", max_length=240)


class DatasetSourceRequest(BaseModel):
    source_type: str = Field(pattern="^(cicids2017|unsw-nb15|synthetic)$")
    file_path: Optional[str] = None


class BaselineStart(BaseModel):
    epochs: int = Field(default=8, ge=1, le=30)


class FederatedStart(BaseModel):
    rounds: int = Field(default=5, ge=1, le=20)
    local_epochs: int = Field(default=3, ge=1, le=10)
    batch_size: int = Field(default=128, ge=16, le=1024)
    learning_rate: float = Field(default=0.001, gt=0, le=0.1)


class QuickstartStart(BaseModel):
    rounds: int = Field(default=5, ge=1, le=20)
    baseline_epochs: int = Field(default=8, ge=1, le=30)
    local_epochs: int = Field(default=3, ge=1, le=10)
    batch_size: int = Field(default=128, ge=16, le=1024)
    learning_rate: float = Field(default=0.001, gt=0, le=0.1)


class DetectionRequest(BaseModel):
    org_id: Optional[int] = None
    sample_size: int = Field(default=150, ge=20, le=1000)
