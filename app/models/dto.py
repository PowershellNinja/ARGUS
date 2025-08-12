from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel


class ExtractResponse(BaseModel):
    dataset: str
    filename: str
    result: Dict[str, str]
    metrics: Dict[str, float]
    models: Dict[str, str]


class Options(BaseModel):
    include_images: Optional[bool] = None
    enable_evaluation: Optional[bool] = None
    max_pages_per_chunk: Optional[int] = None
