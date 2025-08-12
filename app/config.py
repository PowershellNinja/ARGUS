from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from pydantic import BaseModel, Field


class ProcessingOptions(BaseModel):
    include_ocr: bool = True
    include_images: bool = True
    enable_evaluation: bool = True
    max_pages_per_chunk: int = 10


class DatasetConfig(BaseModel):
    name: str
    system_prompt: str
    output_schema: Dict[str, Any]
    options: ProcessingOptions = Field(default_factory=ProcessingOptions)


class Settings(BaseModel):
    document_intelligence_endpoint: str | None = os.getenv(
        "DOCUMENT_INTELLIGENCE_ENDPOINT"
    )
    document_intelligence_key: str | None = os.getenv("DOCUMENT_INTELLIGENCE_KEY")

    openai_provider: str = os.getenv("OPENAI_PROVIDER", "openai")
    openai_endpoint: str | None = os.getenv("OPENAI_ENDPOINT")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    model_extraction: str = os.getenv("MODEL_EXTRACTION", "gpt-4o")
    model_evaluation: str | None = os.getenv("MODEL_EVALUATION")
    max_pages_per_chunk: int = int(os.getenv("MAX_PAGES_PER_CHUNK", "10"))


def load_datasets(base_path: str | Path) -> Dict[str, DatasetConfig]:
    base_path = Path(base_path)
    datasets: Dict[str, DatasetConfig] = {}
    for dataset_dir in base_path.iterdir():
        if not dataset_dir.is_dir():
            continue
        name = dataset_dir.name
        system_prompt = (dataset_dir / "system_prompt.txt").read_text(encoding="utf-8")
        output_schema = json.loads(
            (dataset_dir / "output_schema.json").read_text(encoding="utf-8")
        )
        options_path = dataset_dir / "processing_options.json"
        options = ProcessingOptions()
        if options_path.exists():
            options = ProcessingOptions.model_validate(
                json.loads(options_path.read_text(encoding="utf-8"))
            )
        datasets[name] = DatasetConfig(
            name=name,
            system_prompt=system_prompt,
            output_schema=output_schema,
            options=options,
        )
    return datasets
