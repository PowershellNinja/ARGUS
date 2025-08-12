from __future__ import annotations

import json
import time
from typing import Dict, List

from jsonschema import ValidationError, validate
from openai import AzureOpenAI, OpenAI

from ..config import DatasetConfig, Settings


def _build_client(settings: Settings):
    if settings.openai_provider.lower() == "azure":
        return AzureOpenAI(
            azure_endpoint=settings.openai_endpoint,
            api_key=settings.openai_api_key,
        )
    return OpenAI(api_key=settings.openai_api_key)


def _build_messages(prompt: str, text_chunks: List[str]) -> List[Dict[str, str]]:
    user_content = "\n".join(text_chunks)
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_content},
    ]


def run_extraction(
    ocr_pages: List[str],
    dataset: DatasetConfig,
    settings: Settings,
) -> tuple[Dict[str, any], float]:
    start = time.time()
    client = _build_client(settings)
    messages = _build_messages(dataset.system_prompt, ocr_pages)
    schema = {"name": "invoice", "schema": dataset.output_schema}

    def _request(msgs):
        return client.responses.create(
            model=settings.model_extraction,
            messages=msgs,
            response_format={"type": "json_schema", "json_schema": schema},
        )

    resp = _request(messages)
    content = resp.output[0].content[0].text
    try:
        data = json.loads(content)
        validate(data, dataset.output_schema)
    except (json.JSONDecodeError, ValidationError):
        repair = messages + [
            {"role": "user", "content": "Repair JSON to match schema."}
        ]
        resp = _request(repair)
        content = resp.output[0].content[0].text
        data = json.loads(content)
        validate(data, dataset.output_schema)
    seconds = time.time() - start
    return data, seconds
