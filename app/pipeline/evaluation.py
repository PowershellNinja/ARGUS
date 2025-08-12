from __future__ import annotations

import json
import time
from typing import Dict

from jsonschema import validate
from openai import AzureOpenAI, OpenAI

from ..config import DatasetConfig, Settings


FIELDS_TO_CHECK = [
    "invoice_number",
    "invoice_date",
    "currency",
    "total_net_amount",
    "total_tax_amount",
    "total_gross_amount",
    "esr_reference",
    "tax_rate_0",
    "tax_rate_1",
    "tax_rate_2",
    "net_amount_tax_rate_0",
    "net_amount_tax_rate_1",
    "net_amount_tax_rate_2",
    "tax_amount_tax_rate_0",
    "tax_amount_tax_rate_1",
    "tax_amount_tax_rate_2",
    "gross_amount_tax_rate_0",
    "gross_amount_tax_rate_1",
    "gross_amount_tax_rate_2",
]


def _build_client(settings: Settings):
    if settings.openai_provider.lower() == "azure":
        return AzureOpenAI(
            azure_endpoint=settings.openai_endpoint,
            api_key=settings.openai_api_key,
        )
    return OpenAI(api_key=settings.openai_api_key)


def run_evaluation(
    ocr_pages: list[str],
    extracted: Dict[str, str],
    dataset: DatasetConfig,
    settings: Settings,
) -> tuple[Dict[str, str], float]:
    start = time.time()
    client = _build_client(settings)
    prompt = (
        "Given the invoice OCR/text and extracted JSON, verify critical fields "
        "and output corrected JSON only."
    )
    user = "\n".join(ocr_pages) + "\n" + json.dumps(extracted)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]
    schema = {"name": "invoice", "schema": dataset.output_schema}
    resp = client.responses.create(
        model=settings.model_evaluation or settings.model_extraction,
        messages=messages,
        response_format={"type": "json_schema", "json_schema": schema},
    )
    content = resp.output[0].content[0].text
    data = json.loads(content)
    validate(data, dataset.output_schema)
    seconds = time.time() - start
    return data, seconds
