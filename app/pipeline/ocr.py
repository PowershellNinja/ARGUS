from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import List, Sequence

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeResult
from azure.core.credentials import AzureKeyCredential

from ..config import Settings


@dataclass
class OcrPage:
    text: str
    image: bytes | None = None


@dataclass
class OcrResult:
    pages: List[OcrPage]
    seconds: float


def analyze_document(stream: bytes, settings: Settings) -> OcrResult:
    start = time.time()
    credential = None
    if settings.document_intelligence_key:
        credential = AzureKeyCredential(settings.document_intelligence_key)
    client = DocumentIntelligenceClient(
        endpoint=settings.document_intelligence_endpoint,
        credential=credential,
    )
    poller = client.begin_analyze_document("prebuilt-layout", document=io.BytesIO(stream))
    result: AnalyzeResult = poller.result()
    pages: List[OcrPage] = []
    for page in result.pages:
        text = page.words and " ".join(w.content for w in page.words) or ""
        pages.append(OcrPage(text=text))
    seconds = time.time() - start
    return OcrResult(pages=pages, seconds=seconds)
