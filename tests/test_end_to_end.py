import asyncio
import json
from pathlib import Path

import httpx

from app.main import create_app
from app.pipeline.ocr import OcrResult, OcrPage


def test_end_to_end(monkeypatch):
    app = create_app()

    def fake_ocr(stream, settings):
        return OcrResult(pages=[OcrPage(text="hello world")], seconds=0.1)

    def fake_extract(pages, dataset, settings):
        return {"invoice_number": "123"}, 0.2

    def fake_eval(pages, extracted, dataset, settings):
        assert False, "evaluation should be disabled"

    monkeypatch.setattr("app.pipeline.ocr.analyze_document", fake_ocr)
    monkeypatch.setattr("app.pipeline.extraction.run_extraction", fake_extract)
    monkeypatch.setattr("app.pipeline.evaluation.run_evaluation", fake_eval)

    pdf_path = Path("sample-invoice.pdf")
    with pdf_path.open("rb") as f:
        file_content = f.read()

    async def call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            files = {"file": ("sample.pdf", file_content, "application/pdf")}
            data = {
                "dataset": "invoices",
                "options": json.dumps({"enable_evaluation": False}),
            }
            response = await client.post("/extract", data=data, files=files)
            return response

    response = asyncio.run(call())
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"] == "invoices"
    assert payload["result"]["invoice_number"] == "123"
    assert payload["metrics"]["gpt_evaluation_seconds"] == 0
