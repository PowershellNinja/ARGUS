from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .config import Settings, load_datasets
from .models.dto import ExtractResponse, Options
from .pipeline import evaluation, extraction, ocr

settings = Settings()
DATASETS = load_datasets(Path(__file__).parent / "datasets")


def create_app() -> FastAPI:
    app = FastAPI()

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/extract", response_model=ExtractResponse)
    async def extract(
        file: UploadFile = File(...),
        dataset: str = Form(...),
        options: Optional[str] = Form(None),
    ):
        if dataset not in DATASETS:
            raise HTTPException(status_code=400, detail="Unknown dataset")
        cfg = DATASETS[dataset]
        opts = cfg.options.model_copy()
        if options:
            user_opts = Options.model_validate(json.loads(options))
            if user_opts.include_images is not None:
                opts.include_images = user_opts.include_images
            if user_opts.enable_evaluation is not None:
                opts.enable_evaluation = user_opts.enable_evaluation
            if user_opts.max_pages_per_chunk is not None:
                opts.max_pages_per_chunk = user_opts.max_pages_per_chunk

        content = await file.read()
        ocr_result = ocr.analyze_document(content, settings)
        pages_text = [p.text for p in ocr_result.pages]

        data, extraction_seconds = extraction.run_extraction(pages_text, cfg, settings)

        eval_seconds = 0.0
        if opts.enable_evaluation:
            data, eval_seconds = evaluation.run_evaluation(
                pages_text, data, cfg, settings
            )

        total_seconds = ocr_result.seconds + extraction_seconds + eval_seconds
        metrics = {
            "total_seconds": total_seconds,
            "ocr_seconds": ocr_result.seconds,
            "gpt_extraction_seconds": extraction_seconds,
            "gpt_evaluation_seconds": eval_seconds,
        }
        models = {
            "extraction_model": settings.model_extraction,
            "evaluation_model": settings.model_evaluation or settings.model_extraction,
        }
        return ExtractResponse(
            dataset=dataset,
            filename=file.filename,
            result=data,
            metrics=metrics,
            models=models,
        )

    return app


app = create_app()
