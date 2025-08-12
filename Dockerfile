FROM python:3.11-slim

WORKDIR /code

COPY app ./app
COPY sample-invoice.pdf ./

RUN pip install --no-cache-dir \
    fastapi uvicorn httpx pydantic openai azure-ai-documentintelligence jsonschema pillow

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
