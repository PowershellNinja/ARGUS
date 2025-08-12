from __future__ import annotations

import json
from jsonschema import validate, ValidationError
from typing import Any, Dict


def validate_json(data: Dict[str, Any], schema: Dict[str, Any]) -> None:
    try:
        validate(data, schema)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


def load_json(text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
    data = json.loads(text)
    validate_json(data, schema)
    return data
