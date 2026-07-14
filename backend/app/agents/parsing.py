from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)


def extract_json_object(text: str) -> dict:
    """Extract the first JSON object from a model response.

    Handles:
    - Raw JSON
    - JSON wrapped in ```json ... ``` fences (anywhere in the text)
    - Prose preamble before or after the JSON
    """
    original = text
    text = text.strip()

    # Strip markdown fences wherever they appear (not just at start)
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()

    start = text.find("{")
    if start == -1:
        logger.error(
            "extract_json_object: no JSON object found.\nRaw response (first 500 chars):\n%s",
            original[:500],
        )
        raise ValueError("No JSON object found in model response")

    try:
        obj, idx = json.JSONDecoder().raw_decode(text[start:])
        return obj
    except json.JSONDecodeError as exc:
        end = text.rfind("}")
        if end != -1:
            candidate = text[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        
        logger.error(
            "extract_json_object: JSON parse failed (%s).\nRaw response (first 500 chars):\n%s",
            exc,
            text[start:start+500],
        )
        raise ValueError(f"Invalid JSON in model response: {exc}") from exc
