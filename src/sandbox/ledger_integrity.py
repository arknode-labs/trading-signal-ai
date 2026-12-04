import json
from collections.abc import Mapping

from pydantic import JsonValue


def canonical_json(value: Mapping[str, JsonValue]) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
