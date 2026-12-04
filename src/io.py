"""Deterministic JSON serialization and SHA-256 output canonicalization."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date
import hashlib
from pathlib import Path
from typing import Any

import orjson
from pydantic import BaseModel, ConfigDict, Field

from src.demand.elasticity import DemandScheduleSpec
from src.instruments.term_sheet import BondTermSheet
from src.market.snapshot import MarketDataSnapshot


class EvaluationBundle(BaseModel):
    """Top-level evaluation input schema loaded from JSON."""

    model_config = ConfigDict(frozen=True)

    market_data: MarketDataSnapshot
    bonds: tuple[BondTermSheet, ...] = Field(min_length=1)
    demand_schedules: tuple[DemandScheduleSpec, ...] = ()


def load_evaluation_bundle(path: Path) -> EvaluationBundle:
    """Load and validate an evaluation JSON bundle deterministically."""
    raw = orjson.loads(path.read_bytes())
    return EvaluationBundle.model_validate(raw)


def _normalize_for_json(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_for_json(asdict(obj))
    if isinstance(obj, BaseModel):
        return _normalize_for_json(obj.model_dump())
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(x) for x in obj]
    if isinstance(obj, float):
        # Canonicalize -0.0 -> 0.0 and round tiny IEEE noise beyond 12 decimal places
        if abs(obj) < 1e-15:
            return 0.0
        return round(obj, 12)
    return obj


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any valuation/demand payload into canonical sorted JSON bytes."""
    normalized = _normalize_for_json(payload)
    return orjson.dumps(normalized, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)


def compute_payload_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 digest of valuation output."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
