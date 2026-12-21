"""Ingest / transform / validate / publish pipeline (Phase 3)."""

from __future__ import annotations

from egypt_macro.pipeline.ingest import IngestResult, ingest, run_ingest
from egypt_macro.pipeline.publish import (
    PublishError,
    PublishResult,
    publish,
    read_manifest,
)
from egypt_macro.pipeline.transform import (
    TransformResult,
    run_transform,
    transform,
)
from egypt_macro.pipeline.validate import (
    ValidationCheck,
    ValidationResult,
    validate,
)

__all__ = [
    "IngestResult",
    "PublishError",
    "PublishResult",
    "TransformResult",
    "ValidationCheck",
    "ValidationResult",
    "ingest",
    "publish",
    "read_manifest",
    "run_ingest",
    "run_transform",
    "transform",
    "validate",
]
