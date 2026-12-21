"""Revision diffing and classification helpers (spec §4.5)."""

from __future__ import annotations

__all__ = [
    "REVISION_CLASSES",
    "classify_revision",
    "relative_change",
]

REVISION_CLASSES: tuple[str, ...] = (
    "NEGLIGIBLE",
    "MINOR",
    "MATERIAL",
    "MAJOR",
    "UNCLASSIFIED",
)


def relative_change(
    previous_value: float | None,
    value: float | None,
) -> float | None:
    """Return ``(value - previous_value) / ABS(previous_value)`` or ``None``."""
    if previous_value is None or value is None or previous_value == 0:
        return None
    return (value - previous_value) / abs(previous_value)


def classify_revision(
    relative_change_value: float | None,
    *,
    minor_relative: float = 0.01,
    material_relative: float = 0.05,
    major_relative: float = 0.10,
) -> str:
    """Classify a revision against the configured relative thresholds."""
    if not (minor_relative <= material_relative <= major_relative):
        raise ValueError(
            "revision thresholds must be ordered: "
            "minor_relative <= material_relative <= major_relative"
        )
    if relative_change_value is None:
        return "UNCLASSIFIED"
    magnitude = abs(relative_change_value)
    if magnitude < minor_relative:
        return "NEGLIGIBLE"
    if magnitude < material_relative:
        return "MINOR"
    if magnitude < major_relative:
        return "MATERIAL"
    return "MAJOR"
