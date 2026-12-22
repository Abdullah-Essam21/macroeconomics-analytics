"""Source adapter registry.

Maps the ``adapter`` field of ``config/sources.yaml`` onto concrete
:class:`~egypt_macro.adapters.base.SourceAdapter` implementations.
"""

from __future__ import annotations

from typing import Any

from egypt_macro.adapters.base import AdapterError, SourceAdapter
from egypt_macro.adapters.file_drop import FileDropAdapter
from egypt_macro.adapters.fred import FredAdapter
from egypt_macro.adapters.imf import ImfAdapter
from egypt_macro.adapters.mped import MpedAdapter
from egypt_macro.adapters.world_bank import WorldBankAdapter
from egypt_macro.catalog import SourceConfig

__all__ = [
    "ADAPTERS",
    "FileDropAdapter",
    "FredAdapter",
    "ImfAdapter",
    "MpedAdapter",
    "WorldBankAdapter",
    "get_adapter",
]

ADAPTERS: dict[str, type[SourceAdapter]] = {
    "world_bank": WorldBankAdapter,
    "imf": ImfAdapter,
    "fred": FredAdapter,
    "file_drop": FileDropAdapter,
    "mped": MpedAdapter,
}


def get_adapter(source: SourceConfig, **kwargs: Any) -> SourceAdapter:
    """Instantiate the adapter declared by ``source``."""
    try:
        adapter_cls = ADAPTERS[source.adapter]
    except KeyError as exc:
        raise AdapterError(
            f"Unknown adapter {source.adapter!r} for source {source.source_id!r}; "
            f"expected one of: {', '.join(sorted(ADAPTERS))}"
        ) from exc
    return adapter_cls(source, **kwargs)
