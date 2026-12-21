"""Manual CSV/XLSX file-drop adapter (spec §2.5, §2.7, §4.9).

Manual files dropped into ``data/incoming/<source_id>/`` follow::

    registration -> checksum -> immutable Bronze snapshot -> parse -> Silver

Each enabled :class:`FileSpec` in ``config/sources.yaml`` describes the file
pattern, columns (with bilingual aliases), expected frequency/calendar basis,
and the numeric conventions (Arabic-Indic digits, separators, strip chars).
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from egypt_macro.adapters.base import (
    AdapterError,
    IngestContext,
    NormalizedObservation,
    RawSnapshot,
    Resource,
    SourceAdapter,
    SourceParseError,
    normalize_digits,
    normalize_standard_rows,
)
from egypt_macro.catalog import FileSpec, IndicatorConfig, SourceMapping

__all__ = ["FileDropAdapter"]

_CONTENT_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xlsm": "application/vnd.ms-excel.sheet.macroEnabled.12",
}


class FileDropAdapter(SourceAdapter):
    adapter_name = "file_drop"

    def incoming_dir(self) -> Path:
        return self._paths.root / "data" / "incoming" / self.source_id

    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        del mappings, context  # files are discovered from the source's enabled specs
        base_dir = self.incoming_dir()
        resources: list[Resource] = []
        if not base_dir.is_dir():
            return resources
        for spec in self.source.files:
            if not spec.enabled:
                continue
            try:
                matches = sorted(
                    path for path in base_dir.glob(spec.path_glob) if path.is_file()
                )
            except (ValueError, OSError) as exc:
                raise AdapterError(
                    f"source[{self.source_id}] file spec {spec.name!r} has invalid "
                    f"path_glob {spec.path_glob!r}: {exc}"
                ) from exc
            for path in matches:
                relative_incoming = path.relative_to(base_dir).as_posix()
                relative_root = path.relative_to(self._paths.root).as_posix()
                resources.append(
                    Resource(
                        source_id=self.source_id,
                        resource_id=f"{spec.name}:{relative_incoming}",
                        indicator_code=spec.indicator_code,
                        mapping=spec.to_mapping(),
                        path=path,
                        file_spec=spec,
                        metadata={"source_file": relative_root, "spec_name": spec.name},
                    )
                )
        return resources

    def fetch(self, resource: Resource) -> bytes:
        if resource.path is None:
            raise SourceParseError(f"resource {resource.resource_id} has no file path")
        try:
            payload = resource.path.read_bytes()
        except OSError as exc:
            raise AdapterError(f"Cannot read incoming file {resource.path}: {exc}") from exc
        source_file = resource.metadata.get("source_file") or resource.path.name
        suffix = resource.path.suffix.lower()
        self._record_fetch(
            resource,
            content_type=_CONTENT_TYPES.get(suffix, "application/octet-stream"),
            source_file=str(source_file),
        )
        return payload

    def snapshot_extension(self, resource: Resource) -> str:
        if resource.path is not None and resource.path.suffix:
            return resource.path.suffix.lower()
        return ".bin"

    def _resolve_spec(self, snapshot: RawSnapshot) -> FileSpec:
        if snapshot.file_spec is not None:
            return snapshot.file_spec
        name = None
        if snapshot.resource_id and ":" in snapshot.resource_id:
            name = snapshot.resource_id.split(":", 1)[0]
        for spec in self.source.files:
            if name is not None and spec.name == name:
                return spec
        if len(self.source.files) == 1:
            return self.source.files[0]
        raise SourceParseError(
            f"Cannot resolve file specification for snapshot {snapshot.snapshot_id}"
        )

    # -- parsing ----------------------------------------------------------

    def _decode_text(self, content: bytes, spec: FileSpec) -> str:
        for encoding in (spec.encoding, "utf-8-sig", "cp1256"):
            try:
                return content.decode(encoding)
            except (LookupError, UnicodeDecodeError):
                continue
        raise SourceParseError(
            f"Unable to decode {spec.name} with encodings {spec.encoding}, utf-8-sig, cp1256"
        )

    def _sniff_delimiter(self, text: str, spec: FileSpec) -> str:
        if spec.delimiter is not None:
            return spec.delimiter
        sample = text[:8192]
        try:
            return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            return ","

    @staticmethod
    def _read_csv(content: bytes, spec: FileSpec, adapter: FileDropAdapter) -> list[list[Any]]:
        text = adapter._decode_text(content, spec)
        delimiter = adapter._sniff_delimiter(text, spec)
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        return [list(row) for row in reader]

    @staticmethod
    def _resolve_worksheet(
        workbook: Any, selector: str | int, spec: FileSpec
    ) -> Any:
        if isinstance(selector, int) and not isinstance(selector, bool):
            try:
                return workbook.worksheets[selector]
            except IndexError as exc:
                raise SourceParseError(
                    f"Sheet index {selector} out of range in {spec.name}"
                ) from exc
        try:
            return workbook[selector]
        except KeyError as exc:
            raise SourceParseError(
                f"Sheet {selector!r} not found in {spec.name}"
            ) from exc

    @staticmethod
    def _is_blank_row(row: Sequence[Any] | None) -> bool:
        if not row:
            return True
        return all(
            cell is None or (isinstance(cell, str) and not cell.strip())
            for cell in row
        )

    @staticmethod
    def _read_xlsx(content: bytes, spec: FileSpec) -> list[list[Any]]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise SourceParseError(
                "openpyxl is required to parse XLSX file drops"
            ) from exc
        try:
            workbook = load_workbook(
                io.BytesIO(content), read_only=True, data_only=True
            )
        except Exception as exc:  # openpyxl raises several exception types
            raise SourceParseError(f"Cannot open XLSX workbook {spec.name}: {exc}") from exc
        try:
            if spec.sheets:
                sheets: list[list[list[Any]]] = []
                for selector in spec.sheets:
                    worksheet = FileDropAdapter._resolve_worksheet(workbook, selector, spec)
                    sheets.append([list(row) for row in worksheet.iter_rows(values_only=True)])
                non_blank: list[list[list[Any]]] = [
                    rows
                    for rows in sheets
                    if any(not FileDropAdapter._is_blank_row(row) for row in rows)
                ]
                if not non_blank:
                    raise SourceParseError(
                        f"Workbook {spec.name} selected sheets are empty"
                    )
                combined: list[list[Any]] = []
                first_header: list[Any] | None = None
                for rows in non_blank:
                    if spec.header_row < 0 or spec.header_row >= len(rows):
                        raise SourceParseError(
                            f"{spec.name}: header_row {spec.header_row} is outside a sheet "
                            f"({len(rows)} rows)"
                        )
                    header = rows[spec.header_row]
                    if first_header is None:
                        first_header = list(header)
                        # Preserve the header_row offset expected by parse().
                        width = max(len(first_header), 1)
                        combined.extend([[] for _ in range(spec.header_row)])
                        combined.append(first_header)
                    else:
                        normalized_existing = [
                            "" if cell is None else str(cell).strip() for cell in first_header
                        ]
                        normalized_current = [
                            "" if cell is None else str(cell).strip() for cell in header
                        ]
                        if normalized_existing[: len(normalized_current)] != normalized_current and normalized_current[: len(normalized_existing)] != normalized_existing:
                            raise SourceParseError(
                                f"{spec.name}: selected worksheets have inconsistent headers "
                                f"({first_header!r} vs {header!r})"
                            )
                        _ = width
                    combined.extend(rows[spec.header_row + 1 :])
                return combined
            if spec.sheet is None:
                if not workbook.worksheets:
                    raise SourceParseError(f"Workbook {spec.name} has no worksheets")
                worksheets = [workbook.worksheets[0]]
            else:
                worksheets = [
                    FileDropAdapter._resolve_worksheet(workbook, spec.sheet, spec)
                ]
            result: list[list[Any]] = []
            for worksheet in worksheets:
                result.extend([list(row) for row in worksheet.iter_rows(values_only=True)])
            return result
        finally:
            workbook.close()

    def _read_table(self, snapshot: RawSnapshot, spec: FileSpec) -> list[list[Any]]:
        content = snapshot.read_bytes()
        suffix = snapshot.path.suffix.lower()
        if suffix in (".csv", ".tsv", ".txt"):
            return self._read_csv(content, spec, self)
        if suffix in (".xlsx", ".xlsm"):
            return self._read_xlsx(content, spec)
        raise SourceParseError(
            f"Unsupported file-drop format {suffix or '<none>'} for {spec.name}; "
            "expected .csv or .xlsx"
        )

    @staticmethod
    def _header_name(cell: Any, aliases: Mapping[str, str]) -> str:
        if cell is None:
            return ""
        name = str(cell).replace("\ufeff", "").strip()
        if name in aliases:
            return aliases[name].strip()
        return name

    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        spec = self._resolve_spec(snapshot)
        table = self._read_table(snapshot, spec)
        if spec.header_row < 0 or spec.header_row >= len(table):
            raise SourceParseError(
                f"{spec.name}: header_row {spec.header_row} is outside the sheet "
                f"({len(table)} rows)"
            )
        header_cells = table[spec.header_row]
        headers = [self._header_name(cell, spec.column_aliases) for cell in header_cells]

        def find_column(target: str) -> int | None:
            for index, header in enumerate(headers):
                if header == target:
                    return index
            lowered = target.strip().lower()
            for index, header in enumerate(headers):
                if header.strip().lower() == lowered:
                    return index
            return None

        period_index = find_column(spec.period_column)
        value_index = find_column(spec.value_column)
        if period_index is None or value_index is None:
            raise SourceParseError(
                f"{spec.name}: required columns not found (period_column="
                f"{spec.period_column!r}, value_column={spec.value_column!r}); "
                f"available headers: {headers}"
            )

        raw_value_header = (
            header_cells[value_index] if value_index < len(header_cells) else None
        )
        source_column_name: str | None = None
        if raw_value_header is not None:
            text_header = str(raw_value_header).replace("\ufeff", "").strip()
            source_column_name = text_header or None

        rows: list[Mapping[str, Any]] = []
        for raw_row in table[spec.header_row + 1 :]:
            if not raw_row or all(
                cell is None or (isinstance(cell, str) and not cell.strip())
                for cell in raw_row
            ):
                continue
            period_value = raw_row[period_index] if period_index < len(raw_row) else None
            value = raw_row[value_index] if value_index < len(raw_row) else None
            if period_value is None or (isinstance(period_value, str) and not period_value.strip()):
                continue
            rows.append(
                {
                    "series_code": spec.name,
                    "period_label": period_value,
                    "raw_value": value,
                    "source_column_name": source_column_name,
                    "obs_status": None,
                }
            )
        return rows

    # -- normalization ----------------------------------------------------

    def normalize(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        indicator: IndicatorConfig,
        mapping: SourceMapping,
        snapshot: RawSnapshot,
    ) -> list[NormalizedObservation]:
        spec = snapshot.file_spec or self._resolve_spec(snapshot)
        prepared: list[Mapping[str, Any]] = []
        for row in rows:
            label = row.get("period_label")
            if isinstance(label, str):
                text = label
                if spec.arabic_digits:
                    text = normalize_digits(text, arabic_digits=True)
                for char in spec.strip_chars:
                    if char:
                        text = text.replace(char, "")
                label = text.strip()
            elif isinstance(label, datetime):
                label = label.date()
            prepared.append({**row, "period_label": label})
        return normalize_standard_rows(
            prepared,
            indicator=indicator,
            mapping=mapping,
            snapshot=snapshot,
            numeric_kwargs={
                "decimal_separator": spec.decimal_separator,
                "thousands_separator": spec.thousands_separator,
                "strip_chars": spec.strip_chars,
                "arabic_digits": spec.arabic_digits,
            },
            logger=self._logger,
        )
