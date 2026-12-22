"""Shared fixtures for Phase 5 CLI and dashboard tests."""

from __future__ import annotations

import gc
import os
import shutil
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from egypt_macro.config import Paths, get_paths
from egypt_macro.dashboard.data import DashboardData, load_dashboard_data
from egypt_macro.pipeline import ingest, publish, transform, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
VINTAGE_DATE = date(2026, 6, 1)
AS_OF_DATE = date(2026, 12, 21)


def copy_project(
    root: Path,
    *,
    enable_files: bool = True,
    enable_fred: bool = False,
    app_overrides: dict[str, Any] | None = None,
) -> Paths:
    """Create a self-contained project root with the repository config and SQL."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "config", root / "config")
    shutil.copytree(REPO_ROOT / "sql", root / "sql")
    shutil.copy2(REPO_ROOT / "pyproject.toml", root / "pyproject.toml")

    sources_path = root / "config" / "sources.yaml"
    data = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    for source_id in ("world_bank_wdi", "imf_weo", "imf_ifs", "mped"):
        data["sources"][source_id]["enabled"] = False
    data["sources"]["fred"]["enabled"] = enable_fred

    if enable_files:
        wanted = {
            "cbe": "cbe_nominal_interest_rate",
            "capmas": "capmas_cpi_monthly",
            "ministry_finance": "mof_fiscal_balance",
        }
        for source_id, spec_name in wanted.items():
            for spec in data["sources"][source_id]["files"]:
                if spec["name"] == spec_name:
                    spec["enabled"] = True
    sources_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    if app_overrides:
        app_path = root / "config" / "app.yaml"
        app_data = yaml.safe_load(app_path.read_text(encoding="utf-8"))
        app_data["publishing"].update(app_overrides)
        app_path.write_text(
            yaml.safe_dump(app_data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return Paths(root=root)


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["period,value", *(f"{period},{value}" for period, value in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_standard_incoming(paths: Paths) -> None:
    """Write the deterministic manual file drops used across Phase 3-5 tests."""
    incoming = paths.incoming
    cpi_rows: list[tuple[str, str]] = []
    for year, value in ((2020, "10.0"), (2021, "20.0"), (2022, "30.0")):
        for month in range(1, 13):
            cpi_rows.append((f"{year}-{month:02d}", value))
    _write_csv(incoming / "capmas" / "cpi.csv", cpi_rows)
    _write_csv(
        incoming / "cbe" / "interest_rate.csv",
        [("2020", "15"), ("2021", "18"), ("2022", "25")],
    )
    _write_csv(
        incoming / "ministry_finance" / "fiscal_balance.csv",
        [("2021", "-8.5"), ("2022", "-6.5")],
    )


@pytest.fixture(autouse=True)
def _collect_after_test() -> Iterator[None]:
    """Release AppTest reference cycles promptly on low-memory machines."""
    try:
        yield
    finally:
        gc.collect()


@pytest.fixture(autouse=True)
def _isolate_project_root() -> Iterator[None]:
    """Keep ``EGYPT_MACRO_ROOT`` and the cached paths isolated per test."""
    previous = os.environ.pop("EGYPT_MACRO_ROOT", None)
    get_paths.cache_clear()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("EGYPT_MACRO_ROOT", None)
        else:
            os.environ["EGYPT_MACRO_ROOT"] = previous
        get_paths.cache_clear()


@pytest.fixture
def project_factory(tmp_path: Path) -> Callable[..., Paths]:
    """Return a factory building project roots under ``tmp_path``."""

    def _factory(*, name: str = "project", standard_data: bool = True, **kwargs: Any) -> Paths:
        paths = copy_project(tmp_path / name, **kwargs)
        if standard_data:
            write_standard_incoming(paths)
        return paths

    return _factory


@pytest.fixture(scope="session")
def published_paths(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    """Build and publish the shared read-only dashboard fixture once per session."""
    root = tmp_path_factory.mktemp("published") / "project"
    paths = copy_project(root)
    write_standard_incoming(paths)
    ingest(paths, run_id="fixture-ingest", vintage_date=VINTAGE_DATE)
    transform(paths, run_id="fixture-transform", as_of_date=AS_OF_DATE)
    validate(paths, run_id="fixture-validate", as_of_date=AS_OF_DATE)
    publish(paths, run_id="fixture-publish")
    return paths


@pytest.fixture(scope="session")
def published_data(published_paths: Paths) -> DashboardData:
    """Load the shared published snapshot once per session."""
    return load_dashboard_data(published_paths)


@pytest.fixture
def published_app_root(
    monkeypatch: pytest.MonkeyPatch,
    published_paths: Paths,
) -> Paths:
    """Point dashboard pages at the shared read-only published project."""
    monkeypatch.setenv("EGYPT_MACRO_ROOT", str(published_paths.root))
    get_paths.cache_clear()
    return published_paths
