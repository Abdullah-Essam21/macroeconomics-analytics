# Egypt Macroeconomics Data Platform

A reproducible, local-first data platform for Egypt macroeconomic analysis.

The platform ingests observations from authoritative public sources (World Bank WDI,
IMF WEO, IMF IFS, FRED, plus manual CBE / CAPMAS / Ministry of Finance files),
preserves immutable raw snapshots and vintage history, normalizes observations into
a common time-series model, computes derived macroeconomic KPIs, and serves
validated Gold datasets through versioned DuckDB builds to a read-only Streamlit
dashboard.

**Stack:** Python 3.10+ · Polars · PyArrow · DuckDB · Streamlit + Plotly · pure DuckDB
SQL runner. No dbt, no distributed infrastructure, no fragile PDF/HTML scraping in the MVP.

## Phase status

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, scope, architecture, core primitives | ✅ Complete |
| 2 | Source catalog, precedence, fiscal-year alignment, indicator YAML, adapters | ✅ Complete |
| 3 | Medallion schemas, DuckDB DDL, atomic publish, KPI engine | ⏳ Planned |
| 4 | Data quality, revisions, coverage badges, edge cases | ⏳ Planned |
| 5 | Streamlit UX, pure-SQL runner CLI, roadmap & acceptance checklist | ⏳ Planned |

## Architecture

```mermaid
flowchart LR
    A[External Sources] --> B[Source Adapters]
    C[data/incoming] --> D[Incoming Registration]
    B --> D
    D --> E[Immutable Bronze Snapshots]
    E --> F[Bronze Normalization]
    F --> G[Silver Canonical Observations]
    G --> H[Gold Macroeconomic Marts]
    H --> I[DuckDB Build]
    I --> J[DQ Validation]
    J --> K[Versioned Serving DB]
    K --> L[Atomic Manifest Pointer]
    L --> M[Streamlit Read-Only]
    G --> N[Revision / Vintage Engine]
    H --> O[Coverage & KPI Engine]
```

### Medallion layers

- **Bronze** — immutable raw payloads and source-shaped rows, plus snapshot
  registry metadata (source, URL, retrieval time, SHA-256, license, run id).
  Never edited by hand.
- **Silver** — canonical observations with typed periods, explicit
  `calendar_basis`, explicit `is_forecast`, source-local `is_current` vintages,
  and the separate global precedence view. No silent interpolation.
- **Gold** — analytical marts (`macro_series`, `kpi_macro`, coverage, revisions)
  stored as directory-based Parquet datasets and loaded into a versioned DuckDB.

The `.duckdb` file is a disposable serving artifact, not the source of truth.
Everything can be rebuilt from retained raw snapshots.

## Correctness invariants

These rules are enforced in code and tests, not just convention:

- **Period identity.** Every observation carries
  `(indicator_code, freq, period_start, period_end, calendar_basis, source_id,
  is_forecast)`. `calendar_basis` is mandatory.
- **Fiscal years.** Egypt's fiscal year runs **1 July – 30 June**:
  `FY2024` = `2023-07-01 .. 2024-06-30`. Calendar and fiscal periods are never
  merged, relabelled, or joined by year number alone. In the UI, `FY2024` renders
  as `FY2024`, never `2024`.
- **Vintages and revisions.** A revised value creates a new vintage; history is
  never overwritten. `is_current` is a *source-local* flag (latest vintage per
  source/series/period/forecast). Global preferred selection is a separate,
  deterministic precedence view. Losing sources are preserved.
- **Forecasts.** `is_forecast` is explicit everywhere; a forecast never overwrites
  an actual. Actuals take precedence when both exist.
- **Missingness.** Missing is never zero. Explicit missingness codes are used and
  gaps are never interpolated or forward-filled.
- **Continuity.** Coverage, gaps, and reporting lag are computed per
  `(indicator_code, freq, calendar_basis)`.
- **Idempotency.** Snapshot identity is `source_id + SHA-256(content)`. Snapshot
  and observation hashes are deterministic; re-ingesting identical bytes yields
  identical identifiers.
- **Atomic publishing.** Build to a staging DuckDB, validate, write a new
  versioned published DB, then atomically swap only the small
  `warehouse/current.json` manifest. The active DB is never overwritten, and
  Streamlit always opens it with `read_only=True`.

## Repository layout

```text
├── config/
│   ├── app.yaml            # platform/platform/http/publishing/derived settings
│   ├── sources.yaml        # source catalog, conflict policy, file-drop specs
│   └── indicators/         # indicator universe, precedence, mappings, formulas
├── src/egypt_macro/
│   ├── config.py           # project root, paths, env loading, typed settings
│   ├── periods.py          # canonical period arithmetic (fiscal/calendar)
│   ├── hashing.py          # SHA-256, canonical JSON, observation/snapshot ids
│   ├── io.py               # atomic writes, directory-based Parquet datasets
│   ├── http.py             # polite HTTP client (UA, rate limit, retry, checksum)
│   ├── log.py              # UTC logging under the egypt_macro namespace
│   ├── catalog.py          # source + indicator catalogs, precedence, validation
│   ├── align.py            # fiscal-year alignment and explicit aggregation rules
│   ├── adapters/           # base contract, snapshot store, WDI/WEO/IFS/FRED/file-drop
│   ├── pipeline/           # ingest / transform / validate / publish (Phase 3+)
│   ├── dq/                 # checks and revisions (Phase 4)
│   └── cli.py              # python -m egypt_macro.cli (Phase 5)
├── sql/                    # numbered stages: 00_bootstrap, 10_bronze, 20_silver,
│                           #                 30_gold, 90_validation
├── data/
│   ├── incoming/           # manual file drops (ignored by git)
│   ├── bronze/             # snapshots/ and observations_raw/ (Parquet datasets)
│   ├── silver/             # indicator_observations/ (Parquet dataset)
│   └── gold/               # macro_series/, kpi_macro/, coverage/, revisions/
├── warehouse/              # staging/ builds and published/ versioned DuckDBs
├── metadata/               # ingestion_runs/, source_registry/, dq_results/
├── dashboard/              # Streamlit app, pages, components (Phase 5)
├── tests/                  # pytest suite
└── pyproject.toml
```

Parquet datasets are **always directory-based** (e.g. `data/gold/macro_series/`
with Hive partitions `freq=…/calendar_basis=…/year=…`), never single `.parquet`
files. `write_parquet_dataset` rejects file paths and swaps datasets atomically.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -e ".[dev]"

cp .env.example .env        # fill in FRED_API_KEY if you plan to ingest FRED
pytest
```

Environment variables (never committed):

| Variable | Purpose |
|---|---|
| `FRED_API_KEY` | FRED API key (optional; FRED is supplementary) |
| `EGYPT_MACRO_ROOT` | Override project-root detection |
| `EGYPT_MACRO_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

## Period model at a glance

```python
from egypt_macro.periods import annual, quarter, month, CalendarBasis

annual(2024)                                    # 2024-01-01 .. 2024-12-31  label "2024"
annual(2024, CalendarBasis.FISCAL_YEAR)         # 2023-07-01 .. 2024-06-30  label "FY2024"
quarter(2024, 4)                                # 2024-10-01 .. 2024-12-31  label "Q4 2024"
quarter(2024, 2, CalendarBasis.FISCAL_QUARTER)  # 2023-10-01 .. 2023-12-31  label "FY2024 Q2"
month(2024, 12)                                 # 2024-12-01 .. 2024-12-31  label "Dec 2024"
```

`parse_period("2024")` yields a *calendar* year; a fiscal year must be requested
explicitly (`basis=FISCAL_YEAR` or the `FY2024` form). Nothing is inferred silently.

## Indicator universe and alignment

`config/indicators/*.yaml` defines the 20-indicator MVP universe with a single
indicator-specific `source_priority` per indicator. `silver.source_precedence` is
generated from those lists (`IndicatorCatalog.precedence_rows()`), so losing
sources are never discarded. Cross-file validation rejects unknown sources,
duplicate codes, invalid frequency/basis pairs, formula cycles, unit-incompatible
formulas, and mismatched real-interest-rate wiring; missing coverage (for example
the not-yet-connected `FOREIGN_RESERVES_USD`) is reported as a warning.

`egypt_macro.align.aggregate_to_annual()` rolls monthly/quarterly observations into
calendar or Egypt fiscal years using an explicit rule (`SUM`, `AVERAGE`,
`PERIOD_END`, `FIRST`). Incomplete years produce `MISSING_SOURCE` with `value=None`
rather than partial sums, `SUM` is refused for rates/ratios/stocks, and
`SOURCE_DEFINED` yields `AGGREGATION_NOT_DEFINED`. `year_to_period()` maps source
year labels onto canonical periods (including fiscal `start_year` labels).

Source adapters (`world_bank`, `imf` for WEO and IFS, `fred`, `file_drop`) follow
the contract in `adapters/base.py`: discover → fetch → immutable content-addressed
snapshot (`data/bronze/snapshots/<source_id>/<sha256><ext>` plus a metadata
sidecar under `metadata/source_registry/snapshots/`) → parse → normalize into
`NormalizedObservation` candidates. Numeric coercion explicitly handles
Arabic-Indic/Persian digits, thousands/decimal separators, accounting negatives,
and missing tokens; missing values stay missing with an explicit missingness code.
FRED credentials are read from `FRED_API_KEY`, never logged, and redacted from
snapshot metadata. CSV and XLSX manual file drops support bilingual column aliases,
configurable header rows, sheets, and fiscal-year labels; file-drop specs are
disabled templates until real files are placed in `data/incoming/<source_id>/`.

## Data sources and licensing

Tier 1 automated sources: World Bank WDI, IMF WEO, IMF IFS/DataMapper, FRED.
Tier 2/3 pluggable or file-drop sources: Central Bank of Egypt, CAPMAS, Ministry
of Finance, BIS, UN Comtrade. Every adapter records source URL,
retrieval timestamp, license/terms URL where known, attribution requirements,
redistribution status, and raw snapshot checksum. Public accessibility is not
treated as unrestricted redistribution. No API key is ever committed.

## Internal documents

The detailed specification (`docs/`) and pre-platform material (`legacy/`) are
kept locally and are excluded from version control via `.gitignore`.
