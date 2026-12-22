# Egypt Macroeconomics Data Platform

A reproducible, local-first data platform for Egypt macroeconomic analysis.

The platform ingests observations from authoritative public sources (World Bank WDI,
IMF WEO, IMF IFS, FRED, MPED official national accounts / public investment /
governorate accounts, plus manual CBE / CAPMAS / Ministry of Finance files),
preserves immutable raw snapshots and vintage history, normalizes observations into
a common time-series model, computes derived macroeconomic KPIs, and serves
validated Gold datasets through versioned DuckDB builds to a read-only Streamlit
dashboard.

**Stack:** Python 3.10+ · Polars · PyArrow · DuckDB · Streamlit + Plotly · pure DuckDB
SQL runner. No dbt, no distributed infrastructure, no fragile PDF scraping in the
MVP; MPED data comes from the same JSON report endpoints its public analytics pages
call.

## Phase status

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, scope, architecture, core primitives | ✅ Complete |
| 2 | Source catalog, precedence, fiscal-year alignment, indicator YAML, adapters | ✅ Complete |
| 3 | Medallion schemas, DuckDB DDL, atomic publish, KPI engine | ✅ Complete |
| 4 | Data quality, revisions, coverage badges, edge cases | ✅ Complete |
| 5 | Streamlit UX, pure-SQL runner CLI, roadmap & acceptance checklist | ✅ Complete |
| 6 | MPED official accounts adapter, dimensional Gold mart and explorer | ✅ Complete |

## Architecture

```mermaid
flowchart LR
    A[External Sources] --> B[Source Adapters]
    C[data/incoming] --> D[Incoming Registration]
    B --> D
    D --> E[Immutable Bronze Snapshots]
    E --> F[Bronze Normalization]
    F --> G[Silver Canonical Observations]
    E --> P[MPED Dimensional Mart]
    G --> H[Gold Macroeconomic Marts]
    P --> H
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
- **Gold** — analytical marts (`macro_series`, `kpi_macro`, coverage, revisions,
  relationships, conflicts, FX regimes) plus the dedicated MPED dimensional mart
  `mped_series`, stored as directory-based Parquet datasets and loaded into a
  versioned DuckDB.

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
- **MPED official accounts.** Every MPED dropdown dimension is expanded to
  explicit IDs (the `-1` "select all" sentinel is never sent). `YYYY/YYYY` labels
  map to the platform fiscal year (`FY2024` = `2023-07-01 .. 2024-06-30`) and
  fiscal quarters; current and constant prices stay separate. Raw `source_unit`
  and `indicator_label` are preserved alongside canonical `unit` and an explicit
  `scale_factor`; `N/A` / invalid cells stay `MISSING_SOURCE` /
  `INVALID_SOURCE_VALUE` with `value=None`; `is_forecast` is
  `period_end > vintage_date`. Latest vintage wins per full series/period key.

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
│   ├── sql_runner.py       # deterministic pure-DuckDB SQL DAG runner + checksums
│   ├── adapters/           # base contract, snapshot store, WDI/WEO/IFS/FRED/MPED/file-drop
│   ├── pipeline/           # ingest / transform / validate / publish (Phase 3)
│   ├── dq/                 # checks and revisions (Phase 4)
│   ├── dashboard/          # read-only data access, filters, analytics, charts, UI helpers
│   └── cli.py              # python -m egypt_macro.cli (Phase 5)
├── sql/                    # numbered stages: 00_bootstrap, 10_bronze, 20_silver,
│                           #                 30_gold, 90_validation
├── data/
│   ├── incoming/           # manual file drops (ignored by git)
│   ├── bronze/             # snapshots/, observations_raw/, snapshot_registry/
│   ├── silver/             # indicator_observations/ (Parquet dataset)
│   └── gold/               # macro_series/, kpi_macro/, coverage/, revisions/,
│                           # rebase_events/, source_conflicts/, fx_regimes/,
│                           # relationships/correlations/, relationships/rolling/,
│                           # mped_series/
├── warehouse/              # staging/ builds and published/ versioned DuckDBs
├── metadata/               # ingestion_runs/, source_registry/, dq_results/, pipeline_runs/
├── dashboard/              # Streamlit entrypoint app.py, pages/, components/ (Phase 5)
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

`config/indicators/*.yaml` defines a 149-indicator catalog spanning GDP and
national accounts, growth and prices, external sector, fiscal, financial and
monetary, labor and society, and demographics, with a single indicator-specific
`source_priority` per indicator. `silver.source_precedence` is generated from
those lists (`IndicatorCatalog.precedence_rows()`), so losing sources are never
discarded. Cross-file validation rejects unknown sources, duplicate codes,
invalid frequency/basis pairs, formula cycles, unit-incompatible formulas, and
mismatched real-interest-rate wiring; missing coverage (for example the
not-yet-connected `FOREIGN_RESERVES_USD` in the live snapshot) is reported as a
warning. Catalog indicators with formulas are derived analytics and are not
materialized into `gold.macro_series`/`gold.kpi_macro`; source-backed
indicators flow through Silver/Gold. IMF WEO fiscal mappings use
`FISCAL_YEAR` with end-year labels, WEO projections are explicit
`is_forecast=true` rows, and every mapped source appears in the indicator's
`source_priority`.

`egypt_macro.align.aggregate_to_annual()` rolls monthly/quarterly observations into
calendar or Egypt fiscal years using an explicit rule (`SUM`, `AVERAGE`,
`PERIOD_END`, `FIRST`). Incomplete years produce `MISSING_SOURCE` with `value=None`
rather than partial sums, `SUM` is refused for rates/ratios/stocks, and
`SOURCE_DEFINED` yields `AGGREGATION_NOT_DEFINED`. `year_to_period()` maps source
year labels onto canonical periods (including fiscal `start_year` labels).

Source adapters (`world_bank`, `imf` for WEO and IFS, `fred`, `mped`, `file_drop`)
follow the contract in `adapters/base.py`: discover → fetch → immutable
content-addressed snapshot (`data/bronze/snapshots/<source_id>/<sha256><ext>`
plus a metadata sidecar under `metadata/source_registry/snapshots/`) → parse →
normalize into `NormalizedObservation` candidates. Numeric coercion explicitly
handles Arabic-Indic/Persian digits, thousands/decimal separators, accounting
negatives, and missing tokens; missing values stay missing with an explicit
missingness code. FRED credentials are read from `FRED_API_KEY`, never logged,
and redacted from snapshot metadata. CSV and XLSX manual file drops support
bilingual column aliases, configurable header rows, sheets, and fiscal-year
labels; file-drop specs are disabled templates until real files are placed in
`data/incoming/<source_id>/`.

`mped` is a dedicated Tier 1 adapter for the Ministry of Planning and Economic
Development's public analytics pages. It loads the filter option trees embedded
in `/GrossDomestic`, `/Investment` and `/Governorate`, expands every dropdown to
explicit IDs and posts the browser-equivalent AJAX report forms (with a
1 request/second rate limit and retries). Discovery yields 13 resources covering
expenditure GDP at current and constant prices (annual and quarterly), GDP by
activity, real GDP growth, real sector growth, public investment (annual and
quarterly) and governorate GDP for every available year, quarter and dimension.
MPED rows bypass the catalog indicator mappings via synthetic `SourceMapping`
records and are written straight into `gold.mped_series` from immutable MPED
Bronze snapshots; overlapping vintages resolve to the latest
`(vintage_date, retrieved_at, snapshot_hash)` for each
`(series_code, freq, calendar_basis, period_start, period_end, is_forecast)`.
The MPED source has no catalog mapping dependency, so
`python -m egypt_macro.cli ingest --source mped` works standalone.

## Medallion schemas, SQL DAG and KPI engine (Phase 3)

`sql/` holds the deterministic DuckDB DDL and transformations, executed by
`egypt_macro.sql_runner` in stage order `00_bootstrap → 10_bronze → 20_silver →
30_gold → 90_validation`. Scripts are ordered by `(stage_order, numeric_prefix,
POSIX path)`; duplicate numeric prefixes are rejected *per stage folder*;
checksums are recorded in `ops.sql_script_runs`; execution fails fast on the
first SQL error.

- **Bronze** — `snapshot_registry` and `observations_raw` tables plus provenance
  views; immutable snapshots stay content-addressed on disk and are also
  mirrored into directory-based Parquet datasets (`data/bronze/`).
- **Silver** — canonical `indicator_observations` with `is_current` resolved
  **per source** (latest `vintage_date`, then `snapshot_hash`, then
  `observation_id`); all vintages remain in `silver.v_all_vintages`. Global
  preferred selection (`silver.v_current_observations`) applies
  `silver.source_precedence` (generated from indicator `source_priority`)
  without deleting losing sources.
- **Gold** — `macro_series` and `kpi_macro` keyed by full time identity
  (`freq`, `period_end`, `calendar_basis`, `is_forecast`, with `fiscal_year`
  only on fiscal rows); `coverage`; and pairwise-complete relationship outputs
  (`relationship_correlations`, `relationship_rolling_correlations` for
  windows 3 and 5; no interpolation). Derived KPIs include GDP per capita,
  trade balance/openness, FDI and remittances ratios, and both real-rate
  measures: the primary `real_interest_rate = nominal_interest_rate -
  inflation` and the separately labelled `exact_ex_post_real_rate =
  ((1 + nominal/100) / (1 + inflation/100) - 1) * 100`.
- **MPED Gold mart** — `gold.mped_series` stores long, provenance-rich MPED
  accounts keyed by
  `(series_code, freq, calendar_basis, period_start, period_end, is_forecast)`
  across six datasets: `gross_domestic_expenditure` (`gdp_expenditure`),
  `gross_domestic_activity` (`gva_at_factor_cost`), `gross_domestic_growth`
  (`real_gdp_growth`), `gross_domestic_sector_growth` (`real_gva_growth`),
  `investment` (`public_investment`) and `governorate` (`governorate_gdp`). Rows
  carry `price_basis`, `metric`, `sector`, `governorate`, `region`, canonical
  `unit`, raw `source_unit`, `scale_factor`, `value`, `is_forecast`, `base_year`,
  `vintage_date`, `snapshot_hash`, `source_id`, `indicator_label`,
  `source_column_name`, `missingness_code` and `source_period`. Validation adds
  seven MPED assertions (primary key, period validity, forecast flag,
  missingness, units, provenance, dimensions) to `sql/90_validation/`.
- **Parquet layout** — Silver, Gold macro and Gold KPI datasets are
  Hive-partitioned (`source_id/freq/year` and `freq/calendar_basis/year`);
  every dataset is a directory with part files, including
  `data/gold/mped_series/`.
- **Validation & atomic publish** — `pipeline.validate` rebuilds a fresh
  DuckDB from persisted Parquet, runs the `90_validation` assertions and writes
  `metadata/dq_results/<run_id>.json` + `latest.json`. `pipeline.publish`
  builds `warehouse/staging/build_<run_id>.duckdb`, runs validation again and
  blocks on failure without touching the manifest, builds
  `warehouse/published/macro_<run_id>.duckdb` from validated Gold Parquet,
  verifies a read-only open, then atomically swaps only
  `warehouse/current.json`. Published versions are never overwritten; old
  versions are pruned best-effort and the version referenced by the manifest
  is never deleted.

## Data quality, revisions and edge cases (Phase 4)

- **Coverage & freshness** — `gold.coverage` is computed per
  `(indicator_code, freq, calendar_basis)`. Expected periods use a floor-based
  month span (so a 3-year annual series is 3 periods, not 4), and the same
  formula is re-checked in validation. It reports observed/expected/gap counts,
  actual vs forecast splits, `GREEN/YELLOW/RED/GRAY` coverage badges, source
  provenance, reporting lag and a freshness badge driven by configurable
  per-frequency thresholds (`config/app.yaml`).
- **Revisions & rebasing** — `gold.revisions` diffs each source, frequency,
  basis and forecast flag across consecutive vintages, classifying changes as
  `NEGLIGIBLE/MINOR/MATERIAL/MAJOR/UNCLASSIFIED` with configurable relative
  thresholds; unchanged values and first vintages are omitted. `gold.rebase_events`
  flags `VINTAGE_REBASE`, `PERIOD_BOUNDARY_REBASE` and `SOURCE_SPLICE_REBASE`
  when `base_year` metadata changes across vintages or adjacent periods/sources.
- **Source conflicts** — `gold.source_conflicts` compares the preferred source
  against every other current source and reports disagreements that exceed both
  configured absolute and relative tolerances, never deleting losing rows.
- **FX regimes** — 15 non-overlapping analytical regimes from 1960 to the
  open-ended 2024 float are defined in `config/app.yaml`, synced into
  `silver.fx_regimes`/`gold.fx_regimes`, and validated for labels, dates,
  overlap and parity.
- **Fiscal-year edge cases** — July–June fiscal-year and fiscal-quarter identity
  and boundaries (`FY2024 Q1 = 2023-07-01..2023-09-30`) are asserted across
  Bronze/Silver/Gold, and fiscal periods are never merged with calendar periods.
- **Manual drops & metadata** — file-drop specs support multi-sheet XLSX,
  bilingual headers/aliases, and optional `base_year`; normalized observations
  preserve `source_column_name` and `base_year` through Silver and Gold.

## Pure-SQL runner CLI (Phase 5)

The pure-DuckDB pipeline can be driven one stage at a time or end-to-end with a
single propagated `run_id`:

```bash
python -m egypt_macro.cli ingest
python -m egypt_macro.cli transform
python -m egypt_macro.cli validate
python -m egypt_macro.cli publish
python -m egypt_macro.cli run
```

| Command | What it does |
|---|---|
| `ingest` | Fetch enabled Tier 1 sources (including MPED official accounts), register manual files, checksum payloads, create immutable Bronze snapshots. |
| `transform` | Execute the deterministic SQL DAG, materialize `gold.mped_series` from retained MPED snapshots, and write Silver/Gold directory-based Parquet datasets. |
| `validate` | Run DQ, coverage, source precedence, MPED mart and KPI-dependency validation; write `metadata/dq_results/<run_id>.json` and `latest.json`. |
| `publish` | Revalidate, build `macro_<run_id>.duckdb` from all Gold tables (including `gold.mped_series`), verify read-only opening and atomically swap `warehouse/current.json`. Validation failures block publish. |
| `run` | Run `ingest → transform → validate → publish` under one shared run id. |

Options `--root PATH`, `--run-id ID`, `--log-level`, and `--json` are accepted
before or after the sub-command. Ingest/run add `--vintage-date`, `--start-year`,
`--end-year` and repeatable `--source ID`; transform/validate/run add
`--as-of-date`. Transform run records and `--json` summaries include
`mped_series`; use `--source mped` to ingest only the 13 MPED resources, e.g.
`python -m egypt_macro.cli ingest --source mped --vintage-date 2026-06-01`.

```bash
python -m egypt_macro.cli run \
  --run-id demo-001 \
  --vintage-date 2026-06-01 \
  --as-of-date 2026-12-21
```

Every invocation writes a run record to `metadata/pipeline_runs/<run_id>.json`
with `run_id`, `command`, `status`, `config_version` (SHA-256 over `config/`),
`git_commit`, `started_at`, `finished_at`, `options`, per-stage
`{status, started_at, finished_at, duration_ms, summary}` entries, `error`, and
`metadata_path`. Individual commands sharing a run id merge into the same record
while preserving the earliest `started_at`. Human output prints one line per
stage (`[PASSED] ingest ...`); `--json` prints the final run record as pure JSON.
Exit codes are `0` for success, `1` for a stage/validation/publish failure, and
`2` for configuration or usage errors. Stage logs go to stderr.

## Streamlit dashboard (Phase 5)

```bash
streamlit run dashboard/app.py
```

The dashboard is strictly read-only:

1. It reads `warehouse/current.json`, validates its six required keys and
   resolves the plain `database` filename inside `warehouse/published/`.
2. It opens that versioned DuckDB with `read_only=True`, loads all ten Gold
   tables (including `gold.mped_series` when present) into memory, and closes
   the connection immediately.
3. It never writes to or replaces the active database or manifest. A missing or
   invalid manifest shows an actionable error plus the `run` command to build it.

**Global sidebar filters** (shared by every catalog page; the MPED Official
Accounts explorer uses its own tab-local filters): date range (default
`2000-01-01 → today`), frequency (annual default), calendar basis (source
default), actual/forecast/both (actual default), indicator/domain, source
resolution (preferred current default) and optional source override. When the
basis is `Source default`, the dashboard resolves exactly one deterministic
basis for the current frequency/indicator selection (ties prefer calendar) —
`CALENDAR_YEAR` and `FISCAL_YEAR` rows are never plotted together. An empty
indicator selection never falls back to all.

**Page-level slicers** (catalog pages; MPED tabs provide their own year-range
sliders): a year-range slider and an indicator
multiselect narrow the current page without changing values, provenance or
basis. Slicers can only narrow the global sidebar date range — never widen it —
and stale widget selections are pruned automatically when sidebar filters
shrink the available options. On fiscal-basis pages the year slider matches the
canonical `fiscal_year` label (so `2021` selects `FY2021`, not calendar 2021
overlapping both FY2021 and FY2022). The year slicer narrows the page context
(including latest-value cards); the indicator selector gates that page's charts
and tables. On the **Overview**, the indicator selector filters which snapshot
KPI cards render (an empty selection, or a sidebar scope with no overview
indicators, shows an explicit empty state rather than excluded cards).
**Relationships** also exposes a correlation-heatmap indicator multiselect, and
**Indicator Explorer** adds chart type, single-indicator and indexed base-year
controls.

**Pages** (header first, then consistent page slicers, KPI strip and tabbed
sections; domain pages own detailed charts and analysis tools are clearly
labelled)

- **Overview** — concise country snapshot of headline indicators grouped as
  Output & population, Prices, labor & external balances, and External flows &
  buffers (12 calendar-basis KPI cards with source/period/vintage captions),
  page slicers, navigation links to every domain page, and collapsed coverage /
  freshness and provenance panels. No trend charts or detailed tables; fiscal
  indicators stay on **Fiscal & Public Debt** because of fiscal-year basis
  separation.
- **GDP & National Accounts** — tabs **Levels & Growth** (GDP levels in USD/EGP,
  per-capita and PPP measures, real growth line and annual bars, GDP deflator),
  **Structure** (expenditure and sector composition with complete-period stacked
  charts, savings/trade ratios and sector growth) and **Comparisons & Rankings**
  (indexed GDP comparison, expenditure/sector share rankings and latest growth
  rankings). A compact **MPED official accounts — headline** section shows MPED
  GDP at market prices (current), real GDP growth and public investment honoring
  the global actual/forecast mode, with an explicit empty state and a link to
  the MPED explorer.
- **MPED Official Accounts** — dedicated read-only explorer over
  `gold.mped_series` with tab-local filters (`mped_exp_*`, `mped_prod_*`,
  `mped_inv_*`, `mped_gov_*`) and four tabs: **Expenditure GDP**,
  **Production & Growth**, **Public Investment** and **Governorate GDP**. Tabs
  provide line and indexed charts, complete-period stacked charts (expenditure
  components; investment excludes `Total Public Investments`), a
  latest-complete-period expenditure waterfall with imports explicitly
  subtracted, rankings, provenance/coverage tables and a source/coverage
  expander. The page does not inherit global sidebar filters, keeps current and
  constant prices separate, and shows an explicit empty state when no MPED rows
  are published.
- **Prices & Inflation** — tabs **Inflation History** (CPI inflation line,
  annual bars, latest caption and end-of-period inflation bars), **Price Level**
  (CPI index level) and **Distribution & Rolling** (observed-only distribution
  and full-window rolling statistics for selected CPI series). The GDP deflator
  remains on the GDP page so prices focuses on CPI indicators.
- **External Sector** — tabs **Trade & Current Account** (exports vs imports,
  current-account bars, goods/services trade composition, trade openness and
  ratio rankings), **Capital Flows & Reserves** (FDI/remittances ratios, reserve
  adequacy, indexed external flows) and **Exchange Rate & FX Regimes** (shaded
  FX regime annotations clipped to observed data, overlapping regimes listed).
- **Fiscal & Public Debt** — tabs **Headline Fiscal Balance & Debt** (balance
  and debt lines, revenue/expenditure relationship, balance bars and latest
  complete-period revenue-to-balance waterfall) and **Additional Balances &
  Ranking** (primary/cyclically adjusted balances, net debt and fiscal ranking),
  using fiscal-year identity and fiscal-year-aware page slicers.
- **Financial & Monetary** — tabs **Interest Rates** (policy/market, lending and
  deposit rates, spread, and primary nominal-minus-inflation real rate kept
  separate from the exact ex-post Fisher rate) and **Money, Credit & Rankings**
  (money/credit/private-debt ratios, broad money, latest ratio ranking and
  indexed comparison), with explicit empty states when live inputs are
  unavailable.
- **Labor & Society** — tabs **Labor Market** (unemployment by group, annual
  unemployment bars, participation/employment ratios and labor force),
  **Population & Demographics** (age structure, population size and
  urbanization) and **Health, Infrastructure & Society** (health/demographic
  indicators, access rates, society ranking and latest-value table).
- **Relationships** — analysis tool with X/Y selectors over available catalog
  and derived indicators, paired N and Pearson metrics, and tabs **Scatter &
  Time** (scatter, time-aware dual-axis view, descriptive OLS trendline and
  missingness/source-resolution diagnostics), **Correlation Heatmap**
  (pairwise-complete matrix with indicator slicer) and **Rolling Correlation**
  (full windows only), plus stored Gold relationship outputs and provenance.
- **Indicator Explorer** — analysis tool over any observed published
  indicators on one basis with chart-type switching: line, bar, stacked bar,
  stacked area, indexed comparison, latest-value ranking grouped by unit,
  distribution/histogram and pairwise-complete correlation heatmap, plus an
  observation table.

**Extended chart and analytics rules**

- Chart types include line, bar, histogram, rolling, scatter, ranking,
  stacked bar/area, indexed comparison, heatmap, waterfall and scatter with a
  descriptive OLS trendline.
- Stacked charts use only complete shared periods; indexed charts rebase to
  100 at one observed positive base period; heatmaps leave missing
  correlations blank; waterfalls require an observed value for every step;
  rankings and bars omit missing periods rather than drawing zero; OLS
  trendlines are descriptive annotations, not causal or forecasting claims.
- Forecast bars are hatched with reduced opacity; actuals remain solid and
  forecasts explicitly labelled.

**Live data coverage (verified 2026-12-22)**

Enabled live API runs (World Bank WDI, IMF WEO and FRED) ingested and
materialized 145 indicators with 4,125 `gold.macro_series` observations, 145
coverage rows and 116 `gold.kpi_macro` rows after 51 passing validation checks
and atomic publish. IMF IFS mappings remain configured and unit-tested, but the
`dataservices.imf.org` hostname was unreachable from the run environment, so
IFS data could not be live-verified. `NOMINAL_INTEREST_RATE` and
`FOREIGN_RESERVES_USD` had no live observations from the enabled APIs in that
run; the dashboard renders explicit empty states for those series and for the
nominal-dependent real-interest-rate charts rather than fabricating values.

MPED official accounts were live-verified on 2026-12-22 in an isolated project
root with `ingest --source mped --vintage-date 2026-06-01`: 13 immutable JSON
snapshots from the three MPED analytics pages produced 25,490
`gold.mped_series` rows across 1,170 series (19,352 observed, 6,138 explicit
`MISSING_SOURCE`, 190 rows marked forecast at that vintage, periods from
1981-07-01 to 2026-06-30). All 58 validation checks passed and publish built a
10-table Gold DuckDB; both the populated MPED explorer and the GDP headline
section rendered against it without errors.

**Presentation rules**

- Fiscal periods render as `FY2024` (and `FY2024 Q2`); calendar years render as
  `2024` (quarters `Q4 2024`, months `Dec 2024`).
- Actuals are solid, forecasts dashed and explicitly labelled; gaps stay
  unconnected and are never interpolated or forward-filled.
- Missing values render as `—`, never zero.
- Relationship pages join on full time identity `(period_start, period_end,
  freq, calendar_basis, fiscal_year, is_forecast)` with pairwise-complete rows.
- Primary real rate is labelled `real_interest_rate = nominal_interest_rate -
  inflation`; the exact ex-post Fisher-style rate
  `((1 + nominal/100) / (1 + inflation/100) - 1) * 100` is shown separately and
  never merged with it.
- Source, vintage date, base year and forecast flags are inspectable on cards
  and in the provenance/coverage tables.

## Roadmap

### MVP (delivered)

Tier 1 ingestion; manual CSV/XLSX; 2000–present; Bronze/Silver/Gold;
directory-based Parquet datasets; DuckDB serving; current-vintage resolution;
revision tracking; core KPIs; DQ; coverage badges; read-only Streamlit;
atomic publishing; pure-SQL runner CLI; MPED official accounts dimensional mart
and explorer.

### V1.1

- richer CBE adapter;
- CAPMAS structured files;
- IMF IFS expansion;
- more monthly indicators;
- event/regime annotations;
- downloadable datasets.

### V2

- 1960–present archival mode;
- UN Comtrade;
- BIS;
- forecast-vintage analysis;
- historical forecast accuracy;
- structural-break detection;
- scenario analysis.

### Explicit non-goals

Not MVP: dbt; Airflow; Spark; Kafka; Kubernetes; a cloud warehouse; fragile PDF
scraping; automated causal inference; ML forecasting as a core dependency.

## Production acceptance checklist

### Architecture

- [x] `data/incoming/` exists.
- [x] `data/bronze/snapshots/` exists.
- [x] Bronze/Silver/Gold use directory-based Parquet datasets.
- [x] `sql/` has numbered stages.
- [x] No dbt dependency.
- [x] SQL runner is deterministic.
- [x] SQL path normalization uses POSIX paths.
- [x] Duplicate prefixes are checked per stage.

### Ingestion

- [x] WDI works.
- [x] IMF WEO works.
- [x] IMF IFS/DataMapper adapter exists (supplementary).
- [x] FRED works when configured.
- [x] MPED official accounts work across all three pages and 13 resources.
- [x] MPED dropdown dimensions are expanded to explicit IDs (never `-1`).
- [x] Manual CSV/XLSX works.
- [x] Retries/rate limits work.
- [x] SHA-256 hashes are recorded.
- [x] API secrets are externalized.

### Medallion

- [x] Bronze is immutable.
- [x] Silver contains observation identity.
- [x] Silver contains vintage identity.
- [x] `calendar_basis` is mandatory.
- [x] `is_forecast` is mandatory.
- [x] `is_current` means latest valid source-local vintage.
- [x] Global preferred resolution is separate.
- [x] Gold preserves `calendar_basis`.
- [x] Gold preserves `is_forecast`.
- [x] `gold.mped_series` preserves MPED dimensions, raw/canonical units, scale, base year and provenance.
- [x] Parquet is independently queryable.

### Time-series correctness

- [x] Completeness is per `(indicator_code, freq, calendar_basis)`.
- [x] Max gaps are per `(indicator_code, freq, calendar_basis)`.
- [x] Reporting lag is per `(indicator_code, freq, calendar_basis)`.
- [x] No blind interpolation.
- [x] No blind forward-fill.
- [x] FY periods retain exact dates.
- [x] CY/FY series never join on year alone.
- [x] GDP rebasing is flagged.
- [x] FX regime metadata is available.

### Indicator completeness

- [x] Population exists in MVP.
- [x] Nominal interest rate exists in MVP.
- [x] Real interest rate has explicit dependencies.
- [x] GDP per capita dependency is validated.
- [x] Real-rate nominal indicator is configurable.

### Resolution and revisions

- [x] Source-local current vintage is deterministic.
- [x] Global source precedence is deterministic.
- [x] Losing source observations remain preserved.
- [x] Forecasts remain separate.
- [x] Revisions are diffed.
- [x] Conflicts are surfaced.

### KPI correctness

- [x] GDP growth is correct.
- [x] Inflation is correct.
- [x] GDP per capita is correct.
- [x] Trade balance is correct.
- [x] Trade openness is correct.
- [x] Fiscal balance sign convention is documented.
- [x] Debt-to-GDP is correct.
- [x] FDI/remittance ratios use compatible denominators.
- [x] Primary Real Interest Rate = nominal interest rate − inflation.
- [x] Exact Fisher-style rate is separately labeled.

### DuckDB publishing

- [x] Staging DB uses `build_<run_id>.duckdb`.
- [x] Validation occurs before publish.
- [x] Published DB is versioned.
- [x] Only `current.json` is atomically replaced.
- [x] Streamlit uses `read_only=True`.
- [x] Active DB is never overwritten.
- [x] Windows file-lock behavior is tested.
- [x] Previous published versions remain usable.

### Dashboard

- [x] Overview loads.
- [x] Frequency filter works.
- [x] Calendar/fiscal filter works.
- [x] Actual/forecast/both works.
- [x] Coverage badges work.
- [x] FY2024 renders as FY2024.
- [x] CY2024 renders as 2024.
- [x] Source/vintage information is inspectable.
- [x] Relationship page reports paired N.
- [x] Missing values are never fabricated.
- [x] Page-level year and indicator slicers work on every page and never widen global filters.
- [x] Fiscal-year slicer selects by canonical `fiscal_year` without mixing FY/CY.
- [x] GDP, Prices, Financial, Labor & Society and Indicator Explorer pages load and respond to slicers.
- [x] Overview shows grouped snapshot KPI cards with no detailed charts and links to every page.
- [x] Bar, ranking, stacked, indexed, heatmap, waterfall and scatter-trendline charts follow completeness and forecast rules.
- [x] MPED headline section and MPED Official Accounts explorer load in empty and populated states.

### Reproducibility

- [x] Clean rebuild works from retained raw snapshots.
- [x] SQL checksums are recorded.
- [x] Config version is recorded.
- [x] Git commit is recorded.
- [x] Run ID propagates through all stages.
- [x] Previous DuckDB is not required to rebuild.
- [x] Final Gold Parquet can be rebuilt independently.

## Definition of Done (clean machine)

The MVP is complete when a clean machine can:

1. Install the Python environment (`python -m venv .venv`, `pip install -e ".[dev]"`).
2. Configure credentials where required (`FRED_API_KEY` in `.env`; manual files in `data/incoming/`).
3. Run ingestion (`python -m egypt_macro.cli ingest`).
4. Create immutable Bronze snapshots.
5. Generate Silver Parquet datasets (`python -m egypt_macro.cli transform`).
6. Generate Gold Parquet datasets.
7. Validate time-series identity, source resolution, revisions and DQ (`python -m egypt_macro.cli validate`).
8. Build a versioned DuckDB (`python -m egypt_macro.cli publish`).
9. Publish it through an atomic manifest update.
10. Launch Streamlit in read-only mode (`streamlit run dashboard/app.py`).
11. Explore Egypt macroeconomic indicators from 2000–present.
12. Distinguish calendar and fiscal periods.
13. Distinguish actuals and forecasts.
14. Inspect source precedence and historical vintages.
15. Rebuild the same analytical state from retained raw inputs.

The platform prioritizes **correctness, provenance, period-basis discipline, and
reproducibility over maximum source count**. A smaller set of well-modeled,
auditable series is preferable to a large collection of fragile scraped
indicators.

## Data sources and licensing

Tier 1 automated sources: World Bank WDI, IMF WEO, IMF IFS/DataMapper, FRED,
MPED official accounts. Tier 2/3 pluggable or file-drop sources: Central Bank of
Egypt, CAPMAS, Ministry of Finance, BIS, UN Comtrade. Every adapter records source URL,
retrieval timestamp, license/terms URL where known, attribution requirements,
redistribution status, and raw snapshot checksum. Public accessibility is not
treated as unrestricted redistribution. No API key is ever committed.

## Internal documents

The detailed specification (`docs/`) and pre-platform material (`legacy/`) are
kept locally and are excluded from version control via `.gitignore`.
