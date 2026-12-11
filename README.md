# alpha-eval

A framework for evaluating LLM agents and workflows on quantitative alpha research. An agent gets
in-sample US equity data and submits a predictor. The harness scores that predictor day by day on
held-out data it never saw.

## Status

- [x] Raw ingestion from Massive (`alpha_eval/ingest.py`)
- [x] Point-in-time security panel with total returns and targets (`alpha_eval/panel.py`)
- [x] Point-in-time event tables: earnings, news, short interest (`alpha_eval/events.py`)
- [x] Point-in-time fundamentals and SIC industries from SEC EDGAR (`alpha_eval/sec.py`)
- [x] Task builder: anonymization and in-sample/holdout splits (`alpha_eval/task.py`)
- [x] Submission interface and a day-by-day scorer that enforces point-in-time access (`alpha_eval/harness/`)
- [x] Baselines: random, 5-day reversal, 12-1 momentum (`baselines/`)
- [ ] Agent task package (instructions, local backtest tool) and a runner for Claude Code configurations
- [ ] Contamination probes

## Rebuilding the data

```
uv sync
uv run python -m alpha_eval.ingest          # ~30 min, resumable; needs MASSIVE_API_KEY in .env
uv run python -m alpha_eval.panel           # ~5 min, needs ~16 GB RAM
uv run python -m alpha_eval.events
uv run python -m alpha_eval.ingest sec_bulk # needs SEC_USER_AGENT="<app> <contact email>" in .env
uv run python -m alpha_eval.sec
uv run python -m alpha_eval.task build --task-id t1 --salt <secret>
```

The agent environment that runs submissions is separate from the project environment, so
submission code cannot import `alpha_eval` or learn where the hidden data lives:

```
uv venv envs/agent --python 3.12
uv pip install --python envs/agent/Scripts/python.exe numpy pandas polars pyarrow scipy scikit-learn lightgbm statsmodels
```

## Timing convention

All tables share one rule. The decision for as-of date `t` is made before the open of the next
trading day and executed at that day's VWAP. Information is usable at `t` if it was public before
09:30 ET on the next trading day. Each event row carries `asof_date`, the first `t` at which it may
be used.

| Target | Definition | Notes |
|---|---|---|
| `fwd_vv_1` (primary) | VWAP(t+1) → VWAP(t+2) | Executable and robust to bid-ask bounce |
| `fwd_vv_5` | VWAP(t+1) → VWAP(t+6) | |
| `fwd_cc_1` | close(t) → close(t+1) | Classic academic target. Optimistic. |

## Data layer (`data/clean/`)

- `panel/<year>.parquet`: one row per (date, security_id), 2003-09 to present, 40.6M rows, 27.5k
  securities.
  - **Contents:** unadjusted OHLC, VWAP and volume; split and dividend events; total returns
    `ret_cc`, `ret_co`, `ret_oc` and `ret_vv`; `adv20`; `liq_rank`; the targets above.
  - **No survivorship bias:** delisted securities are included, because bars come from the
    market-wide daily snapshot.
  - **Security IDs:** composite FIGI, falling back to share-class FIGI and then CIK+ticker. IDs
    stay stable through renames such as FB→META.
  - **Types:** inferred where Massive's historical type is missing (about a third of listings
    before 2017), using the same entity's other snapshots, the current listing and naming
    conventions.
  - **Universe:** `liq_rank` ranks common stocks with close ≥ $2 by 20-day average dollar volume
    (`adv20`). Use `liq_rank <= 1000` or `<= 3000`.
- `fundamentals_sec.parquet`: about 40 standardized line items from SEC XBRL company facts. Each
  row is one (cik, period_end, Q or FY) with values *as first filed* and the filing date. Quarterly
  flows reported only year-to-date (most cash flows) are differenced into discrete quarters.
  Includes companies that later delisted. Coverage of the top-1,000 universe is about 88–93% from
  2011; XBRL was still phasing in during 2010. Revenue is about 72% filled, because banks and
  insurers use other tags.
- `sic.parquet`: SEC SIC industry per CIK. These are current values, not point-in-time, but they
  rarely change.
- `fundamentals.parquet` (Massive, **not used**; see findings below).
- `earnings.parquet`: Benzinga actuals, estimates and surprises, dense from mid-2012. Releases with
  an unknown time are treated as after the close.
- `news.parquet`: Benzinga headline and teaser, one row per (article, ticker), 2009-04 onward,
  about 3M articles. Article bodies are not downloaded.
- `short_interest.parquet`: from 2017-12. Usable 9 days after settlement, to allow for FINRA's
  publication lag.
- `benchmarks.parquet`: SPY, QQQ, IWM, the sector SPDRs, rates and commodity ETFs.

## Task datasets (`alpha_eval/task.py`)

A task applies one secret salt to the clean data. It produces an anonymized, point-in-time dataset
at `data/tasks/<id>/full/`, which the scorer uses and agents never see. An agent's bundle is that
dataset cut off at a date, with any target whose horizon crosses the cutoff nulled.

- Stock IDs are random per task. Ticker, name, CIK and FIGI are removed.
- Dollar amounts and share counts are multiplied by a secret per-firm constant in [¼, 4]. Ratios,
  per-share values and growth rates stay exact; true size is given as `mcap_pct`.
- News headlines have company names and tickers replaced by `<CO>` (about 66% of headlines contain
  at least one).
- A stock's rows start once it ranks in the top 5,000 by liquidity. Its older events are delivered
  then (`avail_date`).
- Benzinga EPS is converted back to the share terms in force on its `asof_date`. Benzinga restates
  it in today's terms, which would reveal future splits. SEC values are as filed, so they need no
  conversion.
- Market cap uses the filing's cover-page share count, adjusted for later splits.
- XBRL accession numbers are dropped, because they embed the filer's CIK.
- `securities.parquet` gives each stock its 2-digit SIC industry and SIC division.

## Data-quality findings

- **Massive fundamentals are survivorship-biased.** In 2010, among top-1,000 stocks, 98.5% of
  companies still alive today have fundamentals, against 20% of those that later delisted. They
  are also restated, and split-adjusted to today. They have been replaced with SEC XBRL. With SEC
  data, coverage in 2013–2022 is 82–88% for companies that later delisted against 93–94% for
  survivors. Part of the remaining gap is genuine, because failing companies often file late.
- Benzinga earnings EPS is split-adjusted to today; the task builder corrects it.

## Known limitations

- Delisting returns are missing: a target is null once a security stops trading.
- Massive changed its daily-bar definition on 2026-12-07 to cover 21:00 ET the prior evening
  through 20:00 ET. Check VWAP comparability for dates after that.
- Benzinga analyst ratings and guidance are not in the current plan.

## Sanity checks passed

- SPY yearly total returns match published figures: 2008 −36.8%, 2013 +32.3%, 2022 −18.2%.
- Split days are continuous for AAPL, TSLA and NVDA.
- Release timing is correct: AAPL's Q1 FY2010 10-Q is dated 2010-01-25, and its after-close
  earnings on 2015-10-27 count as of that day.
- Factor calibration on the top 1,000 by liquidity, 2003–2026:
  - 1-day reversal → `fwd_vv_1`: mean daily IC 0.017, annualized ICIR 1.7.
  - 12-1 momentum → `fwd_vv_5`: mean daily IC 0.019, with negative IC in 2009, 2016 and 2021.
- Scorer calibration on the development holdout (2020-01 to 2026-06, top 1,000), via the full
  day-by-day harness:

| Baseline | Mean IC | t-stat | Factor-neutral IC | Long-short Sharpe, gross / net (5 bp) |
|---|---|---|---|---|
| Random | −0.0009 | −1.2 | −0.0009 | −0.4 / −8.2 |
| 5-day reversal | 0.0147 | 3.0 | −0.0046 | 1.24 / 0.61 |
| 12-1 momentum | 0.0211 | 3.4 | 0.0012 | 0.66 / 0.58 |
