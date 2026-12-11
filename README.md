# alpha-eval

A framework for evaluating LLM agents and workflows on quantitative alpha research. An agent gets
in-sample US equity data and submits a predictor. The harness scores that predictor day by day on
held-out data it never saw.

## Status

- [x] Raw ingestion from Massive (`alpha_eval/ingest.py`)
- [x] Point-in-time security panel with total returns and targets (`alpha_eval/panel.py`)
- [x] Point-in-time event tables: fundamentals, earnings, news, short interest (`alpha_eval/events.py`)
- [ ] Task builder: anonymization and in-sample/holdout splits
- [ ] Submission interface and a day-by-day scorer that enforces point-in-time access
- [ ] Baseline submissions and contamination probes
- [ ] Runner for Claude Code configurations

## Rebuilding the data

```
uv sync
uv run python -m alpha_eval.ingest          # ~30 min, resumable; needs MASSIVE_API_KEY in .env
uv run python -m alpha_eval.panel           # ~5 min, needs ~16 GB RAM
uv run python -m alpha_eval.events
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
- `fundamentals.parquet`: income statement, balance sheet and cash flow by (cik, period_end,
  timeframe). Massive's `filing_date` is the latest filing that contained the period, often a
  restated comparative a year later. Instead, `public_date` is the original 10-K/10-Q/20-F/40-F
  date from the SEC filings index (99% matched, median 40 days after period end). Values are
  as last reported, so restatements are a small residual look-ahead.
- `earnings.parquet`: Benzinga actuals, estimates and surprises, dense from mid-2012. Releases with
  an unknown time are treated as after the close.
- `news.parquet`: Benzinga headline and teaser, one row per (article, ticker), 2009-04 onward,
  about 3M articles. Article bodies are not downloaded.
- `short_interest.parquet`: from 2017-12. Usable 9 days after settlement, to allow for FINRA's
  publication lag.
- `benchmarks.parquet`: SPY, QQQ, IWM, the sector SPDRs, rates and commodity ETFs.

## Known limitations

- Delisting returns are missing: a target is null once a security stops trading.
- No sector classification yet. Massive's historical SIC codes are unreliable.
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
