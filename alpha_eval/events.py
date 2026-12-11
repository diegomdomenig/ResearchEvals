"""Point-in-time event tables: fundamentals, earnings, news, short interest.

Timing convention (shared with the task/scorer):
  The decision for as-of date t is made before the open of the next trading
  day t+1 and is executed at VWAP on t+1. So information is usable at t if it
  became public before 09:30 ET on the next trading day after t.
  Every event row carries `asof_date` = the first trading day t at which it is usable.

Outputs in data/clean/:
  fundamentals.parquet   one row per (cik, period_end, timeframe) with all statement
                         fields, original filing date, and asof_date
  earnings.parquet       Benzinga earnings (actuals, estimates, surprises) with asof_date
  news.parquet           one row per (article, ticker) with asof_date
  short_interest.parquet with asof_date (settlement + publication lag)

Usage: uv run python -m alpha_eval.events
"""
from __future__ import annotations

import polars as pl

from .config import CLEAN, read_raw

ET = "America/New_York"
OPEN_CUTOFF = "9h30m"


def trading_days() -> pl.Series:
    return pl.read_parquet(CLEAN / "trading_days.parquet")["date"].sort()


def asof_from_timestamp(ts_et: pl.Expr, tdays: pl.Series, df: pl.DataFrame) -> pl.DataFrame:
    """asof_date = last trading day t with ts < 09:30 ET on next_tday(t)
                 = last trading day <= date(ts - 9h30m)."""
    cal = pl.DataFrame({"asof_date": tdays}).sort("asof_date")
    df = df.with_columns((ts_et - pl.duration(hours=9, minutes=30)).dt.date().alias("_k")).sort("_k")
    return df.join_asof(cal, left_on="_k", right_on="asof_date", strategy="backward").drop("_k")


def asof_from_date(date_col: str, tdays: pl.Series, df: pl.DataFrame) -> pl.DataFrame:
    """For date-only events published at/after the close of `date`: usable at the
    last trading day <= date (i.e. before the next open)."""
    cal = pl.DataFrame({"asof_date": tdays}).sort("asof_date")
    return df.sort(date_col).join_asof(cal, left_on=date_col, right_on="asof_date", strategy="backward")


# ---------------------------------------------------------------- fundamentals

FILING_FORMS = ["10-K", "10-Q", "20-F", "40-F"]
MAX_FILING_LAG_DAYS = 150
FALLBACK_LAG_DAYS = 120


def build_fundamentals(tdays: pl.Series) -> pl.DataFrame:
    keys = ["cik", "period_end", "timeframe", "fiscal_year", "fiscal_quarter"]
    stmts = []
    for name in ["income-statements", "balance-sheets", "cash-flow-statements"]:
        d = read_raw(f"fundamentals/{name}/*.parquet")
        d = d.with_columns(pl.col("period_end").str.to_date(), pl.col("filing_date").str.to_date().alias("api_filing_date"))
        # Duplicates: keep the most recent filing's values.
        d = d.sort("api_filing_date").unique(["cik", "period_end", "timeframe"], keep="last")
        d = d.drop("filing_date")
        stmts.append((name, d))
    # Outer-merge statements on keys; income has TTM, balance has none.
    base = stmts[0][1]
    for name, d in stmts[1:]:
        dup = [c for c in d.columns if c in base.columns and c not in keys]
        d = d.rename({c: f"{c}__{name.split('-')[0]}" for c in dup})
        base = base.join(d, on=keys, how="full", coalesce=True)
    base = base.with_columns(
        pl.min_horizontal([c for c in base.columns if c.startswith("api_filing_date")]).alias("api_filing_date"),
        pl.coalesce([c for c in base.columns if c.startswith("tickers")]).alias("tickers"),
    ).drop([c for c in base.columns if (c.startswith("api_filing_date__") or c.startswith("tickers__"))])

    # Original filing date: the first periodic report by the same CIK filed after period_end.
    f = read_raw("filings/*/*.parquet")
    f = (f.filter(pl.col("form_type").is_in(FILING_FORMS))
          .select("cik", pl.col("filing_date").str.to_date().alias("orig_filing_date"))
          .unique().sort("orig_filing_date"))
    base = base.with_columns((pl.col("period_end") + pl.duration(days=1)).alias("_after")).sort("_after")
    base = base.join_asof(f, left_on="_after", right_on="orig_filing_date", by="cik", strategy="forward")
    lag = (pl.col("orig_filing_date") - pl.col("period_end")).dt.total_days()
    api_lag = (pl.col("api_filing_date") - pl.col("period_end")).dt.total_days()
    base = base.with_columns(
        pl.when(lag <= MAX_FILING_LAG_DAYS).then(pl.col("orig_filing_date"))
          .when(api_lag <= MAX_FILING_LAG_DAYS).then(pl.col("api_filing_date"))
          .otherwise(pl.col("period_end") + pl.duration(days=FALLBACK_LAG_DAYS)).alias("public_date"),
        pl.when(lag <= MAX_FILING_LAG_DAYS).then(pl.lit("sec_index"))
          .when(api_lag <= MAX_FILING_LAG_DAYS).then(pl.lit("api_filing_date"))
          .otherwise(pl.lit("fallback_lag")).alias("public_date_source"),
    ).drop("_after", "orig_filing_date")
    # EDGAR filings can land after the close; usable from the trading day on/after the filing date.
    cal = pl.DataFrame({"asof_date": tdays}).sort("asof_date")
    base = base.sort("public_date").join_asof(cal, left_on="public_date", right_on="asof_date", strategy="forward")
    return base.sort("cik", "period_end", "timeframe")


# ---------------------------------------------------------------- earnings

def build_earnings(tdays: pl.Series) -> pl.DataFrame:
    e = read_raw("earnings/*.parquet")
    e = e.with_columns(
        pl.col("date").str.to_date(),
        pl.col("time").fill_null("00:00:00"),
    )
    # Unknown time (00:00:00) is treated as after the close, the conservative choice.
    t = pl.when(pl.col("time") == "00:00:00").then(pl.lit("16:00:00")).otherwise(pl.col("time"))
    ts = (pl.col("date").cast(pl.String) + " " + t).str.to_datetime("%Y-%m-%d %H:%M:%S").dt.replace_time_zone(ET, ambiguous="earliest", non_existent="null")
    e = e.with_columns(ts.alias("announce_ts_et"))
    e = asof_from_timestamp(pl.col("announce_ts_et"), tdays, e)
    # Only reported results (actual_eps present) are events; projected dates are calendar info.
    return e.sort("asof_date", "ticker")


# ---------------------------------------------------------------- news

def build_news(tdays: pl.Series) -> pl.DataFrame:
    n = read_raw("news/*.parquet")
    n = n.with_columns(
        pl.col("published").str.to_datetime(time_zone="UTC").dt.convert_time_zone(ET).alias("published_et"),
    )
    n = asof_from_timestamp(pl.col("published_et"), tdays, n)
    n = n.with_columns(pl.col("tickers").list.len().alias("n_tickers"))
    keep = ["benzinga_id", "published_et", "asof_date", "title", "teaser", "author", "channels", "tags", "n_tickers", "tickers"]
    n = n.select([c for c in keep if c in n.columns])
    return n.explode("tickers").rename({"tickers": "ticker"}).filter(pl.col("ticker").is_not_null())


# ---------------------------------------------------------------- short interest

SHORT_INTEREST_PUBLICATION_LAG_DAYS = 9   # FINRA publishes ~7 business days after settlement


def build_short_interest(tdays: pl.Series) -> pl.DataFrame:
    s = read_raw("short_interest/*.parquet")
    s = s.with_columns(pl.col("settlement_date").str.to_date())
    s = s.with_columns((pl.col("settlement_date") + pl.duration(days=SHORT_INTEREST_PUBLICATION_LAG_DAYS)).alias("public_date"))
    cal = pl.DataFrame({"asof_date": tdays}).sort("asof_date")
    return s.sort("public_date").join_asof(cal, left_on="public_date", right_on="asof_date", strategy="forward")


def build() -> None:
    tdays = trading_days()
    CLEAN.mkdir(parents=True, exist_ok=True)
    for name, fn in [("fundamentals", build_fundamentals), ("earnings", build_earnings),
                     ("short_interest", build_short_interest), ("news", build_news)]:
        df = fn(tdays)
        df.write_parquet(CLEAN / f"{name}.parquet")
        print(f"{name}: {df.height:,} rows")


if __name__ == "__main__":
    build()
