"""DataView: the only way a submission sees data. Point-in-time by construction.

A submission's Model.predict(view) receives a DataView whose `asof` is the decision date t.
Everything it exposes was public before the open of the next trading day:
  view.prices(lookback)   daily price rows for the last `lookback` trading days up to t
  view.today()            price rows on t (all securities trading that day)
  view.universe()         sids to score on t (in_universe == True)
  view.fundamentals()     rows with avail_date <= t (one per filing period)
  view.earnings()         rows with avail_date <= t
  view.short_interest()   rows with avail_date <= t
  view.news(lookback_days) rows with avail_date <= t (optionally only recent)
  view.benchmarks(lookback) ETF returns
  view.securities()       static attributes per sid (2-digit SIC industry, SIC division)
  view.trading_days()     trading days up to t
Targets (fwd_*) are never exposed. This file depends only on polars and is copied into
agent bundles so local research and official scoring use the same code.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

HIDDEN_PRICE_COLS = {"fwd_vv_1", "fwd_vv_5", "fwd_cc_1", "tidx"}
EVENT_TABLES = ("fundamentals", "earnings", "short_interest", "news")


class Store:
    """Accumulates point-in-time data. Prices are kept per trading day; events as chunks."""

    def __init__(self) -> None:
        self.days: list[dt.date] = []
        self.price_parts: dict[dt.date, pl.DataFrame] = {}
        self.bench_parts: dict[dt.date, pl.DataFrame] = {}
        self.event_chunks: dict[str, list[pl.DataFrame]] = {t: [] for t in EVENT_TABLES}
        self.securities = pl.DataFrame(schema={"sid": pl.String, "sic2": pl.Int32, "sic_division": pl.String})
        self._event_cache: dict[str, pl.DataFrame] = {}
        self._price_cache: dict[tuple, pl.DataFrame] = {}

    @staticmethod
    def _clean_prices(df: pl.DataFrame) -> pl.DataFrame:
        return df.drop([c for c in df.columns if c in HIDDEN_PRICE_COLS])

    def add_prices(self, df: pl.DataFrame) -> None:
        df = self._clean_prices(df)
        for (d,), part in df.partition_by("date", as_dict=True, maintain_order=True).items():
            if d not in self.price_parts:
                self.days.append(d)
            self.price_parts[d] = part
        self.days.sort()
        self._price_cache.clear()

    def add_benchmarks(self, df: pl.DataFrame) -> None:
        for (d,), part in df.partition_by("date", as_dict=True, maintain_order=True).items():
            self.bench_parts[d] = part

    def add_securities(self, df: pl.DataFrame) -> None:
        self.securities = pl.concat([self.securities, df], how="diagonal_relaxed").unique("sid", keep="last")

    def add_events(self, name: str, df: pl.DataFrame) -> None:
        if df.height:
            self.event_chunks[name].append(df)
            self._event_cache.pop(name, None)

    def events(self, name: str) -> pl.DataFrame:
        if name not in self._event_cache:
            chunks = self.event_chunks[name]
            if not chunks:
                return pl.DataFrame()
            merged = pl.concat(chunks, how="diagonal_relaxed")
            self.event_chunks[name] = [merged]
            self._event_cache[name] = merged
        return self._event_cache[name]

    def prices_window(self, end: dt.date, lookback: int | None) -> pl.DataFrame:
        idx = _bisect_right(self.days, end)
        start = 0 if lookback is None else max(0, idx - lookback)
        key = (self.days[start] if idx else None, end)
        if key not in self._price_cache:
            parts = [self.price_parts[d] for d in self.days[start:idx]]
            self._price_cache = {key: pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()}
        return self._price_cache[key]

    @classmethod
    def from_dir(cls, path: str | Path) -> "Store":
        """Load an agent bundle (data/*.parquet). For local research and backtests."""
        path = Path(path)
        s = cls()
        s.add_prices(pl.read_parquet(path / "prices.parquet"))
        if (path / "securities.parquet").exists():
            s.add_securities(pl.read_parquet(path / "securities.parquet"))
        if (path / "benchmarks.parquet").exists():
            s.add_benchmarks(pl.read_parquet(path / "benchmarks.parquet"))
        for t in EVENT_TABLES:
            if (path / f"{t}.parquet").exists():
                s.add_events(t, pl.read_parquet(path / f"{t}.parquet"))
        return s


def _bisect_right(a: list, x) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


class DataView:
    def __init__(self, store: Store, asof: dt.date):
        self._s = store
        self.asof = asof

    def trading_days(self) -> list[dt.date]:
        return self._s.days[:_bisect_right(self._s.days, self.asof)]

    def prices(self, lookback: int | None = 260, columns: list[str] | None = None) -> pl.DataFrame:
        df = self._s.prices_window(self.asof, lookback)
        return df.select(columns) if columns else df

    def today(self) -> pl.DataFrame:
        return self._s.price_parts.get(self.asof, pl.DataFrame())

    def universe(self) -> list[str]:
        t = self.today()
        return t.filter(pl.col("in_universe"))["sid"].to_list() if t.height else []

    def _events(self, name: str) -> pl.DataFrame:
        df = self._s.events(name)
        return df.filter(pl.col("avail_date") <= self.asof) if df.height else df

    def fundamentals(self) -> pl.DataFrame:
        return self._events("fundamentals")

    def earnings(self) -> pl.DataFrame:
        return self._events("earnings")

    def short_interest(self) -> pl.DataFrame:
        return self._events("short_interest")

    def news(self, lookback_days: int | None = None) -> pl.DataFrame:
        df = self._events("news")
        if lookback_days is not None and df.height:
            days = self.trading_days()
            start = days[max(0, len(days) - lookback_days)]
            df = df.filter(pl.col("avail_date") >= start)
        return df

    def securities(self) -> pl.DataFrame:
        """Static attributes per sid: sic2 (2-digit SIC industry), sic_division."""
        return self._s.securities

    def benchmarks(self, lookback: int | None = 260) -> pl.DataFrame:
        days = self.trading_days()
        days = days if lookback is None else days[-lookback:]
        parts = [self._s.bench_parts[d] for d in days if d in self._s.bench_parts]
        return pl.concat(parts) if parts else pl.DataFrame()
