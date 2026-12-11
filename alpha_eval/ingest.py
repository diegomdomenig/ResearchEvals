"""Raw ingestion from Massive into data/raw/<dataset>/<unit>.parquet.

Each dataset is split into independent units (a trading day, a month, a year).
A unit is written atomically and skipped if it already exists, so every job is
resumable. Units that cover a still-open period (today, current month/year) are
always refetched.

Usage:
    uv run python -m alpha_eval.ingest bars tickers corp_actions fundamentals \
        filings earnings news short_interest
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import pandas as pd
from tqdm import tqdm

from .config import BARS_START, EARNINGS_START, FUNDAMENTALS_START, NEWS_START, RAW
from .massive import Massive

TODAY = dt.date.today()

# ---------------------------------------------------------------- helpers


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _is_open(end: dt.date) -> bool:
    """A unit whose end date is not yet in the past may still change."""
    return end >= TODAY


def _run_units(name: str, units: list[tuple[Path, dt.date, Callable[[], pd.DataFrame]]], workers: int) -> None:
    todo = [(p, fn) for p, end, fn in units if not p.exists() or _is_open(end)]
    print(f"[{name}] {len(units)} units, {len(todo)} to fetch", flush=True)
    if not todo:
        return
    errors = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn): p for p, fn in todo}
        for f in tqdm(as_completed(futs), total=len(futs), desc=name, mininterval=5, file=sys.stdout):
            p = futs[f]
            try:
                _write(f.result(), p)
            except Exception as e:  # keep going; rerun picks up failures
                errors += 1
                print(f"[{name}] FAILED {p.name}: {e}", flush=True)
    print(f"[{name}] done, {errors} failures", flush=True)


def _month_starts(start: str, end: dt.date) -> list[dt.date]:
    return [d.date() for d in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")]


def _next_month(d: dt.date) -> dt.date:
    return (pd.Timestamp(d) + pd.offsets.MonthBegin(1)).date()


def _years(start: str) -> list[int]:
    return list(range(int(start[:4]), TODAY.year + 1))


# ---------------------------------------------------------------- datasets


def bars(m: Massive, workers: int) -> None:
    """Unadjusted grouped daily bars for every US stock, one file per weekday.

    Grouped daily returns every ticker that traded that day, so delisted
    securities are included by construction (no survivorship bias).
    Holidays come back empty and are stored as empty files.
    """
    days = pd.bdate_range(BARS_START, TODAY - dt.timedelta(days=1))

    def unit(d: dt.date):
        def fn() -> pd.DataFrame:
            body = m.get(f"/v2/aggs/grouped/locale/us/market/stocks/{d:%Y-%m-%d}", adjusted="false", include_otc="false")
            df = pd.DataFrame(body.get("results") or [], columns=["T", "o", "h", "l", "c", "v", "vw", "n", "t"])
            df.insert(0, "date", pd.Timestamp(d))
            return df
        return RAW / "bars" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet", d, fn

    _run_units("bars", [unit(d.date()) for d in days], workers)


def tickers(m: Massive, workers: int) -> None:
    """Point-in-time ticker reference snapshots (all types) on the first weekday of each month.

    Unfiltered on purpose: before ~2017 Massive leaves `type` empty for about a third of
    listings (mostly ordinary common stocks), so filtering by type would silently drop them.
    Types are inferred in panel.load_snapshots.
    """
    snaps = [pd.bdate_range(d, periods=1)[0].date() for d in _month_starts(BARS_START, TODAY)]

    def unit(d: dt.date):
        def fn() -> pd.DataFrame:
            rows = m.get_all("/v3/reference/tickers", market="stocks", date=f"{d:%Y-%m-%d}", limit=1000)
            df = pd.DataFrame(rows)
            df["snapshot_date"] = pd.Timestamp(d)
            return df
        return RAW / "tickers" / "snapshots" / f"{d:%Y-%m-%d}.parquet", d, fn

    _run_units("tickers", [unit(d) for d in snaps], workers)

    # Current listing incl. delisted entities (delisted_utc), all types.
    def all_active(active: str):
        def fn() -> pd.DataFrame:
            return pd.DataFrame(m.get_all("/v3/reference/tickers", market="stocks", active=active, limit=1000))
        return RAW / "tickers" / f"all_active_{active}.parquet", TODAY, fn

    _run_units("tickers_all", [all_active("true"), all_active("false")], 2)


def corp_actions(m: Massive, workers: int) -> None:
    def splits():
        return pd.DataFrame(m.get_all("/stocks/v1/splits", limit=5000, sort="execution_date.asc"))

    def dividends():
        return pd.DataFrame(m.get_all("/stocks/v1/dividends", limit=5000, sort="ex_dividend_date.asc"))

    _run_units("corp_actions", [
        (RAW / "corp_actions" / "splits.parquet", TODAY, splits),
        (RAW / "corp_actions" / "dividends.parquet", TODAY, dividends),
    ], workers)


FIN_STATEMENTS = ["income-statements", "balance-sheets", "cash-flow-statements"]


def fundamentals(m: Massive, workers: int) -> None:
    def unit(stmt: str, y: int):
        def fn() -> pd.DataFrame:
            rows = m.get_all(f"/stocks/financials/v1/{stmt}", limit=50000,
                             **{"filing_date.gte": f"{y}-01-01", "filing_date.lt": f"{y + 1}-01-01"})
            return pd.DataFrame(rows)
        return RAW / "fundamentals" / stmt / f"{y}.parquet", dt.date(y, 12, 31), fn

    _run_units("fundamentals", [unit(s, y) for s in FIN_STATEMENTS for y in _years(FUNDAMENTALS_START)], workers)


def filings(m: Massive, workers: int) -> None:
    """10-K/10-Q filing index: the original filing dates for point-in-time fundamentals."""
    def unit(form: str, ms: dt.date):
        me = _next_month(ms)
        def fn() -> pd.DataFrame:
            rows = m.get_all("/stocks/filings/vX/index", form_type=form, limit=1000,
                             **{"filing_date.gte": f"{ms:%Y-%m-%d}", "filing_date.lt": f"{me:%Y-%m-%d}"})
            return pd.DataFrame(rows)
        return RAW / "filings" / form / f"{ms:%Y-%m}.parquet", me, fn

    forms = ["10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"]
    _run_units("filings", [unit(f, ms) for f in forms for ms in _month_starts(FUNDAMENTALS_START, TODAY)], workers)


def earnings(m: Massive, workers: int) -> None:
    def unit(y: int):
        def fn() -> pd.DataFrame:
            rows = m.get_all("/benzinga/v1/earnings", limit=50000, sort="date.asc",
                             **{"date.gte": f"{y}-01-01", "date.lt": f"{y + 1}-01-01"})
            return pd.DataFrame(rows)
        return RAW / "earnings" / f"{y}.parquet", dt.date(y, 12, 31), fn

    _run_units("earnings", [unit(y) for y in _years(EARNINGS_START)], workers)


NEWS_FIELDS = "benzinga_id,published,last_updated,title,teaser,author,tickers,channels,tags,url"


def news(m: Massive, workers: int) -> None:
    """Benzinga news headlines/teasers (no body), one file per month."""
    def unit(ms: dt.date):
        me = _next_month(ms)
        def fn() -> pd.DataFrame:
            rows = m.get_all("/benzinga/v2/news", limit=50000, fields=NEWS_FIELDS, sort="published.asc",
                             **{"published.gte": f"{ms:%Y-%m-%d}", "published.lt": f"{me:%Y-%m-%d}"})
            return pd.DataFrame(rows)
        return RAW / "news" / f"{ms:%Y-%m}.parquet", me, fn

    _run_units("news", [unit(ms) for ms in _month_starts(NEWS_START, TODAY)], workers)


def short_interest(m: Massive, workers: int) -> None:
    def unit(y: int):
        def fn() -> pd.DataFrame:
            rows = m.get_all("/stocks/v1/short-interest", limit=50000,
                             **{"settlement_date.gte": f"{y}-01-01", "settlement_date.lt": f"{y + 1}-01-01"})
            return pd.DataFrame(rows)
        return RAW / "short_interest" / f"{y}.parquet", dt.date(y, 12, 31), fn

    _run_units("short_interest", [unit(y) for y in range(2017, TODAY.year + 1)], workers)


SEC_MAX_RPS = 8   # SEC's fair-access limit is 10 requests/second


def sec_sic(m: Massive, workers: int) -> None:
    """SIC industry codes per CIK from SEC EDGAR submissions (current values, not point-in-time;
    a company's SIC rarely changes). CIKs come from the built panel's common stocks and ADRs.

    SEC requires a User-Agent with a contact: set SEC_USER_AGENT in .env,
    e.g. SEC_USER_AGENT="ResearchEvals you@example.com".
    """
    import threading
    import time

    import polars as pl
    import requests

    from .config import CLEAN, env

    ua = env("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError('Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT="ResearchEvals you@example.com"')
    ciks = (pl.scan_parquet(CLEAN / "panel" / "*.parquet")
              .filter(pl.col("type").is_in(["CS", "ADRC"]), pl.col("cik").is_not_null())
              .select("cik").unique().collect()["cik"].sort().to_list())
    lock = threading.Lock()
    last = [0.0]

    def throttled_get(url: str) -> requests.Response:
        for attempt in range(6):
            with lock:
                wait = last[0] + 1.0 / SEC_MAX_RPS - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last[0] = time.monotonic()
            r = requests.get(url, headers={"User-Agent": ua}, timeout=60)
            if r.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            return r
        return r

    def unit(i: int, chunk: list[str]):
        def fn() -> pd.DataFrame:
            rows = []
            for cik in chunk:
                r = throttled_get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                j = r.json()
                rows.append({"cik": cik, "sec_name": j.get("name"), "sic": j.get("sic") or None,
                             "sic_description": j.get("sicDescription") or None,
                             "entity_type": j.get("entityType"), "category": j.get("category"),
                             "state_of_incorporation": j.get("stateOfIncorporation"),
                             "fiscal_year_end": j.get("fiscalYearEnd")})
            return pd.DataFrame(rows)
        return RAW / "sec_sic" / f"chunk_{i:04d}.parquet", dt.date(2000, 1, 1), fn

    size = 250
    _run_units("sec_sic", [unit(i, ciks[k:k + size]) for i, k in enumerate(range(0, len(ciks), size))], workers)


JOBS = {
    "bars": bars, "tickers": tickers, "corp_actions": corp_actions, "fundamentals": fundamentals,
    "filings": filings, "earnings": earnings, "news": news, "short_interest": short_interest,
    "sec_sic": sec_sic,   # run after alpha_eval.panel (needs the CIK list)
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="*", default=list(JOBS), choices=list(JOBS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    m = Massive()
    for j in args.jobs:
        JOBS[j](m, args.workers)


if __name__ == "__main__":
    main()
