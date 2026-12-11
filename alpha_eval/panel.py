"""Build the point-in-time daily security panel from raw Massive data.

Output: data/clean/panel/<year>.parquet, one row per (date, security_id) with
  ticker, type, name, cik, unadjusted o/h/l/c/vwap/volume/trades,
  split_ratio / dividend on that date, daily total returns:
    ret_cc   close(t-1) -> close(t)
    ret_co   close(t-1) -> open(t)        (overnight)
    ret_oc   open(t)    -> close(t)        (intraday)
    ret_vv   vwap(t-1)  -> vwap(t)
  dollar_volume, adv20 (20d mean $ volume), universe ranks.

Identity: bars are keyed by ticker symbol, which gets reused and renamed.
Each bar is matched to the monthly point-in-time ticker snapshot in force on
that date; security_id = composite FIGI, else share-class FIGI, else CIK+ticker.
FIGI keeps an ID stable across renames (FB -> META).

Usage: uv run python -m alpha_eval.panel
"""
from __future__ import annotations

import polars as pl

from .config import CLEAN, RAW, read_raw

TYPE_PRIORITY = {"CS": 0, "OS": 1, "ADRC": 2, "ETF": 3}
MAX_GAP_TRADING_DAYS = 5   # returns across longer gaps are set to null
SNAP_TOLERANCE = "35d"


def load_bars() -> pl.DataFrame:
    df = read_raw("bars/*/*.parquet")
    df = df.rename({"T": "ticker", "o": "open", "h": "high", "l": "low", "c": "close",
                    "v": "volume", "vw": "vwap", "n": "trades"})
    return (df.drop("t")
              .with_columns(pl.col("date").cast(pl.Date))
              .filter(pl.col("close").is_not_null() & (pl.col("close") > 0)))


def _heuristic_type(ticker: pl.Expr, name: pl.Expr) -> pl.Expr:
    """Classify a listing from naming conventions when Massive has no type for it."""
    n = name.str.to_uppercase().fill_null("")
    five = (ticker.str.len_chars() == 5) & ~ticker.str.contains(r"[.\-]")
    last = ticker.str.slice(4, 1)
    return (
        pl.when(n.str.contains(r"\bWTS?\b|WARRANT") | ticker.str.contains(r"\.WS|\.W$") | (five & (last == "W"))).then(pl.lit("WARRANT"))
        .when(n.str.contains(r"\bRIGHTS?\b") | (five & (last == "R"))).then(pl.lit("RIGHT"))
        .when(n.str.contains(r"\bUNITS?\b") | ticker.str.contains(r"\.U$") | (five & (last == "U"))).then(pl.lit("UNIT"))
        .when(n.str.contains(r"\bPFD\b|PREFERRED|\bPREF\b|DEP SHS|DEPOSITARY SH(?:ARE)?S? REP") | (five & last.is_in(["N", "O", "P"]))).then(pl.lit("PFD"))
        .when(n.str.contains(r"\bNOTES?\b|DEBENTURE|\bDUE \d{4}|\d+(\.\d+)?%")).then(pl.lit("SP"))
        .when(n.str.contains(r"\bADRS?\b|\bADS\b|SPONSORED|AMERICAN DEPOSITARY") | (five & (last == "Y"))).then(pl.lit("ADRC"))
        .when(n.str.contains(r"\bETF\b|\bETN\b|ISHARES|SPDR|PROSHARES|POWERSHARES|\bINDEX FUND\b")).then(pl.lit("ETF"))
        .otherwise(pl.lit("CS"))
    )


def load_snapshots() -> pl.DataFrame:
    s = read_raw("tickers/snapshots/*.parquet")
    cols = ["ticker", "name", "type", "cik", "composite_figi", "share_class_figi", "primary_exchange", "snapshot_date"]
    s = s.with_columns([pl.lit(None, pl.String).alias(c) for c in cols if c not in s.columns]).select(cols)
    s = s.with_columns(pl.col("snapshot_date").cast(pl.Date)).unique(["snapshot_date", "ticker"], keep="first")

    # 1) Same listing typed in another snapshot (types are much more complete after ~2017).
    typed = (s.filter(pl.col("type").is_not_null())
              .group_by("ticker", "cik").agg(pl.col("type").mode().first().alias("_t1")))
    s = s.join(typed, on=["ticker", "cik"], how="left", nulls_equal=True)
    # 2) Current reference listings, which include delisted entities.
    cur = pl.concat([read_raw("tickers/all_active_true.parquet"), read_raw("tickers/all_active_false.parquet")],
                    how="diagonal_relaxed")
    cur = (cur.filter(pl.col("type").is_not_null())
              .group_by("ticker", "cik").agg(pl.col("type").mode().first().alias("_t2")))
    s = s.join(cur, on=["ticker", "cik"], how="left", nulls_equal=True)
    # 3) Naming conventions.
    s = s.with_columns(
        pl.when(pl.col("type").is_not_null()).then(pl.lit("massive"))
          .when(pl.col("_t1").is_not_null()).then(pl.lit("entity"))
          .when(pl.col("_t2").is_not_null()).then(pl.lit("current"))
          .otherwise(pl.lit("heuristic")).alias("type_source"),
        pl.coalesce("type", "_t1", "_t2", _heuristic_type(pl.col("ticker"), pl.col("name"))).alias("type"),
    ).drop("_t1", "_t2")
    # Fund-family names are unambiguous even when the entity was typed CS (e.g. QQQQ in 2006).
    etf_name = pl.col("name").str.to_uppercase().fill_null("").str.contains(
        r"\bETF\b|\bETN\b|ISHARES|SPDR|POWERSHARES|PROSHARES|DIREXION|QQQ TRUST|\bINDEX FUND\b|SELECT SECTOR")
    s = s.with_columns(pl.when(etf_name & (pl.col("type") == "CS")).then(pl.lit("ETF")).otherwise(pl.col("type")).alias("type"))
    # Before ~2019 Massive types many ADRs as CS (TSM, SAP, TM); after that they are ADRC.
    adr_name = pl.col("name").str.to_uppercase().fill_null("").str.contains(
        r"\bADRS?\b|\bADS\b|SPONSORED|REPSTG|REPTG|\bGDS\b|AMERICAN DEPOSITARY")
    s = s.with_columns(pl.when(adr_name & (pl.col("type") == "CS")).then(pl.lit("ADRC")).otherwise(pl.col("type")).alias("type"))
    s = s.filter(pl.col("type").is_in(list(TYPE_PRIORITY)))
    # FIGIs are sometimes missing in some snapshots for the same (ticker, cik): fill within the group
    # so the security_id doesn't switch mid-history.
    s = s.sort("ticker", "snapshot_date").with_columns(
        [pl.col(c).forward_fill().backward_fill().over(["ticker", "cik"]) for c in ["composite_figi", "share_class_figi"]]
    )
    return s


def attach_identity(bars: pl.DataFrame, snaps: pl.DataFrame) -> pl.DataFrame:
    bars = bars.sort("date")
    snaps = snaps.sort("snapshot_date")
    back = bars.join_asof(snaps, left_on="date", right_on="snapshot_date", by="ticker",
                          strategy="backward", tolerance=SNAP_TOLERANCE)
    # Tickers listed after the month's snapshot: take the next snapshot.
    miss = back.filter(pl.col("snapshot_date").is_null()).select(bars.columns)
    fwd = miss.join_asof(snaps, left_on="date", right_on="snapshot_date", by="ticker",
                         strategy="forward", tolerance=SNAP_TOLERANCE)
    df = pl.concat([back.filter(pl.col("snapshot_date").is_not_null()), fwd], how="vertical_relaxed")
    df = df.filter(pl.col("snapshot_date").is_not_null())   # warrants, units, preferreds etc. drop here
    df = df.with_columns(
        pl.coalesce(
            pl.col("composite_figi"),
            pl.col("share_class_figi"),
            pl.when(pl.col("cik").is_not_null()).then(pl.lit("CIK") + pl.col("cik") + ":" + pl.col("ticker")),
            pl.lit("TKR:") + pl.col("ticker"),
        ).alias("security_id")
    )
    # A security can briefly print under two tickers around a rename: keep the more liquid row.
    df = (df.sort("date", "security_id", pl.col("volume"), descending=[False, False, True])
            .unique(["date", "security_id"], keep="first"))
    return df.drop("snapshot_date")


def load_corp_actions(trading_days: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Splits and dividends keyed by (ticker, effective trading date)."""
    cal = pl.DataFrame({"tday": trading_days}).sort("tday")

    def to_tday(df: pl.DataFrame, col: str) -> pl.DataFrame:
        df = df.with_columns(pl.col(col).str.to_date().alias("_d")).sort("_d")
        return df.join_asof(cal, left_on="_d", right_on="tday", strategy="forward").drop("_d")

    sp = pl.read_parquet(RAW / "corp_actions" / "splits.parquet")
    sp = to_tday(sp.filter(pl.col("split_from") > 0, pl.col("split_to") > 0), "execution_date")
    sp = (sp.group_by("ticker", "tday")
            .agg((pl.col("split_from") / pl.col("split_to")).product().alias("split_price_factor")))

    dv = pl.read_parquet(RAW / "corp_actions" / "dividends.parquet")
    dv = dv.filter(pl.col("cash_amount") > 0).unique(["ticker", "ex_dividend_date", "cash_amount"])
    # Per-event fraction of price from Massive's cumulative factor: H_i / H_next = 1 - div/close_before.
    dv = dv.sort("ticker", "ex_dividend_date").with_columns(
        (pl.col("historical_adjustment_factor")
         / pl.col("historical_adjustment_factor").shift(-1).over("ticker").fill_null(1.0)).alias("_f")
    )
    dv = to_tday(dv, "ex_dividend_date")
    dv = dv.group_by("ticker", "tday").agg(
        pl.col("cash_amount").filter(pl.col("currency") == "USD").sum().alias("div_cash_usd"),
        (1 - pl.col("_f")).filter(pl.col("currency") != "USD").clip(0, 0.5).sum().alias("div_frac_nonusd"),
    )
    return sp, dv


def compute_returns(df: pl.DataFrame, sp: pl.DataFrame, dv: pl.DataFrame, trading_days: pl.Series) -> pl.DataFrame:
    tidx = pl.DataFrame({"date": trading_days, "tidx": pl.arange(0, len(trading_days), eager=True)})
    df = (df.join(tidx, on="date", how="left")
            .join(sp, left_on=["ticker", "date"], right_on=["ticker", "tday"], how="left")
            .join(dv, left_on=["ticker", "date"], right_on=["ticker", "tday"], how="left")
            .with_columns(pl.col("split_price_factor").fill_null(1.0),
                          pl.col("div_cash_usd").fill_null(0.0),
                          pl.col("div_frac_nonusd").fill_null(0.0))
            .sort("security_id", "date"))
    prev = lambda c: pl.col(c).shift(1).over("security_id")
    # Note: a split executing while the security didn't trade is matched to the next trading day,
    # which is also this security's next bar unless it was halted across it (then the gap rule applies).
    gap = pl.col("tidx") - prev("tidx")
    adj = pl.col("split_price_factor")              # prior prices x adj -> current share terms
    div = pl.col("div_cash_usd") + pl.col("div_frac_nonusd") * prev("close") * adj
    ok = gap <= MAX_GAP_TRADING_DAYS
    df = df.with_columns(
        pl.when(ok).then((pl.col("close") + div) / (prev("close") * adj) - 1).alias("ret_cc"),
        pl.when(ok).then((pl.col("open") + div) / (prev("close") * adj) - 1).alias("ret_co"),
        (pl.col("close") / pl.col("open") - 1).alias("ret_oc"),
        pl.when(ok).then((pl.col("vwap") + div) / (prev("vwap") * adj) - 1).alias("ret_vv"),
        gap.alias("gap_days"),
        (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
    )
    df = df.with_columns(
        pl.col("dollar_volume").rolling_mean(20, min_samples=10).over("security_id").alias("adv20"),
        # Flag likely bad prints / missed corporate actions: large move fully reversed next day.
        ((pl.col("ret_cc").abs() > 0.75)
         & ((1 + pl.col("ret_cc")) * (1 + pl.col("ret_cc").shift(-1).over("security_id")) - 1).abs().lt(0.1)
         ).fill_null(False).alias("suspect_print"),
    )
    return df


def add_targets(df: pl.DataFrame) -> pl.DataFrame:
    """Forward returns for a decision made at as-of date t (before the open of t+1):
        fwd_vv_1   VWAP(t+1) -> VWAP(t+2)       primary target, executable, robust to bid-ask bounce
        fwd_vv_5   VWAP(t+1) -> VWAP(t+6)
        fwd_cc_1   close(t)  -> close(t+1)      classic, optimistic (bounce, close execution)
    'Next' means the security's next bars; null if a gap exceeds MAX_GAP_TRADING_DAYS or it
    stops trading (delisting returns are therefore missing, a known limitation)."""
    df = df.sort("security_id", "date")
    lead = lambda c, k: pl.col(c).shift(-k).over("security_id")
    fwd5 = pl.lit(1.0)
    for k in range(2, 7):
        fwd5 = fwd5 * (1 + lead("ret_vv", k))
    return df.with_columns(
        lead("ret_vv", 2).alias("fwd_vv_1"),
        (fwd5 - 1).alias("fwd_vv_5"),
        lead("ret_cc", 1).alias("fwd_cc_1"),
    )


def add_universe(df: pl.DataFrame) -> pl.DataFrame:
    """Liquidity ranks among common stocks priced >= $2, using info available at that day's close."""
    elig = (pl.col("type") == "CS") & (pl.col("close") >= 2) & pl.col("adv20").is_not_null()
    df = df.with_columns(
        pl.when(elig).then(pl.col("adv20")).otherwise(None).rank("ordinal", descending=True).over("date").alias("liq_rank")
    )
    return df


BENCHMARK_TICKERS = ["SPY", "QQQ", "IWM", "MDY", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP",
                     "XLU", "XLB", "XLRE", "XLC", "TLT", "IEF", "SHY", "GLD", "USO", "UUP", "HYG", "LQD", "EEM", "EFA", "VXX"]


def build_benchmarks(bars: pl.DataFrame, trading_days: pl.Series) -> pl.DataFrame:
    """ETF benchmark returns straight from bars by ticker (these tickers are never reused, and
    Massive's historical snapshots omit many Arca ETFs). Price-only + splits; ETF distributions
    are added where Massive has them."""
    b = bars.filter(pl.col("ticker").is_in(BENCHMARK_TICKERS)).with_columns(
        pl.col("ticker").alias("security_id"), pl.lit("ETF").alias("type"))
    sp, dv = load_corp_actions(trading_days)
    b = compute_returns(b, sp, dv, trading_days)
    return b.select("date", "ticker", "close", "vwap", "ret_cc", "ret_co", "ret_oc", "ret_vv").sort("ticker", "date")


def build() -> None:
    bars = load_bars()
    trading_days = (bars.group_by("date").len().filter(pl.col("len") > 1000)
                        .sort("date")["date"])
    bars = bars.filter(pl.col("date").is_in(trading_days.implode()))
    print(f"bars: {bars.height:,} rows, {len(trading_days)} trading days")
    CLEAN.mkdir(parents=True, exist_ok=True)
    build_benchmarks(bars, trading_days).write_parquet(CLEAN / "benchmarks.parquet")
    snaps = load_snapshots()
    print(f"snapshots: {snaps.height:,} rows")
    df = attach_identity(bars, snaps)
    print(f"identified: {df.height:,} rows, {df['security_id'].n_unique():,} securities")
    sp, dv = load_corp_actions(trading_days)
    df = compute_returns(df, sp, dv, trading_days)
    df = add_universe(df)
    df = add_targets(df)
    cols = ["date", "security_id", "ticker", "type", "name", "cik", "primary_exchange",
            "open", "high", "low", "close", "vwap", "volume", "trades",
            "split_price_factor", "div_cash_usd", "div_frac_nonusd", "gap_days",
            "ret_cc", "ret_co", "ret_oc", "ret_vv", "dollar_volume", "adv20", "liq_rank", "suspect_print",
            "fwd_vv_1", "fwd_vv_5", "fwd_cc_1"]
    df = df.select(cols).sort("date", "security_id")
    out = CLEAN / "panel"
    out.mkdir(parents=True, exist_ok=True)
    for (y,), part in df.with_columns(pl.col("date").dt.year().alias("_y")).group_by("_y"):
        part.drop("_y").write_parquet(out / f"{y}.parquet")
    pl.DataFrame({"date": trading_days}).write_parquet(CLEAN / "trading_days.parquet")
    print("panel written:", df.height, "rows")


if __name__ == "__main__":
    build()
