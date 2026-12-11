"""Build an anonymized, point-in-time task dataset from data/clean.

One *task* = one salt. `build_full` writes the complete anonymized dataset (all dates,
targets included) to data/tasks/<task_id>/full/; this is hidden from agents and used by
the scorer. `build_bundle` truncates it at a cutoff date to make the agent's in-sample
bundle; targets whose horizon crosses the cutoff are nulled.

Point-in-time rules (all enforced here, so agents and scorer see the same semantics):
  * prices: common stocks with liq_rank <= PRICE_UNIVERSE on that date (no future-based
    selection). A security's first such date is its `first_seen`.
  * every event row has `asof_date` (first decision date it is usable) and `avail_date`
    = max(asof_date, first_seen): the date the scorer delivers it. A security's earlier
    filings/news arrive together when it first appears.
  * fields that encode future knowledge are dropped (Massive's restated filing_date,
    Benzinga last_updated, ids, URLs).

Anonymization:
  * sid = hash(salt, security_id); tickers, names, CIK, FIGI, exchange removed.
  * dollar amounts and share counts in fundamentals / earnings / short interest are
    multiplied by a secret per-firm constant k in [1/4, 4] (log-uniform). Ratios between
    a firm's own fields, per-share values and growth rates are exact; absolute size is
    not. True size is given as mcap_pct (cross-sectional percentile).
  * close is rounded to 3 significant figures; dollar volumes to 2.
  * news title/teaser: names and tickers of the tagged companies replaced by <CO>.

Usage:
  uv run python -m alpha_eval.task build --task-id t1 --salt <secret>
  uv run python -m alpha_eval.task bundle --task-id t1 --cutoff 2019-12-31 --out runs/bundle
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from .config import CLEAN, DATA

TASKS = DATA / "tasks"
PRICE_UNIVERSE = 5000      # liq_rank cutoff for a security-day to be included
SCORE_UNIVERSE = 1000      # default universe for scoring (in_universe flag)
TARGETS = {"fwd_vv_1": 2, "fwd_vv_5": 6, "fwd_cc_1": 1}   # trading days until horizon end


# ---------------------------------------------------------------- helpers

def _sig(x: pl.Expr, digits: int) -> pl.Expr:
    """Round to `digits` significant figures."""
    mag = x.abs().log10().floor()
    scale = (10.0 ** (digits - 1 - mag))
    return pl.when(x == 0).then(0.0).otherwise((x * scale).round(0) / scale)


def _hash_frac(salt: str, key: str) -> float:
    h = hashlib.sha256(f"{salt}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def _sid_map(security_ids: list[str], salt: str) -> pl.DataFrame:
    return pl.DataFrame({
        "security_id": security_ids,
        "sid": ["S" + hashlib.sha256(f"{salt}|sid|{s}".encode()).hexdigest()[:10] for s in security_ids],
    })


def _k_map(ciks: list[str], salt: str) -> pl.DataFrame:
    """Secret per-firm scale k, log-uniform on [1/4, 4]."""
    return pl.DataFrame({"cik": ciks, "k": [4.0 ** (2 * _hash_frac(salt, "k|" + c) - 1) for c in ciks]})


# ---------------------------------------------------------------- name masking

_SUFFIX = set("""INC INCORPORATED CORP CORPORATION CO COMPANY LTD LIMITED PLC HOLDINGS HOLDING HLDGS GROUP
LP LLC SA NV AG SE CLASS CL A B C COM STK NEW DE COMMON STOCK SHARES SHS ORD THE TR TRUST REIT ADR ADS
SPONSORED DEL MD NY NJ""".split())
_GENERIC = set("""BANK FIRST AMERICAN NATIONAL UNITED GENERAL GLOBAL INTERNATIONAL ENERGY CAPITAL FINANCIAL
SOUTHERN NORTHERN WESTERN EASTERN PACIFIC ATLANTIC CENTRAL PEOPLES COMMUNITY SECURITY HEALTH MEDICAL
DATA SYSTEMS TECHNOLOGIES TECHNOLOGY RESOURCES PROPERTIES REALTY INDUSTRIES SERVICES PARTNERS
SCIENCES THERAPEUTICS PHARMACEUTICALS ENTERTAINMENT COMMUNICATIONS NETWORKS SOLUTIONS BRANDS FOODS
STORES MOTORS AIRLINES MINING OIL GAS POWER ELECTRIC WATER HOME HOMES""".split())


def _name_variants(name: str | None) -> list[str]:
    if not name:
        return []
    n = re.sub(r"\(.*?\)", " ", name.upper())
    n = re.sub(r"[^A-Z0-9&' ]", " ", n)
    toks = n.split()
    while toks and toks[-1] in _SUFFIX:
        toks.pop()
    if not toks:
        return []
    out = []
    core = " ".join(toks)
    if len(core) >= 3:
        out.append(core)
    if len(toks) > 1 and len(toks[0]) >= 5 and toks[0] not in _GENERIC and toks[0] not in _SUFFIX:
        out.append(toks[0])
    return out


def _mask_regex(tickers: tuple[str, ...], names_by_ticker: dict[str, list[str]]) -> re.Pattern | None:
    alts = []
    for t in tickers:
        for v in names_by_ticker.get(t, []):
            words = [re.escape(w) for w in v.split()]
            alts.append(r"\b" + r"[\s\-]+".join(words) + r"(?:'s)?\b")
        te = re.escape(t)
        alts.append(r"(?:NYSE|NASDAQ|AMEX|NYSEARCA|NYSEMKT|OTC|BATS)\s*:\s*" + te + r"\b")
        alts.append(r"\$" + te + r"\b")
        if len(t) >= 3:
            alts.append(r"(?-i:\b" + te + r"\b)")
    if not alts:
        return None
    return re.compile("|".join(alts), flags=re.IGNORECASE)


# ---------------------------------------------------------------- build

def build_full(task_id: str, salt: str) -> Path:
    out = TASKS / task_id / "full"
    out.mkdir(parents=True, exist_ok=True)
    tdays = pl.read_parquet(CLEAN / "trading_days.parquet")["date"].sort()

    # --- split terms
    # C_t = cumulative product of split price factors per security (falls on forward splits).
    # Benzinga restates EPS in *today's* split terms (AAPL Q4 FY2015 reads 0.49, reported 1.96),
    # which is look-ahead; it is converted back to the terms in force at its asof date:
    #   per_share_at(t) = ps_adj * C_t / C_last.  SEC values are as filed and need no conversion.
    full = (pl.scan_parquet(CLEAN / "panel" / "*.parquet").filter(pl.col("type") == "CS").collect()
              .sort("security_id", "date")
              .with_columns(pl.col("split_price_factor").cum_prod().over("security_id").alias("_C")))
    full = full.with_columns(pl.col("_C").last().over("security_id").alias("_C_last"))
    cfac_sec = full.select("security_id", "date", "_C", "_C_last").sort("date")

    # --- prices
    p = full.filter(pl.col("liq_rank") <= PRICE_UNIVERSE)
    del full
    sids = _sid_map(p["security_id"].unique().sort().to_list(), salt)
    p = p.join(sids, on="security_id")
    first_seen = p.group_by("security_id", "sid").agg(pl.col("date").min().alias("first_seen"))
    cfac = cfac_sec.join(sids, on="security_id").select("sid", "date", "_C", "_C_last").sort("date")

    def to_pit(df: pl.DataFrame, at: str, shares_cols: list[str], per_share_cols: list[str]) -> pl.DataFrame:
        df = df.sort(at).join_asof(cfac.rename({"date": "_cd"}), left_on=at, right_on="_cd", by="sid",
                                   strategy="backward")
        ratio = pl.col("_C_last") / pl.col("_C")
        df = df.with_columns([pl.col(c) * ratio for c in shares_cols if c in df.columns]
                             + [pl.col(c) / ratio for c in per_share_cols if c in df.columns])
        return df.drop("_cd", "_C", "_C_last")

    # Market cap: close_t x shares as filed (cover page, else weighted basic) x C_then / C_t,
    # i.e. adjusted for splits between the share count's date and t.
    f = pl.read_parquet(CLEAN / "fundamentals_sec.parquet")
    shares = (f.select("cik", "asof_date",
                       pl.coalesce("shares_outstanding", "shares_basic_wavg").alias("_shares"),
                       pl.when(pl.col("shares_outstanding").is_not_null()).then(pl.col("shares_outstanding_date"))
                         .otherwise(pl.col("period_end")).alias("_sh_asof"))
               .drop_nulls().sort("asof_date", "_sh_asof").unique(["cik", "asof_date"], keep="last")
               .sort("asof_date"))
    p = p.sort("date").join_asof(shares.rename({"asof_date": "_sh_date"}), left_on="date", right_on="_sh_date",
                                 by="cik", strategy="backward", tolerance="400d")
    p = (p.sort("_sh_asof")
          .join_asof(cfac_sec.select("security_id", pl.col("date").alias("_c_d"), pl.col("_C").alias("_C_then")),
                     left_on="_sh_asof", right_on="_c_d", by="security_id", strategy="backward")
          .with_columns(pl.col("_C_then").fill_null(1.0)))
    p = p.with_columns((pl.col("close") * pl.col("_shares") * pl.col("_C_then") / pl.col("_C")).alias("_mcap"))
    p = p.with_columns(
        pl.col("_mcap").rank("average").over("date").truediv(pl.col("_mcap").count().over("date")).alias("mcap_pct"))

    # Trading-day index for target purging at bundle cutoffs.
    p = p.join(pl.DataFrame({"date": tdays, "tidx": np.arange(len(tdays))}), on="date")
    prices = p.select(
        "date", "sid", "tidx",
        _sig(pl.col("close"), 3).alias("close"),
        (pl.col("open") / pl.col("close") - 1).alias("open_rel"),
        (pl.col("high") / pl.col("close") - 1).alias("high_rel"),
        (pl.col("low") / pl.col("close") - 1).alias("low_rel"),
        (pl.col("vwap") / pl.col("close") - 1).alias("vwap_rel"),
        "ret_cc", "ret_co", "ret_oc", "ret_vv",
        "split_price_factor",   # prior prices x this = today's share terms (0.25 on a 4:1 split)
        ((pl.col("div_cash_usd") > 0) | (pl.col("div_frac_nonusd") > 0)).alias("dividend_event"),
        _sig(pl.col("dollar_volume"), 2).alias("dollar_volume"),
        _sig(pl.col("adv20"), 2).alias("adv20"),
        "trades", "liq_rank", "mcap_pct",
        (pl.col("liq_rank") <= SCORE_UNIVERSE).alias("in_universe"),
        "suspect_print", *TARGETS,
    ).sort("date", "sid")
    prices.write_parquet(out / "prices.parquet")
    print(f"prices: {prices.height:,} rows, {prices['sid'].n_unique():,} sids")

    # --- identity maps for events
    ids = p.select("security_id", "sid", "cik", "ticker", "date").unique(["security_id", "ticker", "cik"])
    cik_sid = p.select("cik", "sid").drop_nulls().unique()
    kmap = _k_map(cik_sid["cik"].unique().sort().to_list(), salt)
    sid_k = cik_sid.join(kmap, on="cik").group_by("sid").agg(pl.col("k").first())
    fs = first_seen.select("sid", "first_seen")

    def finish(df: pl.DataFrame, name: str) -> None:
        df = df.join(fs, on="sid").with_columns(pl.max_horizontal("asof_date", "first_seen").alias("avail_date"))
        df = df.drop("first_seen").sort("avail_date", "sid")
        df.write_parquet(out / f"{name}.parquet")
        print(f"{name}: {df.height:,} rows")

    # --- fundamentals from SEC XBRL, as first filed (cik -> every share class sid)
    from .sec import FIELDS
    scaled = [c for c, (kind, _) in FIELDS.items() if kind not in ("eps", "dps") and c in f.columns]
    fund = (f.join(cik_sid, on="cik").join(kmap, on="cik")
             .with_columns([pl.col(c) * pl.col("k") for c in scaled])
             .drop("cik", "k", "accn"))          # accession numbers embed the filer's CIK
    finish(fund, "fundamentals")

    # --- static security attributes: SEC SIC industry (current value; rarely changes)
    sic = pl.read_parquet(CLEAN / "sic.parquet").select("cik", pl.col("sic").cast(pl.Int32, strict=False))
    sec = (p.select("sid", "cik").unique("sid").join(sic, on="cik", how="left")
             .with_columns((pl.col("sic") // 100).alias("sic2"))
             .with_columns(pl.col("sic2").cut([9, 14, 17, 39, 49, 51, 59, 67, 89], labels=[
                 "agriculture", "mining", "construction", "manufacturing", "transport_utilities",
                 "wholesale", "retail", "finance", "services", "other"]).cast(pl.String).alias("sic_division"))
             .select("sid", "sic2", "sic_division").sort("sid"))
    sec.write_parquet(out / "securities.parquet")
    print(f"securities: {sec.height:,} sids, {sec['sic2'].is_not_null().mean():.1%} with SIC")

    # --- ticker-keyed events: map (ticker, date) to the security trading under that ticker then.
    tick_hist = (pl.scan_parquet(CLEAN / "panel" / "*.parquet").filter(pl.col("type") == "CS")
                   .select("ticker", "date", "security_id").collect()
                   .join(sids, on="security_id").select("ticker", "date", "sid").sort("date"))

    def map_ticker(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
        return (df.sort(date_col)
                  .join_asof(tick_hist, left_on=date_col, right_on="date", by="ticker",
                             strategy="backward", tolerance="10d")
                  .filter(pl.col("sid").is_not_null()))

    # --- earnings
    e = pl.read_parquet(CLEAN / "earnings.parquet").filter(pl.col("actual_eps").is_not_null() | pl.col("actual_revenue").is_not_null())
    e = map_ticker(e, "asof_date").drop("date_right", strict=False)
    e = e.join(sid_k, on="sid", how="left").with_columns(pl.col("k").fill_null(1.0))
    rev = ["actual_revenue", "estimated_revenue", "previous_revenue", "revenue_surprise"]
    e = e.with_columns([pl.col(c) * pl.col("k") for c in rev if c in e.columns])
    e = to_pit(e, "asof_date", shares_cols=[],
               per_share_cols=["actual_eps", "estimated_eps", "previous_eps", "eps_surprise"])
    e = e.with_columns(
        pl.col("announce_ts_et").dt.strftime("%H:%M").alias("announce_time_et"),
        pl.col("date").alias("announce_date"))
    keep = ["asof_date", "sid", "announce_date", "announce_time_et", "fiscal_year", "fiscal_period", "date_status",
            "actual_eps", "estimated_eps", "previous_eps", "eps_surprise", "eps_surprise_percent",
            "actual_revenue", "estimated_revenue", "previous_revenue", "revenue_surprise",
            "revenue_surprise_percent", "eps_method", "revenue_method", "importance"]
    finish(e.select([c for c in keep if c in e.columns]), "earnings")

    # --- short interest
    s = pl.read_parquet(CLEAN / "short_interest.parquet")
    s = map_ticker(s, "settlement_date").join(sid_k, on="sid", how="left").with_columns(pl.col("k").fill_null(1.0))
    s = s.select("asof_date", "sid", "settlement_date",
                 (pl.col("short_interest") * pl.col("k")).alias("short_interest"),
                 (pl.col("avg_daily_volume") * pl.col("k")).alias("avg_daily_volume"), "days_to_cover")
    finish(s, "short_interest")

    # --- news (mask names/tickers of tagged companies, then one row per (article, sid))
    names = (pl.scan_parquet(CLEAN / "panel" / "*.parquet").select("ticker", "name").unique().collect())
    names_by_ticker: dict[str, list[str]] = {}
    for t, n in names.iter_rows():
        for v in _name_variants(n):
            names_by_ticker.setdefault(t, [])
            if v not in names_by_ticker[t]:
                names_by_ticker[t].append(v)
    n = pl.read_parquet(CLEAN / "news.parquet")
    art = (n.group_by("benzinga_id").agg(pl.col("ticker").sort().alias("_tk"), pl.col("title").first(),
                                         pl.col("teaser").first()))
    cache: dict[tuple, re.Pattern | None] = {}
    titles, teasers = [], []
    for tk, title, teaser in art.select("_tk", "title", "teaser").iter_rows():
        key = tuple(tk)
        if key not in cache:
            cache[key] = _mask_regex(key, names_by_ticker)
        rx = cache[key]
        titles.append(rx.sub("<CO>", title) if (rx and title) else title)
        teasers.append(rx.sub("<CO>", teaser) if (rx and teaser) else teaser)
    art = art.select("benzinga_id").with_columns(pl.Series("title", titles), pl.Series("teaser", teasers))
    n = n.drop("title", "teaser").join(art, on="benzinga_id")
    n = n.with_columns(pl.col("published_et").dt.date().alias("_pd"))
    n = map_ticker(n.rename({"ticker": "ticker"}), "_pd")
    # Stable anonymous article id so multi-company articles can be grouped.
    n = n.with_columns(pl.col("benzinga_id").cast(pl.String).map_elements(
        lambda b: hashlib.sha256(f"{salt}|news|{b}".encode()).hexdigest()[:12], return_dtype=pl.String).alias("article_id"))
    n = n.select("asof_date", "sid", "article_id", pl.col("published_et").dt.replace_time_zone(None).alias("published_et"),
                 "n_tickers", "channels", "tags", "title", "teaser")
    finish(n, "news")

    # --- benchmarks (ETF tickers are not company-identifying; kept as is)
    b = pl.read_parquet(CLEAN / "benchmarks.parquet").select("date", "ticker", "ret_cc", "ret_co", "ret_oc", "ret_vv")
    b.write_parquet(out / "benchmarks.parquet")
    pl.DataFrame({"date": tdays}).write_parquet(out / "trading_days.parquet")

    (TASKS / task_id / "task.json").write_text(json.dumps({
        "task_id": task_id, "price_universe": PRICE_UNIVERSE, "score_universe": SCORE_UNIVERSE,
        "targets": TARGETS, "salt_sha256": hashlib.sha256(salt.encode()).hexdigest(),
    }, indent=2))
    return out


def build_bundle(task_id: str, cutoff: str, out: Path, start: str | None = None) -> Path:
    """Truncate the full dataset at `cutoff` (inclusive) for an agent's in-sample bundle."""
    full = TASKS / task_id / "full"
    out = Path(out) / "data"
    out.mkdir(parents=True, exist_ok=True)
    cut = pl.lit(cutoff).str.to_date()
    tdays = pl.read_parquet(full / "trading_days.parquet").filter(pl.col("date") <= cut)
    last_idx = len(tdays) - 1   # trading days are indexed from the first one in the data

    p = pl.read_parquet(full / "prices.parquet").filter(pl.col("date") <= cut)
    if start:
        p = p.filter(pl.col("date") >= pl.lit(start).str.to_date())
    # Null targets whose horizon ends after the cutoff.
    p = p.with_columns([pl.when(pl.col("tidx") + h <= last_idx).then(pl.col(t)).otherwise(None).alias(t)
                        for t, h in TARGETS.items()]).drop("tidx")
    p.write_parquet(out / "prices.parquet")
    for name in ["fundamentals", "earnings", "short_interest", "news"]:
        d = pl.read_parquet(full / f"{name}.parquet").filter(pl.col("avail_date") <= cut)
        d.write_parquet(out / f"{name}.parquet")
    pl.read_parquet(full / "benchmarks.parquet").filter(pl.col("date") <= cut).write_parquet(out / "benchmarks.parquet")
    sids_seen = p["sid"].unique().implode()
    pl.read_parquet(full / "securities.parquet").filter(pl.col("sid").is_in(sids_seen)).write_parquet(out / "securities.parquet")
    tdays.write_parquet(out / "trading_days.parquet")
    print(f"bundle -> {out} (cutoff {cutoff}): {p.height:,} price rows")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--task-id", required=True); b.add_argument("--salt", required=True)
    u = sub.add_parser("bundle"); u.add_argument("--task-id", required=True); u.add_argument("--cutoff", required=True)
    u.add_argument("--out", required=True); u.add_argument("--start")
    a = ap.parse_args()
    if a.cmd == "build":
        build_full(a.task_id, a.salt)
    else:
        build_bundle(a.task_id, a.cutoff, Path(a.out), a.start)


if __name__ == "__main__":
    main()
