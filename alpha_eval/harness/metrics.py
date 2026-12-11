"""Metrics for a submission's daily scores against held-out forward returns.

Headline: mean daily rank IC vs fwd_vv_1 on the scoring universe (in_universe), plus
  * ICIR (annualized) and t-stat
  * factor-neutral IC: the score residualized each day on known factors (size, 1d/5d
    reversal, 12-1 momentum, 20d volatility, liquidity), so re-discovering textbook
    factors (or betting on which of them worked out-of-sample) earns little
  * long-short decile portfolio on fwd_vv_1: gross/net Sharpe, turnover
  * coverage (share of the universe with a finite score) and a yearly breakdown
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

TARGETS = ["fwd_vv_1", "fwd_vv_5", "fwd_cc_1"]
FACTORS = ["f_size", "f_rev1", "f_rev5", "f_mom12_1", "f_vol20", "f_liq"]


def known_factors(prices: pl.DataFrame) -> pl.DataFrame:
    """Causal textbook factors per (date, sid) from the full price table."""
    lr = (pl.col("ret_cc").fill_null(0) + 1).log()
    df = prices.sort("sid", "date").with_columns(
        pl.col("mcap_pct").alias("f_size"),
        (-pl.col("ret_cc")).alias("f_rev1"),
        (-lr.rolling_sum(5).over("sid")).alias("f_rev5"),
        (lr.rolling_sum(252, min_samples=200).over("sid") - lr.rolling_sum(21).over("sid")).alias("f_mom12_1"),
        pl.col("ret_cc").rolling_std(20, min_samples=15).over("sid").alias("f_vol20"),
        pl.col("adv20").log().alias("f_liq"),
    )
    return df.select("date", "sid", *FACTORS)


def _gauss_rank(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank -> approx normal scores; NaN stays NaN."""
    out = np.full_like(x, np.nan, dtype=float)
    ok = np.isfinite(x)
    n = ok.sum()
    if n < 3:
        return out
    r = x[ok].argsort().argsort() + 0.5
    from statistics import NormalDist
    nd = NormalDist()
    out[ok] = np.array([nd.inv_cdf(v / n) for v in r])
    return out


def _neutralize(day: pl.DataFrame) -> np.ndarray:
    s = _gauss_rank(day["score"].to_numpy().astype(float))
    X = np.column_stack([_gauss_rank(day[f].to_numpy().astype(float)) for f in FACTORS])
    X = np.nan_to_num(X)                        # missing factor -> neutral
    X = np.column_stack([np.ones(len(s)), X])
    ok = np.isfinite(s)
    if ok.sum() < 50:
        return np.full(len(s), np.nan)
    beta, *_ = np.linalg.lstsq(X[ok], s[ok], rcond=None)
    res = np.full(len(s), np.nan)
    res[ok] = s[ok] - X[ok] @ beta
    return res


def _summary(ic: pl.Series, horizon: int = 1) -> dict:
    x = ic.drop_nulls().drop_nans().to_numpy()
    if len(x) < 2:
        return {"mean": None, "icir_ann": None, "t": None, "n_days": len(x)}
    m, sd = float(x.mean()), float(x.std(ddof=1))
    return {"mean": m, "icir_ann": m / sd * math.sqrt(252 / horizon) if sd > 0 else None,
            "t": m / sd * math.sqrt(len(x) / horizon) if sd > 0 else None, "n_days": len(x)}


def evaluate(preds: pl.DataFrame, prices: pl.DataFrame, factors: pl.DataFrame, cost_bps: float = 5.0,
             quantile: float = 0.1) -> dict:
    """preds: (date, sid, score). prices: full task prices for the scored dates."""
    u = prices.filter(pl.col("in_universe")).select("date", "sid", *TARGETS)
    df = u.join(preds, on=["date", "sid"], how="left").join(factors, on=["date", "sid"], how="left")
    coverage = df.group_by("date").agg(pl.col("score").is_finite().mean().alias("cov"))
    scored = df.filter(pl.col("score").is_finite())

    # Rank IC per day for each target.
    daily = scored.group_by("date").agg(
        [pl.corr(pl.col("score").rank(), pl.col(t).rank()).alias(f"ic_{t}") for t in TARGETS]).sort("date")

    # Factor-neutral IC on the primary target.
    neutral = []
    for (d,), day in scored.partition_by("date", as_dict=True).items():
        res = _neutralize(day)
        y = day["fwd_vv_1"].to_numpy().astype(float)
        ok = np.isfinite(res) & np.isfinite(y)
        if ok.sum() >= 50:
            neutral.append((d, float(np.corrcoef(res[ok].argsort().argsort(), y[ok].argsort().argsort())[0, 1])))
    neutral = pl.DataFrame(neutral, schema={"date": pl.Date, "ic_neutral": pl.Float64}, orient="row")
    daily = daily.join(neutral, on="date", how="left")

    # Long-short quantile portfolio on fwd_vv_1 (equal weight, +1 gross each side).
    q = scored.filter(pl.col("fwd_vv_1").is_finite()).with_columns(
        (pl.col("score").rank("ordinal").over("date") / pl.len().over("date")).alias("_pct"))
    q = q.with_columns(
        pl.when(pl.col("_pct") > 1 - quantile).then(1.0).when(pl.col("_pct") <= quantile).then(-1.0)
          .otherwise(0.0).alias("_side"))
    q = q.filter(pl.col("_side") != 0).with_columns(
        (pl.col("_side") / pl.len().over("date", "_side")).alias("w"))
    ls = q.group_by("date").agg((pl.col("w") * pl.col("fwd_vv_1")).sum().alias("ls_gross")).sort("date")
    w = q.select("date", "sid", "w").sort("date")
    dates = ls["date"].to_list()
    prev = w.with_columns(pl.col("date").replace_strict(dict(zip(dates[:-1], dates[1:])), default=None)).drop_nulls("date")
    tw = (w.join(prev, on=["date", "sid"], how="full", coalesce=True, suffix="_prev")
           .with_columns((pl.col("w").fill_null(0) - pl.col("w_prev").fill_null(0)).abs().alias("dw"))
           .group_by("date").agg(pl.col("dw").sum().alias("traded")))
    ls = ls.join(tw, on="date", how="left").with_columns(pl.col("traded").fill_null(2.0))
    ls = ls.with_columns((pl.col("ls_gross") - pl.col("traded") * cost_bps / 1e4).alias("ls_net"))

    def sharpe(x: pl.Series) -> float | None:
        a = x.drop_nulls().to_numpy()
        return float(a.mean() / a.std(ddof=1) * math.sqrt(252)) if len(a) > 2 and a.std() > 0 else None

    yearly = (daily.join(ls, on="date", how="left").group_by(pl.col("date").dt.year().alias("year"))
                   .agg(pl.col("ic_fwd_vv_1").mean().alias("ic"), pl.col("ic_neutral").mean().alias("ic_neutral"),
                        (pl.col("ls_gross").mean() / pl.col("ls_gross").std() * math.sqrt(252)).alias("ls_sharpe_gross"),
                        (pl.col("ls_net").mean() / pl.col("ls_net").std() * math.sqrt(252)).alias("ls_sharpe_net"),
                        pl.len().alias("days"))
                   .sort("year"))
    return {
        "n_days": daily.height,
        "coverage": float(coverage["cov"].mean()) if coverage.height else 0.0,
        "ic": {t: _summary(daily[f"ic_{t}"], 5 if t == "fwd_vv_5" else 1) for t in TARGETS},
        "ic_neutral": _summary(daily["ic_neutral"]),
        "long_short": {"quantile": quantile, "cost_bps_per_side": cost_bps,
                       "ann_return_gross": float(ls["ls_gross"].mean() * 252) if ls.height else None,
                       "sharpe_gross": sharpe(ls["ls_gross"]), "sharpe_net": sharpe(ls["ls_net"]),
                       "daily_turnover": float(ls["traded"].mean() / 2) if ls.height else None},
        "yearly": yearly.to_dicts(),
    }
