"""Baseline: 12-1 momentum. Score = log return from t-252 to t-21 trading days."""
import polars as pl


class Model:
    def predict(self, view):
        p = view.prices(lookback=252, columns=["date", "sid", "ret_cc"])
        days = sorted(p["date"].unique().to_list())
        if len(days) < 252:
            return {}
        skip = days[-21]
        lr = (pl.col("ret_cc").fill_null(0) + 1).log()
        s = (p.filter(pl.col("date") < skip).group_by("sid")
              .agg(lr.sum().alias("score"), pl.len().alias("n"))
              .filter(pl.col("n") >= 180))
        return s.filter(pl.col("sid").is_in(view.universe())).select("sid", "score")
