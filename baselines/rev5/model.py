"""Baseline: 5-day reversal. Score = -(sum of log close-to-close returns over the last 5 days)."""
import polars as pl


class Model:
    def predict(self, view):
        p = view.prices(lookback=5, columns=["sid", "ret_cc"])
        s = (p.group_by("sid").agg((-(pl.col("ret_cc").fill_null(0) + 1).log().sum()).alias("score")))
        return s.filter(pl.col("sid").is_in(view.universe()))
