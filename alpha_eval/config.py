"""Project paths and global constants."""
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # exact API payloads, cached per request unit (resumable)
CLEAN = DATA / "clean"      # point-in-time, analysis-ready tables

# Earliest dates offered by Massive for each dataset (from the docs / probes).
BARS_START = "2003-09-10"
FUNDAMENTALS_START = "2009-01-01"
NEWS_START = "2009-04-01"
EARNINGS_START = "2010-01-01"


def env(name: str) -> str | None:
    """Read a setting from the environment, else from the project's .env file."""
    import os
    if os.environ.get(name):
        return os.environ[name].strip()
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def read_raw(pattern: str, base: Path = RAW) -> pl.DataFrame:
    """Read and stack raw unit files whose schemas may differ (empty units, new columns)."""
    frames = [pl.read_parquet(f) for f in sorted(base.glob(pattern))]
    frames = [f for f in frames if f.height > 0]
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")
