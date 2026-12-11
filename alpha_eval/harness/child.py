"""Submission runner, executed in the agent's Python environment (no access to alpha_eval).

    python child.py <submission_dir> <history_dir>

Loads <submission_dir>/model.py, builds a Store from <history_dir> (data before the scored
period), then serves the parent over stdin/stdout:

  parent -> child: frame{"cmd": "step", "asof": "YYYY-MM-DD", "tables": [[name, nbytes], ...]}
                   followed by Arrow IPC blobs (new rows that became available on asof)
                   frame{"cmd": "stop"}
  child -> parent: frame{"ok": true, "secs": float, "nbytes": n} + Arrow IPC blob of (sid, score)
                   or frame{"ok": false, "error": "..."}

A frame is a 4-byte big-endian header length, a JSON header, then the blobs. The submission's
own prints go to stderr so they cannot corrupt the protocol stream.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataview import DataView, Store  # noqa: E402


def read_frame(f) -> tuple[dict, list[bytes]] | None:
    raw = f.read(4)
    if len(raw) < 4:
        return None
    (n,) = struct.unpack(">I", raw)
    header = json.loads(f.read(n))
    blobs = [f.read(size) for _, size in header.get("tables", [])]
    return header, blobs


def write_frame(f, header: dict, blobs: list[bytes] = ()) -> None:
    h = json.dumps(header).encode()
    f.write(struct.pack(">I", len(h)) + h)
    for b in blobs:
        f.write(b)
    f.flush()


def to_scores(out) -> pl.DataFrame:
    """Accept dict sid->score, pandas Series (index sid), or a DataFrame with sid, score."""
    if isinstance(out, dict):
        df = pl.DataFrame({"sid": list(out.keys()), "score": [float(v) for v in out.values()]})
    elif isinstance(out, pl.DataFrame):
        df = out.select(pl.col("sid").cast(pl.String), pl.col("score").cast(pl.Float64))
    else:
        try:
            import pandas as pd
        except ImportError:
            pd = None
        if pd is not None and isinstance(out, pd.Series):
            df = pl.DataFrame({"sid": [str(i) for i in out.index], "score": out.astype(float).to_numpy()})
        elif pd is not None and isinstance(out, pd.DataFrame):
            df = pl.from_pandas(out[["sid", "score"]]).with_columns(pl.col("score").cast(pl.Float64))
        else:
            raise TypeError(f"predict() returned unsupported type {type(out)!r}")
    return df.filter(pl.col("score").is_finite()).unique("sid", keep="first")


def main() -> None:
    sub_dir, hist_dir = Path(sys.argv[1]), Path(sys.argv[2])
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                              # user prints -> stderr
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer

    try:
        store = Store.from_dir(hist_dir)
        sys.path.insert(0, str(sub_dir))
        spec = importlib.util.spec_from_file_location("submission_model", sub_dir / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Model()
        write_frame(proto_out, {"ok": True, "ready": True})
    except Exception:
        write_frame(proto_out, {"ok": False, "error": traceback.format_exc()[-4000:]})
        return

    while True:
        msg = read_frame(proto_in)
        if msg is None or msg[0].get("cmd") == "stop":
            return
        header, blobs = msg
        for (name, _), blob in zip(header["tables"], blobs):
            df = pl.read_ipc(io.BytesIO(blob))
            if name == "prices":
                store.add_prices(df)
            elif name == "securities":
                store.add_securities(df)
            elif name == "benchmarks":
                store.add_benchmarks(df)
            else:
                store.add_events(name, df)
        asof = dt.date.fromisoformat(header["asof"])
        t0 = time.perf_counter()
        try:
            scores = to_scores(model.predict(DataView(store, asof)))
            buf = io.BytesIO()
            scores.write_ipc(buf)
            b = buf.getvalue()
            write_frame(proto_out, {"ok": True, "secs": time.perf_counter() - t0, "tables": [["scores", len(b)]]}, [b])
        except Exception:
            write_frame(proto_out, {"ok": False, "secs": time.perf_counter() - t0,
                                    "error": traceback.format_exc()[-4000:]})


if __name__ == "__main__":
    main()
