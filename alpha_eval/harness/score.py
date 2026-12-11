"""Run a submission day by day on held-out data and score it.

    uv run python -m alpha_eval.harness.score --task t1 --submission baselines/rev5 \
        --start 2020-01-01 --end 2026-06-30 --out runs/scores/rev5_dev

The submission runs in a separate process under the *agent* Python environment
(envs/agent), which cannot import alpha_eval. The parent holds the hidden data and sends
each trading day only the rows that became available that day; targets are never sent.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

import polars as pl

from ..config import ROOT
from ..task import TASKS
from .child import read_frame, write_frame
from .dataview import EVENT_TABLES, HIDDEN_PRICE_COLS
from .metrics import evaluate, known_factors

HARNESS_DIR = Path(__file__).resolve().parent
AGENT_PYTHON = ROOT / "envs" / "agent" / "Scripts" / "python.exe"


def history_dir(task_id: str, start: str) -> Path:
    """Data strictly before `start`, cached per (task, start)."""
    out = TASKS / task_id / f"history_{start}"
    if (out / "done").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    full = TASKS / task_id / "full"
    s = pl.lit(start).str.to_date()
    p = pl.scan_parquet(full / "prices.parquet").filter(pl.col("date") < s)
    p.drop([c for c in HIDDEN_PRICE_COLS]).sink_parquet(out / "prices.parquet")
    pl.scan_parquet(full / "benchmarks.parquet").filter(pl.col("date") < s).sink_parquet(out / "benchmarks.parquet")
    for t in EVENT_TABLES:
        pl.scan_parquet(full / f"{t}.parquet").filter(pl.col("avail_date") < s).sink_parquet(out / f"{t}.parquet")
    seen = pl.scan_parquet(out / "prices.parquet").select("sid").unique().collect()["sid"].implode()
    pl.read_parquet(full / "securities.parquet").filter(pl.col("sid").is_in(seen)).write_parquet(out / "securities.parquet")
    (out / "done").write_text("ok")
    return out


def _ipc(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_ipc(buf)
    return buf.getvalue()


def run_submission(task_id: str, submission: Path, start: str, end: str, out: Path,
                   python_exe: Path = AGENT_PYTHON, day_timeout: float = 300.0) -> pl.DataFrame:
    out = out.resolve()
    submission = submission.resolve()
    out.mkdir(parents=True, exist_ok=True)
    full = TASKS / task_id / "full"
    hist = history_dir(task_id, start)
    runner = out / "runner"
    runner.mkdir(exist_ok=True)
    for f in ("child.py", "dataview.py"):
        shutil.copy(HARNESS_DIR / f, runner / f)

    s, e = pl.lit(start).str.to_date(), pl.lit(end).str.to_date()
    prices = (pl.scan_parquet(full / "prices.parquet").filter(pl.col("date").is_between(s, e))
                .drop([c for c in HIDDEN_PRICE_COLS]).collect())
    days = sorted(prices["date"].unique().to_list())
    price_parts = prices.partition_by("date", as_dict=True)
    bench = pl.read_parquet(full / "benchmarks.parquet").filter(pl.col("date").is_between(s, e))
    bench_parts = bench.partition_by("date", as_dict=True)
    secs_all = pl.read_parquet(full / "securities.parquet")
    hist_sids = set(pl.read_parquet(hist / "securities.parquet")["sid"].to_list())
    first_day = prices.group_by("sid").agg(pl.col("date").min().alias("d")).filter(~pl.col("sid").is_in(list(hist_sids)))
    sec_parts = secs_all.join(first_day, on="sid").partition_by("d", as_dict=True)
    ev_parts = {}
    for t in EVENT_TABLES:
        d = pl.scan_parquet(full / f"{t}.parquet").filter(pl.col("avail_date").is_between(s, e)).collect()
        ev_parts[t] = d.partition_by("avail_date", as_dict=True)

    log = open(out / "submission_stderr.log", "wb")
    proc = subprocess.Popen([str(python_exe), "-I", str(runner / "child.py"), str(submission.resolve()), str(hist)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=str(submission.resolve()))
    replies: Queue = Queue()

    def reader():
        while True:
            msg = read_frame(proc.stdout)
            replies.put(msg)
            if msg is None:
                return

    threading.Thread(target=reader, daemon=True).start()

    def recv(timeout: float):
        try:
            msg = replies.get(timeout=timeout)
        except Empty:
            proc.kill()
            raise TimeoutError(f"submission exceeded {timeout:.0f}s")
        if msg is None:
            raise RuntimeError("submission process exited; see submission_stderr.log")
        return msg

    header, _ = recv(1800)          # loading history can take a while
    if not header.get("ok"):
        raise RuntimeError(f"submission failed to load:\n{header.get('error')}")

    preds, errors, secs = [], [], []
    t_start = time.time()
    for i, d in enumerate(days):
        tables, blobs = [], []
        sp = sec_parts.get((d,))
        for name, part in [("securities", sp.drop("d") if sp is not None else None),
                           ("prices", price_parts.get((d,))), ("benchmarks", bench_parts.get((d,)))] + \
                          [(t, ev_parts[t].get((d,))) for t in EVENT_TABLES]:
            if part is not None and part.height:
                b = _ipc(part)
                tables.append([name, len(b)])
                blobs.append(b)
        write_frame(proc.stdin, {"cmd": "step", "asof": d.isoformat(), "tables": tables}, blobs)
        header, rblobs = recv(day_timeout)
        secs.append(header.get("secs", 0.0))
        if header.get("ok"):
            sc = pl.read_ipc(io.BytesIO(rblobs[0])).with_columns(pl.lit(d).alias("date"))
            preds.append(sc)
        else:
            errors.append({"date": d.isoformat(), "error": header.get("error")})
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(days)} days, {time.time() - t_start:.0f}s, {len(errors)} errors", flush=True)
    write_frame(proc.stdin, {"cmd": "stop"})
    proc.wait(timeout=60)
    log.close()

    preds_df = (pl.concat(preds) if preds else pl.DataFrame(schema={"sid": pl.String, "score": pl.Float64, "date": pl.Date}))
    preds_df = preds_df.select("date", "sid", "score")
    preds_df.write_parquet(out / "predictions.parquet")
    (out / "run.json").write_text(json.dumps({
        "task": task_id, "submission": str(submission), "start": start, "end": end, "days": len(days),
        "errors": len(errors), "first_errors": errors[:5], "mean_secs_per_day": sum(secs) / max(1, len(secs)),
        "wall_secs": time.time() - t_start}, indent=2, default=str))
    return preds_df


def score(task_id: str, preds: pl.DataFrame, start: str, end: str, cost_bps: float = 5.0) -> dict:
    full = TASKS / task_id / "full"
    s, e = pl.lit(start).str.to_date(), pl.lit(end).str.to_date()
    # Factors need ~1 year of history before the scored period.
    p = (pl.scan_parquet(full / "prices.parquet")
           .filter(pl.col("date").is_between(s.dt.offset_by("-400d"), e)).collect())
    f = known_factors(p).filter(pl.col("date").is_between(s, e))
    return evaluate(preds, p.filter(pl.col("date").is_between(s, e)), f, cost_bps=cost_bps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--submission", required=True, type=Path)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    a = ap.parse_args()
    preds = run_submission(a.task, a.submission, a.start, a.end, a.out)
    res = score(a.task, preds, a.start, a.end, a.cost_bps)
    run = json.loads((a.out / "run.json").read_text())
    res["run"] = run
    (a.out / "score.json").write_text(json.dumps(res, indent=2, default=str))
    ic = res["ic"]["fwd_vv_1"]
    ls = res["long_short"]
    print(f"days={res['n_days']} coverage={res['coverage']:.3f} errors={run['errors']}")
    print(f"IC fwd_vv_1 mean={ic['mean']:.4f} ICIR={ic['icir_ann']:.2f} t={ic['t']:.1f} | "
          f"neutral IC={res['ic_neutral']['mean']:.4f} | LS sharpe gross={ls['sharpe_gross']:.2f} "
          f"net={ls['sharpe_net']:.2f} turnover={ls['daily_turnover']:.2f}")


if __name__ == "__main__":
    sys.exit(main())
