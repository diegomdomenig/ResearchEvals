"""Point-in-time fundamentals and SIC codes from SEC EDGAR bulk archives.

Why SEC instead of Massive fundamentals: Massive covers ~99% of companies still alive today
but only ~20-35% of those that later delisted (survivorship), restates values, and
split-adjusts share counts/EPS to today. XBRL company facts include every filer since
~2009, carry each value with the filing that reported it, and are as-filed.

Steps:
  extract()  zip -> data/raw/sec_bulk/facts.parquet (first-reported value per
             cik/tag/unit/period) and submissions.parquet (SIC, names)
  build()    -> data/clean/fundamentals_sec.parquet: one row per (cik, period_end,
             period_type in {Q, FY}) with standardized fields, all first reported in the
             same filing, plus asof_date; and data/clean/sic.parquet

Usage: uv run python -m alpha_eval.sec [extract] [build]
"""
from __future__ import annotations

import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import polars as pl

from .config import CLEAN, RAW

BULK = RAW / "sec_bulk"
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-K405"}

# std field -> (kind, [tags in priority order]); kind: flow | instant | eps | shares_flow | shares_instant | dps
FIELDS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("flow", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                         "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
                         "RevenuesNetOfInterestExpense", "TotalRevenuesAndOtherIncome"]),
    "cost_of_revenue": ("flow", ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"]),
    "gross_profit": ("flow", ["GrossProfit"]),
    "sga": ("flow", ["SellingGeneralAndAdministrativeExpense"]),
    "rnd": ("flow", ["ResearchAndDevelopmentExpense"]),
    "operating_income": ("flow", ["OperatingIncomeLoss"]),
    "interest_expense": ("flow", ["InterestExpense", "InterestExpenseDebt"]),
    "pretax_income": ("flow", ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"]),
    "income_tax": ("flow", ["IncomeTaxExpenseBenefit"]),
    "net_income": ("flow", ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]),
    "depreciation_amortization": ("flow", ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                                           "DepreciationAmortizationAndAccretionNet"]),
    "cfo": ("flow", ["NetCashProvidedByUsedInOperatingActivities",
                     "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
    "capex": ("flow", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
    "cfi": ("flow", ["NetCashProvidedByUsedInInvestingActivities",
                     "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations"]),
    "cff": ("flow", ["NetCashProvidedByUsedInFinancingActivities",
                     "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations"]),
    "dividends_paid": ("flow", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"]),
    "buybacks": ("flow", ["PaymentsForRepurchaseOfCommonStock"]),
    "stock_issuance": ("flow", ["ProceedsFromIssuanceOfCommonStock"]),
    "stock_comp": ("flow", ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"]),
    "eps_basic": ("eps", ["EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted"]),
    "eps_diluted": ("eps", ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]),
    "dps_declared": ("dps", ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"]),
    "shares_basic_wavg": ("shares_flow", ["WeightedAverageNumberOfSharesOutstandingBasic"]),
    "shares_diluted_wavg": ("shares_flow", ["WeightedAverageNumberOfDilutedSharesOutstanding"]),
    "total_assets": ("instant", ["Assets"]),
    "current_assets": ("instant", ["AssetsCurrent"]),
    "cash": ("instant", ["CashAndCashEquivalentsAtCarryingValue",
                         "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"]),
    "receivables": ("instant", ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"]),
    "inventory": ("instant", ["InventoryNet"]),
    "ppe_net": ("instant", ["PropertyPlantAndEquipmentNet"]),
    "goodwill": ("instant", ["Goodwill"]),
    "intangibles": ("instant", ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"]),
    "total_liabilities": ("instant", ["Liabilities"]),
    "current_liabilities": ("instant", ["LiabilitiesCurrent"]),
    "accounts_payable": ("instant", ["AccountsPayableCurrent"]),
    "debt_current": ("instant", ["DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings"]),
    "debt_longterm": ("instant", ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]),
    "equity": ("instant", ["StockholdersEquity",
                           "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "retained_earnings": ("instant", ["RetainedEarningsAccumulatedDeficit"]),
    "treasury_stock": ("instant", ["TreasuryStockValue"]),
    "shares_outstanding": ("shares_instant", ["dei:EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"]),
}
UNIT = {"flow": "USD", "instant": "USD", "eps": "USD/shares", "dps": "USD/shares",
        "shares_flow": "shares", "shares_instant": "shares"}

_TAG_INDEX: dict[tuple[str, str], tuple[str, int]] = {}
for _std, (_kind, _tags) in FIELDS.items():
    for _prio, _t in enumerate(_tags):
        tax, tag = _t.split(":") if ":" in _t else ("us-gaap", _t)
        _TAG_INDEX[(tax, tag)] = (_std, _prio)


# ---------------------------------------------------------------- extract

_COLS = ["cik", "std", "prio", "tag", "start", "end", "val", "accn", "fy", "fp", "form", "filed"]


def _parse_member(zpath: str, members: list[str]) -> pl.DataFrame | None:
    """Parse a few companies; return their first-reported facts (companies never span chunks)."""
    cols: dict[str, list] = {c: [] for c in _COLS}
    with zipfile.ZipFile(zpath) as z:
        for name in members:
            try:
                j = json.loads(z.read(name))
            except Exception:
                continue
            cik = f"{int(j.get('cik', name[3:13])):010d}"
            for tax, facts in (j.get("facts") or {}).items():
                for tag, body in facts.items():
                    hit = _TAG_INDEX.get((tax, tag))
                    if not hit:
                        continue
                    std, prio = hit
                    want = UNIT[FIELDS[std][0]]
                    for unit, items in (body.get("units") or {}).items():
                        if unit != want:
                            continue
                        for it in items:
                            if it.get("form") not in FORMS or it.get("val") is None:
                                continue
                            for c, v in zip(_COLS, (cik, std, prio, tag, it.get("start"), it.get("end"),
                                                    float(it["val"]), it.get("accn"), it.get("fy"), it.get("fp"),
                                                    it.get("form"), it.get("filed"))):
                                cols[c].append(v)
    if not cols["cik"]:
        return None
    df = pl.DataFrame(cols, schema={"cik": pl.String, "std": pl.String, "prio": pl.Int32, "tag": pl.String,
                                    "start": pl.String, "end": pl.String, "val": pl.Float64, "accn": pl.String,
                                    "fy": pl.Int64, "fp": pl.String, "form": pl.String, "filed": pl.String})
    # First-reported value per (cik, tag, period): the earliest filing wins.
    return df.sort("filed", "accn").unique(["cik", "std", "tag", "start", "end"], keep="first", maintain_order=True)


def _needed_ciks() -> set[str]:
    p = pl.scan_parquet(CLEAN / "panel" / "*.parquet").filter(pl.col("type").is_in(["CS", "ADRC"]))
    return set(p.select("cik").drop_nulls().unique().collect()["cik"].to_list())


def extract(workers: int = 8) -> None:
    ciks = _needed_ciks()
    zpath = BULK / "companyfacts.zip"
    with zipfile.ZipFile(zpath) as z:
        members = [n for n in z.namelist() if n.startswith("CIK") and n[3:13] in ciks]
    print(f"companyfacts: {len(members)} of {len(ciks)} CIKs present")
    chunks = [members[i:i + 40] for i in range(0, len(members), 40)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for k, df in enumerate(ex.map(_parse_member, [str(zpath)] * len(chunks), chunks)):
            if df is not None:
                frames.append(df)
            if k % 50 == 0:
                print(f"  chunk {k + 1}/{len(chunks)}", flush=True)
    facts = pl.concat(frames).with_columns(
        pl.col("start").str.to_date(), pl.col("end").str.to_date(), pl.col("filed").str.to_date())
    facts.write_parquet(BULK / "facts.parquet")
    print(f"facts: {facts.height:,} rows")

    sub = []
    with zipfile.ZipFile(BULK / "submissions.zip") as z:
        names = set(z.namelist())
        for cik in sorted(ciks):
            n = f"CIK{cik}.json"
            if n not in names:
                continue
            j = json.loads(z.read(n))
            sub.append({"cik": cik, "sec_name": j.get("name"), "sic": j.get("sic") or None,
                        "sic_description": j.get("sicDescription") or None, "entity_type": j.get("entityType"),
                        "state_of_incorporation": j.get("stateOfIncorporation"),
                        "fiscal_year_end": j.get("fiscalYearEnd")})
    pl.DataFrame(sub).write_parquet(BULK / "submissions.parquet")
    print(f"submissions: {len(sub)} CIKs")


# ---------------------------------------------------------------- build

def _ptype(days: pl.Expr) -> pl.Expr:
    return (pl.when(days.is_between(80, 100)).then(pl.lit("Q"))
              .when(days.is_between(170, 190)).then(pl.lit("H"))
              .when(days.is_between(260, 285)).then(pl.lit("9M"))
              .when(days.is_between(350, 380)).then(pl.lit("FY"))
              .otherwise(None))


def build() -> None:
    tdays = pl.read_parquet(CLEAN / "trading_days.parquet")["date"].sort()
    f = pl.read_parquet(BULK / "facts.parquet")
    kind = pl.col("std").replace_strict({k: v[0] for k, v in FIELDS.items()})
    f = f.with_columns(kind.alias("kind"))

    # --- duration facts: highest-priority tag per (cik, std, start, end)
    d = (f.filter(pl.col("start").is_not_null())
          .with_columns(_ptype((pl.col("end") - pl.col("start")).dt.total_days()).alias("ptype"))
          .filter(pl.col("ptype").is_not_null())
          .sort("prio").unique(["cik", "std", "start", "end"], keep="first"))
    # Discrete quarters from year-to-date values sharing a fiscal-year start:
    #   Q2 = H - Q1, Q3 = 9M - H, Q4 = FY - 9M  (cash flows are usually reported only YTD).
    # Only dollar flows: per-share values are not additive across a split, so they're left null.
    ytd = (d.filter(pl.col("kind") == "flow").sort("cik", "std", "start", "end")
             .with_columns([pl.col(c).shift(1).over("cik", "std", "start").alias(f"prev_{c}")
                            for c in ("val", "filed", "ptype")]))
    step = (((pl.col("ptype") == "H") & (pl.col("prev_ptype") == "Q"))
            | ((pl.col("ptype") == "9M") & (pl.col("prev_ptype") == "H"))
            | ((pl.col("ptype") == "FY") & (pl.col("prev_ptype") == "9M")))
    derived = (ytd.filter(step)
                  .with_columns((pl.col("val") - pl.col("prev_val")).alias("val"),
                                pl.max_horizontal("filed", "prev_filed").alias("filed"),
                                pl.lit("Q").alias("ptype"), pl.lit(True).alias("derived"))
                  .drop("prev_val", "prev_filed", "prev_ptype"))
    # Weighted-average shares are not additive: Q4 takes the FY value as an approximation.
    q4_sh = (d.filter(pl.col("kind") == "shares_flow", pl.col("ptype") == "FY")
               .with_columns(pl.lit("Q").alias("ptype"), pl.lit(True).alias("derived")))
    dq = pl.concat([d.filter(pl.col("ptype").is_in(["Q", "FY"])).with_columns(pl.lit(False).alias("derived")),
                    derived, q4_sh], how="diagonal_relaxed")
    dq = dq.sort("derived").unique(["cik", "std", "end", "ptype"], keep="first")   # reported beats derived

    # --- instants: highest-priority tag per (cik, std, end)
    inst = (f.filter(pl.col("start").is_null()).sort("prio").unique(["cik", "std", "end"], keep="first"))

    # --- rows: one per (cik, period end, ptype); the filing that first reported the period defines it
    periods = dq.group_by("cik", "end", "ptype").agg(pl.col("filed").min().alias("filed0"))
    wide_d = dq.join(periods, on=["cik", "end", "ptype"]).filter(pl.col("filed") == pl.col("filed0"))
    meta = (wide_d.sort("derived").group_by("cik", "end", "ptype")
                  .agg(pl.col("filed0").first(), pl.col("accn").first(), pl.col("fy").first(),
                       pl.col("fp").first(), pl.col("form").first(), pl.col("derived").any().alias("has_derived")))
    vals = wide_d.pivot(on="std", index=["cik", "end", "ptype"], values="val", aggregate_function="first")
    rows = meta.join(vals, on=["cik", "end", "ptype"])
    # Balance-sheet items as of the period end, only if first reported in that same filing.
    # The cover-page share count is dated a few weeks after the period end, so it is matched by filing.
    bs = inst.filter(pl.col("std") != "shares_outstanding").join(
        periods.select("cik", "end", "filed0").unique(), on=["cik", "end"])
    bs = bs.filter(pl.col("filed") == pl.col("filed0"))
    bs = bs.pivot(on="std", index=["cik", "end"], values="val", aggregate_function="first")
    rows = rows.join(bs, on=["cik", "end"], how="left")
    so = (inst.filter(pl.col("std") == "shares_outstanding")
              .select("cik", "accn", pl.col("val").alias("shares_outstanding"),
                      pl.col("end").alias("shares_outstanding_date"))
              .unique(["cik", "accn"], keep="first"))
    rows = rows.join(so, on=["cik", "accn"], how="left")

    # asof: a filing dated d is public before the next open -> usable at the last trading day <= d.
    cal = pl.DataFrame({"asof_date": tdays}).sort("asof_date")
    rows = (rows.rename({"end": "period_end", "ptype": "period_type", "filed0": "filed_date"})
                .sort("filed_date")
                .join_asof(cal, left_on="filed_date", right_on="asof_date", strategy="backward"))
    cols = ["cik", "period_end", "period_type", "fy", "fp", "form", "accn", "filed_date", "asof_date",
            "has_derived", "shares_outstanding", "shares_outstanding_date"] + \
           [c for c in FIELDS if c != "shares_outstanding" and c in rows.columns]
    rows = rows.select(cols).sort("cik", "period_end", "period_type")
    rows.write_parquet(CLEAN / "fundamentals_sec.parquet")
    print(f"fundamentals_sec: {rows.height:,} rows, {rows['cik'].n_unique():,} CIKs")

    sub = pl.read_parquet(BULK / "submissions.parquet")
    sub.write_parquet(CLEAN / "sic.parquet")
    print(f"sic: {sub.height:,} CIKs, {sub['sic'].is_not_null().mean():.1%} with SIC")


if __name__ == "__main__":
    steps = sys.argv[1:] or ["extract", "build"]
    if "extract" in steps:
        extract()
    if "build" in steps:
        build()
