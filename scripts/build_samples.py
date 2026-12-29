"""Rebuild the bundled sample CSVs from datasets that ship inside statsmodels and arch.

Run:  python scripts/build_samples.py
No network needed: both libraries include these series. Sources are listed in
tsplain/data/SOURCES.md.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "tsplain" / "data" / "samples"
OUT.mkdir(parents=True, exist_ok=True)


def quarter_dates(year, quarter):
    return pd.PeriodIndex.from_fields(year=year.astype(int), quarter=quarter.astype(int), freq="Q").to_timestamp()


def main() -> None:
    from statsmodels.datasets import co2, danish_data, interest_inflation, macrodata, nile

    # US quarterly macro data, 1959-2009
    macro = macrodata.load_pandas().data
    macro.insert(0, "date", quarter_dates(macro["year"], macro["quarter"]))
    macro = macro.drop(columns=["year", "quarter"])
    macro.to_csv(OUT / "us_macro_quarterly.csv", index=False, date_format="%Y-%m-%d")

    # Mauna Loa CO2, weekly -> monthly mean (seasonal example)
    c = co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    c.rename_axis("date").reset_index().to_csv(OUT / "co2_monthly.csv", index=False, date_format="%Y-%m-%d")

    # Nile river annual flow, 1871-1970 (structural break example)
    n = nile.load_pandas().data
    n = pd.DataFrame({"date": pd.to_datetime(n["year"].astype(int).astype(str) + "-01-01"), "volume": n["volume"]})
    n.to_csv(OUT / "nile_annual.csv", index=False, date_format="%Y-%m-%d")

    # Danish money demand data (Johansen & Juselius), the textbook VECM example
    d = danish_data.load_pandas().data.reset_index()
    d = d.rename(columns={d.columns[0]: "date"})
    d["date"] = pd.PeriodIndex(d["date"], freq="Q").to_timestamp() if not pd.api.types.is_datetime64_any_dtype(d["date"]) else d["date"]
    d.to_csv(OUT / "danish_money_quarterly.csv", index=False, date_format="%Y-%m-%d")

    # German interest rate and inflation, quarterly (Lutkepohl), VAR example
    ii = interest_inflation.load_pandas().data
    ii.insert(0, "date", quarter_dates(ii["year"], ii["quarter"]))
    ii = ii.drop(columns=["year", "quarter"]).rename(columns={"Dp": "inflation", "R": "interest_rate"})
    ii.to_csv(OUT / "germany_rates_inflation_quarterly.csv", index=False, date_format="%Y-%m-%d")

    from arch.data import core_cpi, sp500, wti

    # US core CPI (FRED CPILFESL), monthly, with year-on-year inflation
    cpi = core_cpi.load()
    cpi = cpi.rename(columns={cpi.columns[0]: "core_cpi"})
    cpi["inflation_yoy"] = (cpi["core_cpi"].pct_change(12) * 100).round(3)
    cpi.rename_axis("date").reset_index().dropna().to_csv(OUT / "us_core_cpi_monthly.csv", index=False, date_format="%Y-%m-%d")

    # S&P 500 daily close and percent returns (volatility example)
    sp = sp500.load()[["Adj Close"]].rename(columns={"Adj Close": "close"})
    sp["return_pct"] = (sp["close"].pct_change() * 100).round(5)
    sp.rename_axis("date").reset_index().dropna().to_csv(OUT / "sp500_daily.csv", index=False, date_format="%Y-%m-%d")

    # WTI crude oil price (FRED DCOILWTICO), monthly average
    oil = wti.load()
    oil = oil.rename(columns={oil.columns[0]: "oil_price"})["oil_price"].resample("MS").mean()
    oil.round(3).rename_axis("date").reset_index().to_csv(OUT / "wti_oil_monthly.csv", index=False, date_format="%Y-%m-%d")

    # Inflation, interest rate and oil price together, quarterly 1986-2009 (the spec's VAR example)
    q = macro.set_index("date")[["infl", "tbilrate"]].rename(columns={"infl": "inflation", "tbilrate": "interest_rate"})
    oil_q = oil.resample("QS").mean().rename("oil_price")
    combo = q.join(oil_q, how="inner").dropna().round(3)
    combo.rename_axis("date").reset_index().to_csv(OUT / "us_inflation_rates_oil_quarterly.csv", index=False, date_format="%Y-%m-%d")

    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.name}: {sum(1 for _ in open(f)) - 1} rows")


if __name__ == "__main__":
    main()
