"""Where data comes from: your own file, bundled samples, FRED or Kaggle.

A data source is written as one string, so it works the same on the command line
and in the app:

    path/to/file.csv            your own file (CSV, TSV, Excel, Parquet)
    sample:us_macro_quarterly   a bundled sample (see `tsplain datasets`)
    fred:CPIAUCSL,FEDFUNDS      FRED series, merged on date (no API key needed)
    fred:india_cpi              a named FRED preset (see FRED_PRESETS)
    kaggle:owner/dataset        a Kaggle dataset (needs the kaggle CLI and your API token)

Downloads are saved under ~/.tsplain/datasets and reused; pass refresh=True to fetch again.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

SAMPLES: dict[str, dict] = {
    "us_macro_quarterly": {
        "file": "us_macro_quarterly.csv",
        "about": "US quarterly macro data 1959-2009: real GDP, consumption, investment, CPI, inflation, T-bill rate, unemployment.",
        "try": "forecast infl with ARIMA(1,0,1) for 8 quarters",
    },
    "us_inflation_rates_oil_quarterly": {
        "file": "us_inflation_rates_oil_quarterly.csv",
        "about": "US inflation, 3-month T-bill rate and WTI oil price, quarterly 1986-2009.",
        "try": "VAR with 2 lags on inflation, interest_rate and oil_price, 8 steps ahead",
    },
    "us_core_cpi_monthly": {
        "file": "us_core_cpi_monthly.csv",
        "about": "US core CPI (FRED CPILFESL) and year-on-year core inflation, monthly 1958-2018.",
        "try": "auto arima on inflation_yoy, forecast 24 months",
    },
    "co2_monthly": {
        "file": "co2_monthly.csv",
        "about": "Mauna Loa CO2, monthly 1958-2001. Strong trend and yearly seasonality.",
        "try": "seasonal arima (1,1,1)(0,1,1)[12] on co2 for 36 months",
    },
    "germany_rates_inflation_quarterly": {
        "file": "germany_rates_inflation_quarterly.csv",
        "about": "German inflation and interest rate, quarterly 1972-1998 (Lutkepohl).",
        "try": "VAR on inflation and interest_rate, choose lags by AIC, 8 quarters",
    },
    "danish_money_quarterly": {
        "file": "danish_money_quarterly.csv",
        "about": "Danish money demand data (Johansen-Juselius), quarterly 1974-1987. Classic cointegration example.",
        "try": "VECM on lrm, lry, ibo and ide with 1 lag, rank auto, 8 steps",
    },
    "sp500_daily": {
        "file": "sp500_daily.csv",
        "about": "S&P 500 daily close and percent returns, 1999-2018.",
        "try": "GARCH(1,1) volatility of return_pct with student t errors for 10 days",
    },
    "wti_oil_monthly": {
        "file": "wti_oil_monthly.csv",
        "about": "WTI crude oil price, monthly average 1986-2019.",
        "try": "exponential smoothing on oil_price with damped additive trend, 12 months",
    },
    "nile_annual": {
        "file": "nile_annual.csv",
        "about": "Nile river annual flow, 1871-1970.",
        "try": "local level unobserved components model on volume, 10 years",
    },
}

# Named FRED series. Any FRED series ID also works directly, e.g. fred:GS10.
# FRED retires some international series over time; if one stops working, search
# fred.stlouisfed.org for the current ID.
FRED_PRESETS: dict[str, tuple[str, str]] = {
    "us_cpi": ("CPIAUCSL", "US CPI, all items, monthly"),
    "us_core_cpi": ("CPILFESL", "US core CPI, monthly"),
    "fed_funds": ("FEDFUNDS", "Effective federal funds rate, monthly"),
    "us_10y": ("GS10", "US 10-year Treasury yield, monthly"),
    "us_unemployment": ("UNRATE", "US unemployment rate, monthly"),
    "us_real_gdp": ("GDPC1", "US real GDP, quarterly"),
    "wti_oil": ("MCOILWTICO", "WTI crude oil price, monthly"),
    "brent_oil": ("MCOILBRENTEU", "Brent crude oil price, monthly"),
    "india_cpi": ("INDCPIALLMINMEI", "India CPI, monthly (OECD)"),
    "india_10y": ("INDIRLTLT01STM", "India 10-year government bond yield, monthly (OECD)"),
    "inr_usd": ("EXINUS", "Indian rupees per US dollar, monthly"),
    "india_real_gdp": ("NGDPRSAXDCINQ", "India real GDP, quarterly"),
}

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def sample_path(name: str) -> Path:
    if name not in SAMPLES:
        raise KeyError(f"no sample called '{name}'. Samples: {', '.join(SAMPLES)}")
    return Path(__file__).resolve().parent / "data" / "samples" / SAMPLES[name]["file"]


def resolve(source: str, refresh: bool = False) -> Path:
    """Turn a data source string into a local file path, downloading and caching if needed."""
    source = source.strip()
    lower = source.lower()
    if lower.startswith("sample:"):
        return sample_path(source.split(":", 1)[1])
    if lower.startswith("fred:"):
        return fetch_fred(source.split(":", 1)[1], refresh=refresh)
    if lower.startswith("kaggle:"):
        return fetch_kaggle(source.split(":", 1)[1], refresh=refresh)
    path = Path(source).expanduser()
    if path.exists():
        return path
    if source in SAMPLES:
        return sample_path(source)
    raise FileNotFoundError(f"can't find data '{source}'. Give a file path, sample:<name>, fred:<ID> or kaggle:<owner/dataset>.")


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------

# FRED's edge drops requests whose User-Agent it doesn't recognise (a custom name like
# "tsplain/0.1" gets the connection reset or left hanging), so send a common client name.
USER_AGENT = "curl/8.7.1"


def _download(url: str, timeout: int = 30, attempts: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
                return resp.read()
        except (TimeoutError, OSError) as exc:  # URLError is an OSError
            last = exc
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
    raise ConnectionError(f"couldn't download {url} after {attempts} tries: {last}") from last


def _fred_series(series_id: str) -> pd.DataFrame:
    raw = _download(FRED_URL.format(series=series_id))
    df = pd.read_csv(io.BytesIO(raw))
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    value_col = [c for c in df.columns if c != date_col][0]
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col]),
        series_id: pd.to_numeric(df[value_col].replace(".", None), errors="coerce"),
    })
    return out.set_index("date")


def _coarsest_rule(frames: list[pd.DataFrame]) -> str | None:
    spacing = []
    for f in frames:
        gaps = f.index.to_series().diff().dt.days.dropna()
        spacing.append(gaps.median() if len(gaps) else 0)
    worst = max(spacing) if spacing else 0
    if worst >= 360:
        return "YS"
    if worst >= 85:
        return "QS"
    if worst >= 27:
        return "MS"
    if worst >= 6:
        return "W"
    return None


def fetch_fred(spec: str, refresh: bool = False) -> Path:
    ids = [s.strip() for s in re.split(r"[,+ ]+", spec) if s.strip()]
    ids = [FRED_PRESETS[i.lower()][0] if i.lower() in FRED_PRESETS else i.upper() for i in ids]
    target = config.datasets_dir() / "fred" / (("_".join(ids)) + ".csv")
    if target.exists() and not refresh:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    frames = [_fred_series(i) for i in ids]
    rule = _coarsest_rule(frames) if len(frames) > 1 else None
    note = ""
    if rule:
        frames = [f.resample(rule).mean() for f in frames]
        note = f"series averaged to a common frequency ({rule})"
    merged = pd.concat(frames, axis=1, join="outer").sort_index()
    if len(frames) > 1:
        merged = merged.dropna(how="any")
    merged.rename_axis("date").reset_index().to_csv(target, index=False, date_format="%Y-%m-%d")
    _write_meta(target, {"source": "FRED", "series": ids, "url": [FRED_URL.format(series=i) for i in ids], "note": note})
    return target


# ---------------------------------------------------------------------------
# Kaggle
# ---------------------------------------------------------------------------

def fetch_kaggle(spec: str, refresh: bool = False) -> Path:
    """kaggle:owner/dataset or kaggle:owner/dataset/file.csv.

    Needs the official kaggle CLI (uv sync --extra kaggle) and your API token in
    ~/.kaggle/kaggle.json (Kaggle > Settings > Create New Token). tsplain never
    asks for or stores the token itself.
    """
    parts = spec.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError("write kaggle:owner/dataset or kaggle:owner/dataset/file.csv")
    owner, name, inner = parts[0], parts[1], "/".join(parts[2:])
    folder = config.datasets_dir() / "kaggle" / owner / name
    if refresh and folder.exists():
        shutil.rmtree(folder)
    if not folder.exists() or not any(folder.rglob("*")):
        if shutil.which("kaggle") is None:
            raise RuntimeError("the kaggle CLI isn't installed. Run: uv sync --extra kaggle (or pip install kaggle), then put your API token in ~/.kaggle/kaggle.json")
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", f"{owner}/{name}", "-p", str(folder), "--unzip"], check=True)
        _write_meta(folder / "dataset.csv", {"source": "Kaggle", "dataset": f"{owner}/{name}"})
    if inner:
        path = folder / inner
        if not path.exists():
            raise FileNotFoundError(f"{inner} isn't in {owner}/{name}. Files: {_tables(folder)}")
        return path
    tables = _tables(folder)
    if len(tables) == 1:
        return folder / tables[0]
    raise ValueError(f"{owner}/{name} has several files; pick one, e.g. kaggle:{owner}/{name}/{tables[0] if tables else 'file.csv'}. Files: {tables}")


def _tables(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".parquet", ".tsv"})


def _write_meta(target: Path, meta: dict) -> None:
    meta["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    target.with_suffix(".source.json").write_text(json.dumps(meta, indent=2))


def cached() -> list[Path]:
    root = config.datasets_dir()
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".parquet"})
