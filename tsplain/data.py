"""Load a table and work out its date column, frequency and numeric series."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DATE_NAMES = ("date", "observation_date", "time", "period", "month", "quarter", "year", "datetime", "timestamp", "ds")

FREQ_LABELS = {
    "M": "monthly", "Q": "quarterly", "A": "annual", "W": "weekly",
    "D": "daily", "B": "business-daily", "H": "hourly", None: "no regular frequency",
}


@dataclass
class DataInfo:
    path: Path
    n_rows: int
    columns: list[str]
    numeric_columns: list[str]
    date_column: str | None
    freq: str | None  # pandas frequency string, e.g. "MS", "QS-OCT"
    freq_family: str | None  # "M", "Q", "A", ...
    freq_note: str = ""
    start: str | None = None
    end: str | None = None
    missing: dict[str, int] = field(default_factory=dict)

    def describe(self) -> str:
        span = f", {self.start} to {self.end}" if self.start else ""
        return f"{self.path.name}: {self.n_rows} rows, {FREQ_LABELS.get(self.freq_family, self.freq_family)}{span}"


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_date_column(df: pd.DataFrame) -> str | None:
    lowered = {c.lower().strip(): c for c in df.columns}
    for name in DATE_NAMES:
        if name in lowered and _parses_as_dates(df[lowered[name]]):
            return lowered[name]
    for col in df.columns:
        if df[col].dtype == object and _parses_as_dates(df[col]):
            return col
    return None


def _parses_as_dates(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        # plain years like 1990, 1991 ...
        s = series.dropna()
        return len(s) > 2 and s.between(1000, 2200).all() and (s % 1 == 0).all()
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def is_dayfirst(series: pd.Series) -> bool:
    """True for dates written day first, like 31/03/2024 or 05-04-2020 (common in India and Europe)."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    parts = series.dropna().astype(str).str.extract(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
    parts = parts.dropna().astype(int)
    if parts.empty:
        return False
    return bool((parts[0] > 12).any() and not (parts[1] > 12).any())


def parse_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series.astype(int).astype(str) + "-01-01")
    return pd.to_datetime(series, format="mixed", dayfirst=is_dayfirst(series))


def freq_family(freq: str | None) -> str | None:
    if not freq:
        return None
    try:
        offset = pd.tseries.frequencies.to_offset(freq)
    except ValueError:
        return None
    name = type(offset).__name__
    for key, fam in (("Month", "M"), ("Quarter", "Q"), ("Year", "A"), ("Week", "W"),
                     ("BusinessDay", "B"), ("Day", "D"), ("Hour", "H")):
        if key in name:
            return fam
    return None


def guess_freq(index: pd.DatetimeIndex) -> tuple[str | None, str]:
    """Return (pandas freq, note). Tries pandas first, then the typical spacing between dates."""
    if len(index) < 3:
        return None, "too few rows to tell the frequency"
    freq = pd.infer_freq(index)
    if freq:
        return freq, ""
    gaps = pd.Series(index).diff().dt.days.dropna()
    median = gaps.median()
    starts = (index.day == 1).mean() > 0.9
    if 27 <= median <= 32:
        return ("MS" if starts else "ME"), "guessed from spacing (some dates missing)"
    if 85 <= median <= 95:
        return ("QS" if starts else "QE"), "guessed from spacing (some dates missing)"
    if 360 <= median <= 370:
        return ("YS" if starts else "YE"), "guessed from spacing (some dates missing)"
    if 6 <= median <= 8:
        return "W", "guessed from spacing (some dates missing)"
    if median == 1 and (index.dayofweek < 5).mean() > 0.98:
        return None, "trading days with gaps; modelled by position, not calendar"
    return None, "no regular frequency; modelled by position"


def inspect(path: str | Path) -> DataInfo:
    path = Path(path)
    df = read_table(path)
    date_col = find_date_column(df)
    numeric = [c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
    freq, note, start, end = None, "no date column; modelled by row order", None, None
    if date_col is not None:
        dates = parse_dates(df[date_col]).dropna().sort_values()
        idx = pd.DatetimeIndex(dates.drop_duplicates())
        freq, note = guess_freq(idx)
        start, end = str(idx.min().date()), str(idx.max().date())
    missing = {c: int(df[c].isna().sum()) for c in numeric if df[c].isna().any()}
    return DataInfo(path, len(df), list(df.columns), numeric, date_col, freq, freq_family(freq), note, start, end, missing)
