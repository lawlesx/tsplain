import pandas as pd
import pytest

from tsplain import datasets
from tsplain.data import inspect


def test_samples_load():
    for name in datasets.SAMPLES:
        info = inspect(datasets.sample_path(name))
        assert info.numeric_columns and info.date_column == "date", name


def test_monthly_with_gaps_is_guessed(tmp_path):
    dates = pd.date_range("2000-01-01", periods=60, freq="MS").delete([10, 30])
    p = tmp_path / "gappy.csv"
    pd.DataFrame({"month": dates.strftime("%Y-%m-%d"), "x": range(58)}).to_csv(p, index=False)
    info = inspect(p)
    assert info.freq == "MS" and "guessed" in info.freq_note


def test_year_column(tmp_path):
    p = tmp_path / "annual.csv"
    pd.DataFrame({"year": range(1990, 2020), "gdp": range(30)}).to_csv(p, index=False)
    info = inspect(p)
    assert info.date_column == "year" and info.freq_family == "A"


def test_fred_fetch_merges_and_caches(monkeypatch):
    calls = []

    def fake_download(url, timeout=60):
        calls.append(url)
        sid = url.split("id=")[1]
        if sid == "CPIAUCSL":
            rows = "\n".join(f"2020-{m:02d}-01,{100 + m}" for m in range(1, 13))
        else:  # quarterly series
            rows = "\n".join(f"2020-{m:02d}-01,{1 + m / 10}" for m in (1, 4, 7, 10))
        return f"observation_date,{sid}\n{rows}\n".encode()

    monkeypatch.setattr(datasets, "_download", fake_download)
    path = datasets.resolve("fred:CPIAUCSL,GDPC1")
    df = pd.read_csv(path)
    assert list(df.columns) == ["date", "CPIAUCSL", "GDPC1"] and len(df) == 4
    datasets.resolve("fred:CPIAUCSL,GDPC1")
    assert len(calls) == 2  # second call used the saved copy


def test_fred_preset_names(monkeypatch):
    monkeypatch.setattr(datasets, "_download", lambda url, timeout=60: b"DATE,INDCPIALLMINMEI\n2020-01-01,1\n2020-02-01,.\n")
    path = datasets.resolve("fred:india_cpi")
    assert path.name == "INDCPIALLMINMEI.csv"


def test_unknown_source():
    with pytest.raises(FileNotFoundError):
        datasets.resolve("no_such_file.csv")
