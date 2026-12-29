import subprocess
import sys

import pandas as pd
import pytest

from tsplain import datasets, parser, registry, runner
from tsplain.data import inspect
from tsplain.outline import Outline

CASES = [
    ("arima", "us_macro_quarterly", "ARIMA(1,1,1) on infl for 4 quarters"),
    ("sarima", "co2_monthly", "seasonal arima (1,1,1)(0,1,1)[12] on co2 for 12 months"),
    ("auto_arima", "us_macro_quarterly", "auto arima on infl, max p 2, max q 2, 4 quarters"),
    ("ets", "co2_monthly", "exponential smoothing with additive trend and additive seasonality on co2, 12 months"),
    ("theta", "co2_monthly", "theta on co2, deseasonalize, 12 months"),
    ("ucm", "nile_annual", "local level model on volume, 5 years"),
    ("var", "us_inflation_rates_oil_quarterly", "VAR with 2 lags on inflation, interest_rate and oil_price, 4 steps"),
    ("vecm", "danish_money_quarterly", "VECM on lrm, lry, ibo, ide with 1 lag and rank 1, 4 steps"),
    ("garch", "sp500_daily", "GARCH(1,1) on return_pct with t errors for 5 days"),
]


@pytest.mark.parametrize("key,sample,request_text", CASES)
def test_every_model_runs(key, sample, request_text, tmp_path):
    path = datasets.sample_path(sample)
    o = Outline.create(request_text, path, parser.parse(request_text, inspect(path)))
    assert o.model.value == key, o.render()
    o.confirm()
    result = runner.run(o, out_dir=tmp_path / "run")
    spec = registry.get(key)
    names = [c for c in result.forecast.columns if not c.endswith(("_lower", "_upper"))]
    assert len(names) == len(o.series.value)
    assert len(result.forecast) == o.params["horizon"].value
    assert result.forecast[names].notna().all().all()
    for f in ["chart.png", "forecast.csv", "summary.txt", "code.py", "outline.json"]:
        assert (tmp_path / "run" / f).exists()
    assert spec.name


def test_cache_reuses_fit(tmp_path):
    req = "ARIMA(1,0,1) on infl for 4 quarters"
    path = datasets.sample_path("us_macro_quarterly")
    o = Outline.create(req, path, parser.parse(req, inspect(path)))
    o.confirm()
    first = runner.run(o, out_dir=tmp_path / "a")
    second = runner.run(o, out_dir=tmp_path / "b")
    assert not first.from_cache and second.from_cache
    assert first.model_path is not None and first.model_path.exists()
    pd.testing.assert_frame_equal(first.forecast, second.forecast)
    o.set("q", "0")
    o.confirm()
    assert not runner.run(o, out_dir=tmp_path / "c").from_cache


def test_saved_code_runs_on_its_own(tmp_path):
    req = "VAR with 1 lag on inflation and interest_rate, 3 steps"
    path = datasets.sample_path("germany_rates_inflation_quarterly")
    o = Outline.create(req, path, parser.parse(req, inspect(path)))
    o.confirm()
    result = runner.run(o, out_dir=tmp_path / "run")
    out = subprocess.run([sys.executable, str(tmp_path / "run" / "code.py")], capture_output=True, text=True, check=True)
    assert "inflation" in out.stdout and "interest_rate" in out.stdout


def test_failure_is_reported_plainly(tmp_path):
    req = "VECM on lrm and lry with rank auto, 4 steps"
    path = datasets.sample_path("danish_money_quarterly")
    o = Outline.create(req, path, parser.parse(req, inspect(path)))
    o.set("deterministic", "n")
    o.confirm()
    try:
        runner.run(o, out_dir=tmp_path / "run")
    except runner.RunFailed as exc:
        assert "The model failed" in str(exc)
