from tsplain import datasets, parser, runner
from tsplain.data import inspect
from tsplain.outline import Outline


def run(request, sample, tmp_path, **sets):
    path = datasets.sample_path(sample)
    o = Outline.create(request, path, parser.parse(request, inspect(path)))
    for k, v in sets.items():
        o.set(k, v)
    o.confirm()
    return runner.run(o, out_dir=tmp_path / "run")


def test_seasonal_data_with_plain_arima_suggests_seasonal_model(tmp_path):
    r = run("arima(1,1,1) on co2 for 12 months", "co2_monthly", tmp_path)
    a = r.analysis
    assert a is not None and a.why.startswith("ARIMA")
    assert any(not ok and "repeat every 12" in t for ok, t in a.checks)
    assert any("seasonal ARIMA" in b for b in a.better)
    assert (tmp_path / "run" / "analysis.txt").read_text().startswith("QUICK ANALYSIS")
    assert "QUICK ANALYSIS" in r.report()


def test_seasonal_model_is_not_told_to_add_seasonality(tmp_path):
    r = run("seasonal arima (1,1,1)(0,1,1)[12] on co2 for 12 months", "co2_monthly", tmp_path)
    assert not any("seasonal ARIMA" in b for b in r.analysis.better)


def test_d_zero_on_trending_series_is_flagged(tmp_path):
    r = run("arima(1,0,0) on realgdp for 4 quarters", "us_macro_quarterly", tmp_path)
    assert any("d = 1" in b for b in r.analysis.better)


def test_var_on_trending_levels_suggests_differences_or_vecm(tmp_path):
    r = run("VAR with 2 lags on inflation, interest_rate and oil_price, 4 steps", "us_inflation_rates_oil_quarterly", tmp_path)
    assert any("Non-stationary" in t for ok, t in r.analysis.checks)
    assert any("differences" in b or "VECM" in b for b in r.analysis.better)


def test_garch_with_normal_errors_suggests_t(tmp_path):
    r = run("GARCH(1,1) on return_pct for 5 days", "sp500_daily", tmp_path)
    assert any("Student t" in b for b in r.analysis.better)
    assert "check" in r.analysis.spoken() or "fine" in r.analysis.spoken()


def test_analysis_survives_the_cache(tmp_path):
    first = run("arima(1,1,1) on co2 for 12 months", "co2_monthly", tmp_path)
    second = run("arima(1,1,1) on co2 for 12 months", "co2_monthly", tmp_path)
    assert second.from_cache and second.analysis.text() == first.analysis.text()


def test_auto_arima_gets_an_analysis(tmp_path):
    r = run("auto arima on infl, max p 2, max q 2, 4 quarters", "us_macro_quarterly", tmp_path)
    assert r.analysis is not None and r.analysis.why.startswith("Auto ARIMA")
    assert any("Ljung-Box" in t for ok, t in r.analysis.checks)


def test_ucm_checks_skip_the_burn_in(tmp_path):
    r = run("local linear trend model on realgdp, 4 quarters", "us_macro_quarterly", tmp_path)
    lb = [t for ok, t in r.analysis.checks if "Ljung-Box" in t][0]
    assert "p = 1.000" not in lb
