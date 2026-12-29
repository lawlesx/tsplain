import pytest

from tsplain import datasets, parser, runner
from tsplain.data import inspect
from tsplain.outline import Outline


def make(request, sample):
    path = datasets.sample_path(sample)
    return Outline.create(request, path, parser.parse(request, inspect(path)))


def test_defaults_are_marked_not_silent():
    o = make("arima on infl", "us_macro_quarterly")
    assert o.params["p"].source == "default"
    assert o.params["horizon"].value == 4  # one year of quarterly data
    assert "default - check this" in o.render()


def test_never_runs_without_confirmation():
    o = make("arima(1,0,0) on infl for 4 quarters", "us_macro_quarterly")
    with pytest.raises(runner.NotConfirmed):
        runner.run(o)


def test_editing_after_confirm_requires_confirming_again():
    o = make("arima(1,0,0) on infl for 4 quarters", "us_macro_quarterly")
    o.confirm()
    o.set("horizon", "6")
    assert not o.confirmed
    with pytest.raises(runner.NotConfirmed):
        runner.run(o)


def test_typed_numbers_are_validated():
    o = make("arima on infl", "us_macro_quarterly")
    assert "AR order p = 3" in o.set("p", "3")
    assert o.params["p"].source == "typed"
    with pytest.raises(ValueError):
        o.set("p", "two and a half")
    with pytest.raises(ValueError):
        o.set("d", "7")


def test_problems_block_confirm():
    o = make("forecast something", "us_macro_quarterly")
    assert o.problems()
    with pytest.raises(ValueError):
        o.confirm()
    o.set("model", "arima")
    o.set("series", "infl")
    o.confirm()


def test_univariate_model_rejects_several_series():
    o = make("arima on infl and tbilrate", "us_macro_quarterly")
    assert any("takes 1 series" in p for p in o.problems())


def test_switching_model_keeps_what_you_said():
    o = make("arima on infl for 10 quarters", "us_macro_quarterly")
    o.set("model", "ets")
    assert o.params["horizon"].value == 10


def test_seasonal_capital_letters():
    o = make("sarima on co2", "co2_monthly")
    o.set("P", "1")
    assert o.params["sp"].value == 1


def test_gjr_needs_o():
    o = make("GJR garch on return_pct", "sp500_daily")
    assert any("o of 1" in p for p in o.problems())
    o.set("o", "1")
    assert not o.problems()
