import json
from types import SimpleNamespace

from tsplain import cli, datasets, llm_parser
from tsplain.data import inspect
from tsplain.outline import Outline


def test_cli_yes_runs(tmp_path, capsys):
    code = cli.main(["ask", "ARIMA(1,0,0) on infl for 4 quarters", "--data", "sample:us_macro_quarterly",
                     "--set", "horizon=6", "--yes", "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Forecast horizon (steps)  6" in out and (tmp_path / "out" / "chart.png").exists()


def test_cli_without_yes_does_not_run_when_piped(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    code = cli.main(["ask", "ARIMA(1,0,0) on infl", "--data", "sample:us_macro_quarterly", "--out", str(tmp_path / "o")])
    assert code == 0 and "Not run" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_cli_interactive_edit_and_run(tmp_path, capsys, monkeypatch):
    answers = iter(["p=2; q=0", "horizon=3", "run", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    code = cli.main(["ask", "arima on infl", "--data", "sample:us_macro_quarterly", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert code == 0 and "set AR order p = 2" in out and (tmp_path / "o" / "forecast.csv").exists()


def test_models_and_datasets_listing(capsys):
    assert cli.main(["models"]) == 0
    assert cli.main(["datasets"]) == 0
    out = capsys.readouterr().out
    assert "vecm" in out and "us_macro_quarterly" in out


def test_claude_reader_fills_outline(monkeypatch):
    """The optional Claude path, with the API call replaced by a canned answer."""
    sent = {}
    answer = {"model": "var", "series": ["inflation", "interest_rate"],
              "settings": [{"name": "lags", "value": "2"}, {"name": "horizon", "value": "8"}], "note": ""}

    class FakeMessages:
        def create(self, **kwargs):
            sent.update(kwargs)
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(answer))])

    fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setattr("anthropic.Anthropic", lambda: fake)
    path = datasets.sample_path("germany_rates_inflation_quarterly")
    info = inspect(path)
    parsed = llm_parser.parse("vector autoregression on prices and rates, two lags, two years", info)
    o = Outline.create("x", path, parsed)
    assert o.model.value == "var" and o.params["lags"].value == 2 and o.params["lags"].source == "claude"
    assert o.params["horizon"].value == 8
    # only the request and column names are sent, never data values
    assert "-0.00313258" not in sent["messages"][0]["content"]


def test_install_prefers_uv(monkeypatch):
    import sys

    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    assert cli.install_command(["arch"]) == ["/usr/bin/uv", "pip", "install", "--python", sys.executable, "arch"]
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.install_command(["arch"]) == [sys.executable, "-m", "pip", "install", "arch"]
