import pytest


@pytest.fixture(autouse=True)
def tsplain_home(tmp_path, monkeypatch):
    """Keep every test's cache, downloads and runs in a throwaway folder."""
    monkeypatch.setenv("TSPLAIN_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TSPLAIN_PARSER", raising=False)
    return tmp_path / "home"
