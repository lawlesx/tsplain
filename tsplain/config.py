"""Where tsplain keeps downloaded datasets, fitted models and run outputs.

Everything lives under one folder so it is easy to find, back up or delete:

    $TSPLAIN_HOME           (default: ~/.tsplain)
        datasets/           downloaded data (FRED, Kaggle), reused until --refresh
        fits/               fitted models, keyed by a hash of data + code
        runs/               one folder per run: chart, forecast, summary, code
"""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    root = Path(os.environ.get("TSPLAIN_HOME", Path.home() / ".tsplain")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def sub(name: str) -> Path:
    path = home() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def datasets_dir() -> Path:
    return sub("datasets")


def fits_dir() -> Path:
    return sub("fits")


def runs_dir() -> Path:
    return sub("runs")
