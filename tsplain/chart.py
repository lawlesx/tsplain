"""Forecast chart: recent history, forecast line and interval band, one panel per series."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def series_names(forecast: pd.DataFrame) -> list[str]:
    return [c for c in forecast.columns if not (c.endswith("_lower") or c.endswith("_upper"))]


def draw(history: pd.DataFrame, forecast: pd.DataFrame, path: Path, title: str, confidence: float | None = None) -> Path:
    names = series_names(forecast)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 3.2 * len(names)), squeeze=False)
    horizon = len(forecast)
    keep = max(min(len(history), horizon * 4), min(len(history), 60))
    by_date = isinstance(forecast.index, pd.DatetimeIndex) and isinstance(history.index, pd.DatetimeIndex)
    for ax, name in zip(axes[:, 0], names):
        hist = history[name].iloc[-keep:] if name in history else pd.Series(dtype=float)
        if by_date:
            hx, fx = hist.index, forecast.index
        else:
            hx = range(len(history) - len(hist) + 1, len(history) + 1)
            fx = range(len(history) + 1, len(history) + horizon + 1)
        ax.plot(hx, hist.values, color="#3b6ea5", linewidth=1.4, label="history")
        ax.plot(fx, forecast[name].values, color="#d1495b", linewidth=1.8, label="forecast")
        if f"{name}_lower" in forecast:
            band = f"{confidence:g}% interval" if confidence else "interval"
            ax.fill_between(fx, forecast[f"{name}_lower"].values, forecast[f"{name}_upper"].values,
                            color="#d1495b", alpha=0.18, linewidth=0, label=band)
        ax.set_title(name, loc="left", fontsize=11)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        if not by_date:
            ax.set_xlabel("observation number")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
