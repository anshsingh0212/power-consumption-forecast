"""Tests for src/forecast.py. Run from the repo root with:  pytest"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "forecast.py"


@pytest.fixture(scope="module")
def forecast(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("fresh_clone")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        spec = importlib.util.spec_from_file_location("forecast", SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod, workdir


def _toy_series(n=60):
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "feeder_id": "F-TEST",
        "energy_mwh": np.linspace(1.0, 2.0, n),
        "temp_c": 20.0, "humidity_pct": 60.0, "is_holiday": 0,
    })


def test_features_do_not_use_the_target_day(forecast):
    """Changing one day's energy must not change that day's own features."""
    mod, _ = forecast
    base = _toy_series()
    bumped = base.copy()
    bumped.loc[40, "energy_mwh"] += 100.0

    f_base = mod.create_features(base)
    f_bump = mod.create_features(bumped)
    row_base = f_base.loc[f_base["date"] == base.loc[40, "date"], mod.FEATURE_COLS]
    row_bump = f_bump.loc[f_bump["date"] == base.loc[40, "date"], mod.FEATURE_COLS]
    pd.testing.assert_frame_equal(row_base, row_bump)


def test_full_pipeline_runs(forecast):
    mod, workdir = forecast
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        mod.main()          # used to crash on pandas 3 in the decomposition step
    metrics = json.loads((workdir / "outputs" / "all_model_metrics.json").read_text())
    assert len(metrics) == 3
    for results in metrics.values():
        assert len(results) == 7
        assert {r["model"] for r in results} >= {"SARIMAX", "XGBoost", "Ridge Regression"}
        assert all(np.isfinite(r["MAE"]) for r in results)
        assert all(np.isfinite(r["CV_MAE"]) for r in results if r["model"] != "SARIMAX")
    assert len(list((workdir / "outputs").glob("decomposition_*.png"))) == 3


def test_weather_drives_load(forecast):
    """Hot days use more energy: cooling load is built into the generator."""
    mod, workdir = forecast
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        (workdir / "data").mkdir(exist_ok=True)
        df = mod.generate_feeder_data(n_days=365)
    for _, g in df.groupby("feeder_id"):
        assert g["energy_mwh"].corr(g["temp_c"]) > 0.1
