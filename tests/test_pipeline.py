from datetime import datetime
from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from taxi_eta.data import prepare_trips
from taxi_eta.features import FEATURE_COLS, build_features, fit_route_stats
from taxi_eta.train import run_training


def test_schema_rejects_negative_duration() -> None:
    df = pd.DataFrame(
        {
            "tpep_pickup_datetime": [datetime(2025, 1, 10, 10, 15)],
            "tpep_dropoff_datetime": [datetime(2025, 1, 10, 10, 5)],
            "PULocationID": [100],
            "DOLocationID": [101],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        prepare_trips(df, valid_zones={100, 101}, filter_invalid=False)


def test_schema_rejects_unknown_zone() -> None:
    df = pd.DataFrame(
        {
            "tpep_pickup_datetime": [datetime(2025, 1, 10, 10, 0)],
            "tpep_dropoff_datetime": [datetime(2025, 1, 10, 10, 15)],
            "PULocationID": [999],
            "DOLocationID": [101],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        prepare_trips(df, valid_zones={100, 101}, filter_invalid=False)


def test_schema_rejects_impossible_timestamp() -> None:
    df = pd.DataFrame(
        {
            "tpep_pickup_datetime": [datetime(1999, 1, 10, 10, 0)],
            "tpep_dropoff_datetime": [datetime(1999, 1, 10, 10, 15)],
            "PULocationID": [100],
            "DOLocationID": [101],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        prepare_trips(df, valid_zones={100, 101}, filter_invalid=False)


def test_features_prevent_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "tpep_pickup_datetime": [
                datetime(2025, 1, 10, 8, 0),
                datetime(2025, 1, 10, 9, 0),
            ],
            "PULocationID": [100, 100],
            "DOLocationID": [101, 101],
            "duration_sec": [600.0, 800.0],
        }
    )
    val_df = pd.DataFrame(
        {
            "tpep_pickup_datetime": [
                datetime(2025, 2, 10, 8, 0),
                datetime(2025, 2, 10, 14, 0),
            ],
            "PULocationID": [100, 200],
            "DOLocationID": [101, 201],
            "duration_sec": [5000.0, 1200.0],
        }
    )
    stats = fit_route_stats(train_df)
    feats = build_features(val_df, stats)

    assert list(feats.columns) == FEATURE_COLS
    # Known route uses training median (700.0), not validation duration (5000.0)
    assert feats.loc[0, "route_median_duration"] == pytest.approx(700.0)
    # Unseen route falls back to training global median (700.0)
    assert feats.loc[1, "route_median_duration"] == pytest.approx(700.0)


def test_end_to_end_training_smoke(tmp_path: Path) -> None:
    zones_file = tmp_path / "taxi_zone_lookup.csv"
    pd.DataFrame({"LocationID": [1, 2, 3]}).to_csv(zones_file, index=False)

    rng = pd.date_range("2025-01-01", periods=200, freq="h")
    train_df = pd.DataFrame(
        {
            "tpep_pickup_datetime": rng,
            "tpep_dropoff_datetime": rng
            + pd.to_timedelta([300 + (h % 24) * 30 for h in rng.hour], unit="s"),
            "PULocationID": [1 if i % 2 == 0 else 2 for i in range(200)],
            "DOLocationID": [2 if i % 2 == 0 else 3 for i in range(200)],
        }
    )
    train_df.to_parquet(tmp_path / "yellow_tripdata_2025-01.parquet")

    val_rng = pd.date_range("2025-02-01", periods=80, freq="h")
    val_df = pd.DataFrame(
        {
            "tpep_pickup_datetime": val_rng,
            "tpep_dropoff_datetime": val_rng
            + pd.to_timedelta([300 + (h % 24) * 30 for h in val_rng.hour], unit="s"),
            "PULocationID": [1 if i % 2 == 0 else 2 for i in range(80)],
            "DOLocationID": [2 if i % 2 == 0 else 3 for i in range(80)],
        }
    )
    val_df.to_parquet(tmp_path / "yellow_tripdata_2025-02.parquet")

    artifacts_dir = tmp_path / "artifacts"
    run_training("2025-01", data_dir=tmp_path, zones_file=zones_file, artifacts_dir=artifacts_dir)
    assert (artifacts_dir / "model_bundle.pkl").exists()
    assert (artifacts_dir / "metrics.json").exists()


def test_deliberate_failure() -> None:
    assert 1 == 2
