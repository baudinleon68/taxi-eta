import logging
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

logger = logging.getLogger(__name__)


def load_valid_zones(zones_path: Path) -> set[int]:
    if not zones_path.exists():
        raise FileNotFoundError(f"Taxi zone lookup file not found at {zones_path}")
    zones_df = pd.read_csv(zones_path)
    return set(zones_df["LocationID"].dropna().astype(int).tolist())


def build_trip_schema(
    valid_zones: set[int],
    min_duration: float = 60.0,
    max_duration: float = 10800.0,
) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        columns={
            "tpep_pickup_datetime": pa.Column("datetime64[us]", nullable=False),
            "tpep_dropoff_datetime": pa.Column("datetime64[us]", nullable=False),
            "PULocationID": pa.Column(
                int,
                checks=pa.Check.isin(valid_zones),
                nullable=False,
                coerce=True,
            ),
            "DOLocationID": pa.Column(
                int,
                checks=pa.Check.isin(valid_zones),
                nullable=False,
                coerce=True,
            ),
            "duration_sec": pa.Column(
                float,
                checks=[
                    pa.Check.ge(min_duration),
                    pa.Check.le(max_duration),
                ],
                nullable=False,
            ),
        },
        checks=[
            pa.Check(
                lambda df: df["tpep_dropoff_datetime"] > df["tpep_pickup_datetime"],
                error="Dropoff timestamp must be strictly after pickup timestamp",
            ),
            pa.Check(
                lambda df: (
                    (df["tpep_pickup_datetime"].dt.year >= 2020)
                    & (df["tpep_pickup_datetime"].dt.year <= 2030)
                ),
                error="Pickup timestamp year is outside valid bounds",
            ),
        ],
        strict=False,
    )


def prepare_trips(
    df: pd.DataFrame,
    valid_zones: set[int],
    min_duration: float = 60.0,
    max_duration: float = 10800.0,
    filter_invalid: bool = True,
) -> pd.DataFrame:
    df = df.copy()
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"]).astype("datetime64[us]")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"]).astype(
        "datetime64[us]"
    )
    df["duration_sec"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    if filter_invalid:
        initial_len = len(df)
        mask = (
            (df["duration_sec"] >= min_duration)
            & (df["duration_sec"] <= max_duration)
            & (df["PULocationID"].isin(valid_zones))
            & (df["DOLocationID"].isin(valid_zones))
            & (df["tpep_pickup_datetime"].dt.year >= 2020)
            & (df["tpep_pickup_datetime"].dt.year <= 2030)
        )
        df = df.loc[mask].copy()
        dropped = initial_len - len(df)
        pct = (dropped / max(initial_len, 1)) * 100
        logger.info("Filtered %d invalid rows (%.2f%%)", dropped, pct)

    schema = build_trip_schema(valid_zones, min_duration=min_duration, max_duration=max_duration)
    validated: pd.DataFrame = schema.validate(df)
    return validated


def load_month(
    path: Path,
    valid_zones: set[int],
    min_duration: float = 60.0,
    max_duration: float = 10800.0,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"]
    raw_df = pd.read_parquet(path, columns=cols)
    return prepare_trips(
        raw_df,
        valid_zones=valid_zones,
        min_duration=min_duration,
        max_duration=max_duration,
        filter_invalid=True,
    )
