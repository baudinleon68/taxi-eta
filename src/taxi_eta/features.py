from dataclasses import dataclass

import pandas as pd

FEATURE_COLS = [
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "pickup_weekday",
    "route_median_duration",
]
TARGET_COL = "duration_sec"


@dataclass
class RouteStats:
    route_medians: pd.DataFrame
    global_median: float


def fit_route_stats(train_df: pd.DataFrame) -> RouteStats:
    route_medians = (
        train_df.groupby(["PULocationID", "DOLocationID"], as_index=False)[TARGET_COL]
        .median()
        .rename(columns={TARGET_COL: "route_median_duration"})
    )
    global_median = float(train_df[TARGET_COL].median())
    return RouteStats(route_medians=route_medians, global_median=global_median)


def build_features(df: pd.DataFrame, route_stats: RouteStats) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["PULocationID"] = df["PULocationID"].astype("category")
    out["DOLocationID"] = df["DOLocationID"].astype("category")
    out["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour.astype("int32")
    out["pickup_weekday"] = df["tpep_pickup_datetime"].dt.day_of_week.astype("int32")

    lookup = df[["PULocationID", "DOLocationID"]].merge(
        route_stats.route_medians,
        on=["PULocationID", "DOLocationID"],
        how="left",
    )
    out["route_median_duration"] = (
        lookup["route_median_duration"].fillna(route_stats.global_median).to_numpy(dtype="float64")
    )
    return out[FEATURE_COLS]
