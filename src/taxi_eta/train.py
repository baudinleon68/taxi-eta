import argparse
import json
import logging
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taxi_eta.config import settings
from taxi_eta.data import load_month, load_valid_zones
from taxi_eta.features import RouteStats, build_features, fit_route_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    mae: float
    p90_error: float


def compute_metrics(
    y_true: npt.NDArray[np.float64], y_pred: npt.NDArray[np.float64]
) -> EvalMetrics:
    abs_errors = np.abs(y_true - y_pred)
    return EvalMetrics(
        mae=float(mean_absolute_error(y_true, y_pred)),
        p90_error=float(np.percentile(abs_errors, 90)),
    )


def parse_year_month(ym: str) -> tuple[int, int]:
    dt = datetime.strptime(ym, "%Y-%m")
    return dt.year, dt.month


def next_year_month(year: int, month: int) -> tuple[int, int]:
    if month == 12:
        return year + 1, 1
    return year, month + 1


def list_train_months(train_end: str, start_ym: str = "2025-01") -> list[tuple[int, int]]:
    cur_y, cur_m = parse_year_month(start_ym)
    end_y, end_m = parse_year_month(train_end)
    if (cur_y, cur_m) > (end_y, end_m):
        raise ValueError(f"start_ym ({start_ym}) cannot be after train_end ({train_end})")

    months: list[tuple[int, int]] = []
    while (cur_y, cur_m) <= (end_y, end_m):
        months.append((cur_y, cur_m))
        cur_y, cur_m = next_year_month(cur_y, cur_m)
    return months


def run_training(train_end: str, data_dir: Path, zones_file: Path, artifacts_dir: Path) -> None:
    valid_zones = load_valid_zones(zones_file)
    train_months = list_train_months(train_end)
    val_year, val_month = next_year_month(*train_months[-1])

    logger.info("Loading training months: %s", [f"{y}-{m:02d}" for y, m in train_months])
    train_dfs = [
        load_month(
            data_dir / f"yellow_tripdata_{y}-{m:02d}.parquet",
            valid_zones=valid_zones,
            min_duration=settings.min_duration_sec,
            max_duration=settings.max_duration_sec,
        )
        for y, m in train_months
    ]
    train_df = pd.concat(train_dfs, ignore_index=True)

    val_path = data_dir / f"yellow_tripdata_{val_year}-{val_month:02d}.parquet"
    logger.info("Loading validation month: %s", val_path.name)
    val_df = load_month(
        val_path,
        valid_zones=valid_zones,
        min_duration=settings.min_duration_sec,
        max_duration=settings.max_duration_sec,
    )

    route_stats: RouteStats = fit_route_stats(train_df)
    X_train = build_features(train_df, route_stats)
    y_train: npt.NDArray[np.float64] = train_df["duration_sec"].to_numpy(dtype=np.float64)

    X_val = build_features(val_df, route_stats)
    y_val: npt.NDArray[np.float64] = val_df["duration_sec"].to_numpy(dtype=np.float64)

    # 1. Median-per-route baseline
    baseline_preds: npt.NDArray[np.float64] = X_val["route_median_duration"].to_numpy(
        dtype=np.float64
    )
    baseline_metrics = compute_metrics(y_val, baseline_preds)
    logger.info(
        "Baseline (route median) -> MAE: %.2fs | P90 error: %.2fs",
        baseline_metrics.mae,
        baseline_metrics.p90_error,
    )

    # 2. LightGBM Regressor (L1 / MAE objective aligns directly with MAE)
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=settings.lgbm_n_estimators,
        learning_rate=settings.lgbm_learning_rate,
        num_leaves=settings.lgbm_num_leaves,
        random_state=settings.lgbm_random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    lgb_preds: npt.NDArray[np.float64] = np.asarray(model.predict(X_val), dtype=np.float64)
    lgb_metrics = compute_metrics(y_val, lgb_preds)
    logger.info(
        "LightGBM model          -> MAE: %.2fs | P90 error: %.2fs",
        lgb_metrics.mae,
        lgb_metrics.p90_error,
    )

    if lgb_metrics.mae >= baseline_metrics.mae:
        raise RuntimeError(
            f"Model MAE ({lgb_metrics.mae:.2f}s) did not beat baseline "
            f"({baseline_metrics.mae:.2f}s)"
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifacts_dir / "model_bundle.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump({"model": model, "route_stats": route_stats}, f)

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "train_end": train_end,
                "val_month": f"{val_year}-{val_month:02d}",
                "baseline_mae": baseline_metrics.mae,
                "baseline_p90": baseline_metrics.p90_error,
                "lgbm_mae": lgb_metrics.mae,
                "lgbm_p90": lgb_metrics.p90_error,
            },
            indent=2,
        )
    )
    logger.info("Saved model artifact to %s", bundle_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Taxi ETA model")
    parser.add_argument("--train-end", required=True, help="Final training month (YYYY-MM)")
    args = parser.parse_args()

    run_training(
        train_end=args.train_end,
        data_dir=settings.raw_data_dir,
        zones_file=settings.zones_file,
        artifacts_dir=settings.artifacts_dir,
    )


if __name__ == "__main__":
    main()
