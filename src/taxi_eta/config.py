from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TAXI_ETA_", env_file=".env", extra="ignore")

    raw_data_dir: Path = Path("data/raw")
    artifacts_dir: Path = Path("artifacts")
    zones_file: Path = Path("data/raw/taxi_zone_lookup.csv")

    # Duration bounds in seconds (1 min to 3 hours)
    min_duration_sec: float = 60.0
    max_duration_sec: float = 10800.0

    # LightGBM hyperparameters
    lgbm_n_estimators: int = 300
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_random_state: int = 42


settings = Settings()
