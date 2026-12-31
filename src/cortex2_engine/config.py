from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import BaseModel, Field


class StreamConfig(BaseModel):
    path: Path
    filename_pattern: str


class WindowsConfig(BaseModel):
    path: Path
    participant_id_column: str = "participant_id"
    sensor_id_column: str = "mindlamp_uid"
    start_column: str = "clinical_start"
    end_column: str = "clinical_end"


class StudyConfig(BaseModel):
    name: str
    timezone: str = "UTC"
    output_dir: Path
    windows: WindowsConfig
    streams: Dict[str, StreamConfig] = Field(default_factory=dict)
    # Optional sensor-neutral tables, CSV or Parquet. Each workflow says which it
    # uses (docs/accelerometer/study_inputs.md).
    analysis_windows: Path | None = None
    source_intervals: Path | None = None
    episode_links: Path | None = None
    # Settings of the ambient light workflow, or the path of a profile. Only that
    # workflow checks them, so other workflows can read any study file.
    ambient_light: Any = None
    # Retired. The ambient light workflow says what replaces it.
    source_ownership: Any = None


def load_study_config(path: str | Path) -> StudyConfig:
    path = Path(path).resolve()

    with path.open("r") as f:
        raw = yaml.safe_load(f)

    config = StudyConfig.model_validate(raw)

    # Resolve relative paths relative to the config file.
    base = path.parent

    if not config.windows.path.is_absolute():
        config.windows.path = (
            base / config.windows.path
        ).resolve()

    if not config.output_dir.is_absolute():
        config.output_dir = (
            base / config.output_dir
        ).resolve()

    for stream in config.streams.values():
        if not stream.path.is_absolute():
            stream.path = (
                base / stream.path
            ).resolve()

    for name in ("analysis_windows", "source_intervals", "episode_links"):
        table = getattr(config, name)
        if table is not None and not table.is_absolute():
            setattr(config, name, (base / table).resolve())

    if isinstance(config.ambient_light, str):
        config.ambient_light = str((base / config.ambient_light).resolve())

    return config


def load_ambient_light_profile(path: str | Path) -> dict:
    """Read the ambient_light section of a profile file."""
    with Path(path).open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or "ambient_light" not in raw:
        raise ValueError(f"{Path(path).name} has no 'ambient_light' section.")

    return raw["ambient_light"]
