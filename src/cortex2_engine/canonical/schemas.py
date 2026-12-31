from importlib.resources import files

import yaml


SCHEMA_NAMES = {
    "study",
    "episodes",
    "participants",
    "gps",
    "accelerometer",
    "screen",
    "source_intervals",
    "clinical",
    "clinical_windows",

    "device_usage",
    "nearby_device",}

SCHEMA_NAMES |= {"ambient_light"}


# Derived accelerometer tables (cortex2_engine.accelerometer), in their own
# block so the stream list above can change without touching it.
SCHEMA_NAMES |= {
    "acc_native",
    "acc_runs",
    "acc_segments",
    "acc_quality_epoch",
    "acc_quality_day",
    "acc_quality_hist",
    "acc_quality_record",
    "acc_feature_epoch",
}


def load_schema(name: str) -> dict:
    """
    Load one Cortex 2.0 canonical schema specification.
    """

    if name not in SCHEMA_NAMES:
        raise ValueError(
            f"Unknown Cortex 2.0 schema: {name}. "
            f"Available: {sorted(SCHEMA_NAMES)}"
        )

    path = (
        files("cortex2_engine")
        / "schema_specs"
        / f"{name}.yaml"
    )

    with path.open("r") as f:
        return yaml.safe_load(f)


def list_schemas() -> list[str]:
    return sorted(SCHEMA_NAMES)
