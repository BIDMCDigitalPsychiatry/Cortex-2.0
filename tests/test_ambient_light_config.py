"""Settings: version 2, what was retired, and validation messages."""

import pytest
import yaml
from ambient_light_synthetic import ms, profile, settings, study
from typer.testing import CliRunner

from cortex2_engine.accelerometer.study.profile import load_accelerometer_study
from cortex2_engine.cli import app
from cortex2_engine.config import load_study_config
from cortex2_engine.quality.ambient_light_config import (
    AmbientLightConfig,
    RetiredSettingsError,
)
from cortex2_engine.quality.ambient_light_study import (
    light_settings,
    run_ambient_light_study,
    study_episodes,
)


def test_the_study_profile_keeps_its_rules_and_leaves_the_hour_undecided():
    config = settings()
    assert config.settings_version == 2
    assert config.observation_time.bout_gap_s == 10
    assert config.time.day_start == "04:00"
    assert config.time.timezone == "America/New_York"
    assert config.eligibility.min_hour_readings is None
    assert config.eligibility.min_usable_hours == {"daytime": 4}
    assert config.eligibility.min_week_eligible_days == 4
    example = settings("alternative_example_v2")
    assert example.eligibility.rule_status == "candidate"


def test_no_setting_credits_time():
    text = yaml.safe_dump(settings().model_dump(mode="json"))
    for word in ("credit", "recorded", "interpol", "impute", "fill", "terminal"):
        assert word not in text


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"settings_version": ...}, "settings_version"),
        ({"settings_version": 1}, "settings_version"),
        ({"observation_time__max_credit_s": 2}, "max_credit_s: Remove"),
        ({"observation_time__terminal_sample": "no_credit"}, "terminal_sample"),
        ({"eligibility__min_hour_recorded_s": 300}, "cannot be converted"),
        ({"eligibility__min_hour_samples": 5}, "min_hour_readings"),
        ({"eligibility__min_hour_color_share": 0.5}, "min_hour_color_fraction"),
        ({"context__screen_assignment": "sample_start"}, "screen_assignment"),
        ({"context__streams": ["screen", "gps"]}, r"remove \['gps'\]"),
        ({"computation__read_retries": 3}, "read_retries"),
        ({"computation__unreadable_files": "fail"}, "ingestion.unreadable_files"),
    ],
)
def test_settings_of_version_1_are_refused_with_what_replaces_them(changes, message):
    with pytest.raises(ValueError, match=message) as error:
        AmbientLightConfig.model_validate(profile(**changes))
    assert "docs/ambient_light/migration.md" in str(error.value)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"observation_time__bout_gap_s": 0}, "greater than 0"),
        ({"observation_time__bout_gap_s": 0.0001}, "whole number of milli"),
        ({"observation_time__bout_gap_s": ...}, "Field required"),
        ({"observation_time__interval_edges_s": [0, 5, 5]}, "increase"),
        ({"observation_time__max_gap": 5}, "Extra inputs"),
        ({"time__timezone": "Mars/Base"}, "unknown time zone"),
        ({"time__day_start": "4am"}, "not a clock time"),
        ({"time__resolutions": ["minute"]}, "segment_minutes: 1"),
        ({"time__resolutions": ["rolling"]}, "used together"),
        ({"time__naive_timestamps": "local"}, "reject"),
        ({"eligibility__min_hour_readings": 0}, "greater than or equal"),
        ({"eligibility__min_hour_color_fraction": 1.1}, "less than or equal"),
        ({"eligibility__rule_status": "validated"}, "study_rule"),
        ({"eligibility__min_usable_hours": {"night": 2}}, "not defined"),
        ({"eligibility__min_usable_hours": {"daytime": 13}}, "cannot fit"),
        ({"eligibility__min_usable_hours": {}}, "what makes a day eligible"),
        ({"eligibility__min_week_eligible_days": 8}, "less than or equal"),
        ({"time__day_start": "12:00"}, "passes the day start"),
        ({"context__max_screen_on_s": ...}, "max_screen_on_s"),
        ({"context__streams": []}, "at least 1"),
        ({"measurement__candidate_boundary_lux": [-1]}, "above 0"),
        ({"computation__memory_fraction": 0.6}, "0.5"),
    ],
)
def test_wrong_settings_are_refused_with_a_reason(changes, message):
    with pytest.raises(ValueError, match=message):
        AmbientLightConfig.model_validate(profile(**changes))


def test_a_study_names_a_profile_file_and_other_workflows_do_not_read_it(tmp_path):
    (tmp_path / "p.yaml").write_text(yaml.safe_dump({"ambient_light": profile()}))
    config = load_study_config(study(tmp_path, "p.yaml"))
    assert light_settings(config).profile == "digital_clinic_v2"
    # A study file with an old light section still serves the accelerometer.
    path = study(tmp_path, {"observation_time": {"max_credit_s": 2}})
    assert load_accelerometer_study(path).study.name == "synthetic"
    with pytest.raises(RetiredSettingsError, match="max_credit_s"):
        run_ambient_light_study(path)
    with pytest.raises(ValueError, match="no 'ambient_light' section"):
        run_ambient_light_study(study(tmp_path, None))
    assert not (tmp_path / "out").exists()


def test_the_zone_of_the_study_is_used_where_the_profile_names_none(tmp_path):
    path = study(tmp_path, profile(time__timezone=...), timezone="Asia/Tokyo")
    config = load_study_config(path)
    settings_used = light_settings(config)
    assert settings_used.time.timezone == "Asia/Tokyo"
    start = study_episodes(config, settings_used)["start_ms"][0]
    assert start == ms("2024-01-10 04:00", "Asia/Tokyo")
    named = load_study_config(study(tmp_path, profile(), timezone="Asia/Tokyo"))
    assert light_settings(named).time.timezone == "America/New_York"


def test_retired_ownership_names_the_shared_inputs(tmp_path):
    path = study(tmp_path, profile(), source_ownership="own.csv")
    with pytest.raises(RetiredSettingsError, match="enrollment_id"):
        run_ambient_light_study(path)


def test_the_cli_refuses_old_settings_before_any_output(tmp_path):
    path = study(tmp_path, {"observation_time": {"max_credit_s": 2}})
    result = CliRunner().invoke(app, ["ambient-light-quality", "-c", str(path)])
    assert result.exit_code == 1
    assert isinstance(result.exception, RetiredSettingsError)
    assert not (tmp_path / "out").exists()
