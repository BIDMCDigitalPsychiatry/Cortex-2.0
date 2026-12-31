import json
from pathlib import Path

import typer

from cortex2_engine.io.study_inventory import (
    run_inventory,
)

app = typer.Typer(
    help=(
        "Cortex 2.0 — Reliability-Aware Personalized "
        "Health Phenotyping Engine"
    ),
    # A traceback must not show the values of variables, such as identifiers.
    pretty_exceptions_show_locals=False,
)


@app.command()
def version():
    """Show Cortex 2.0 version."""
    typer.echo("Cortex 2.0 0.1.0")


@app.command()
def info():
    """Show the Cortex 2.0 processing framework."""
    typer.echo(
        "\n"
        "Observability\n"
        "  -> Feature extraction\n"
        "  -> Analysis-ready features\n"
        "  -> Personal baseline\n"
        "  -> Behavioral deviations\n"
        "  -> Clinical alignment\n"
        "  -> Reliability/degradation\n"
        "  -> Transdiagnostic transportability\n"
    )


@app.command()
def inventory(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        readable=True,
    )
):
    """Validate a study and build its canonical inventory."""

    result = run_inventory(
        config
    )

    typer.echo(
        json.dumps(
            result,
            indent=2,
        )
    )


@app.command("ambient-light-quality")
def ambient_light_quality(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        readable=True,
    ),
    eligibility_only: bool = typer.Option(
        False,
        "--eligibility-only",
        help="Open no source file; apply the rules to saved results.",
    ),
):
    """Describe the observation quality of ambient light recording."""

    # Imported here so that the other commands do not load it.
    from cortex2_engine.quality.ambient_light_study import (
        run_ambient_light_study,
    )

    result = run_ambient_light_study(
        config,
        eligibility_only=eligibility_only,
    )

    typer.echo(
        json.dumps(
            result,
            indent=2,
        )
    )

    if result["failed"]:
        raise typer.Exit(code=1)


@app.command("multimodal")
def multimodal(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        readable=True,
        help="Study file of a multimodal run.",
    ),
    reuse_only: bool = typer.Option(
        False,
        "--reuse-only",
        help="Open no sensor file; use saved evidence and measures.",
    ),
    participant: list[str] = typer.Option(
        [],
        "--participant",
        help="Run this person only. May be repeated. Never published.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Compute nothing; compare the published study with these inputs.",
    ),
):
    """Align GPS, accelerometer and ambient light over the same windows."""

    # Imported here so that the other commands do not load it.
    from cortex2_engine.multimodal import (
        check_multimodal_study,
        load_multimodal_study,
        run_multimodal_study,
    )

    if check and (reuse_only or participant):
        raise typer.BadParameter("--check takes no other option than --config")

    study = load_multimodal_study(config)
    if check:
        result = check_multimodal_study(study)
    else:
        result = run_multimodal_study(
            study,
            reuse_only=reuse_only,
            participants=participant or None,
        )

    typer.echo(
        json.dumps(
            result,
            indent=2,
        )
    )

    if result["failed"]:
        raise typer.Exit(code=1)


@app.command("validation")
def validation(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        readable=True,
        help="Study file of a validation run.",
    ),
    plan: bool = typer.Option(
        False,
        "--plan",
        help="Compute nothing; show what would be done, read and left out.",
    ),
    reuse_only: bool = typer.Option(
        False,
        "--reuse-only",
        help="Open no sensor file; use saved outcomes.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Compute nothing; compare the published run with these inputs.",
    ),
):
    """Assess reliability, sampling, missingness, thresholds and alignment."""

    # Imported here so that the other commands do not load it.
    from cortex2_engine.validation import (
        check_validation,
        load_validation_study,
        plan_validation,
        run_validation,
    )

    if plan + reuse_only + check > 1:
        raise typer.BadParameter("--plan, --reuse-only and --check exclude each other")

    study = load_validation_study(config)
    if plan:
        result = plan_validation(study)
    elif check:
        result = check_validation(study)
    else:
        result = run_validation(study, reuse_only=reuse_only)

    typer.echo(
        json.dumps(
            result,
            indent=2,
        )
    )

    # A run that was not published has said why.
    if not plan and not result["published"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
