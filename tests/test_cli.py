from typer.testing import CliRunner

from akasha.cli import app
from akasha.service import (
    EMBEDDING_PROVIDER_JOB_TYPES,
    MEMORY_JOB_TYPES,
    PROVIDERLESS_MEMORY_JOB_TYPES,
)

runner = CliRunner()


def test_work_rejects_invalid_max_jobs():
    result = runner.invoke(app, ["work", "--max-jobs", "0"])

    assert result.exit_code != 0
    assert "max jobs must be at least 1" in result.output


def test_work_rejects_negative_idle_sleep():
    result = runner.invoke(app, ["work", "--idle-sleep-seconds", "-1", "--max-jobs", "1"])

    assert result.exit_code != 0
    assert "idle sleep must be non-negative" in result.output


def test_work_rejects_generate_job_without_embedding_provider():
    result = runner.invoke(
        app,
        [
            "work",
            "--job-type",
            "memory_embedding.generate",
            "--max-jobs",
            "1",
        ],
    )

    assert result.exit_code != 0
    assert "memory_embedding.generate requires an embedding provider" in result.output


def test_providerless_job_types_track_provider_required_jobs():
    assert set(PROVIDERLESS_MEMORY_JOB_TYPES) == MEMORY_JOB_TYPES - EMBEDDING_PROVIDER_JOB_TYPES
