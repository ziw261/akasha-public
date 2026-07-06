from datetime import UTC, datetime
from pathlib import Path
from time import sleep
from typing import Annotated
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import typer
import uvicorn
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from akasha.api import create_app
from akasha.db import make_engine, make_session_factory, session_scope
from akasha.embeddings import build_embedding_generator
from akasha.migrator import apply_migration, migration_paths
from akasha.portability import export_database, import_database
from akasha.service import (
    EMBEDDING_PROVIDER_JOB_TYPES,
    PROVIDERLESS_MEMORY_JOB_TYPES,
    run_memory_job_once,
)
from akasha.settings import load_settings

app = typer.Typer(help="Akasha memory service")
ConfigOption = Annotated[Path | None, typer.Option("--config", "-c")]


@app.command()
def serve(config: ConfigOption = None) -> None:
    settings = load_settings(config)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )


_SENSITIVE_QUERY_KEYS = {"password", "pwd", "sslpassword"}


def _mask_url(url: str) -> str:
    """Hide credentials in a database URL for safe display.

    Masks the netloc userinfo (user:pass@) AND scrubs sensitive query params
    (e.g. ?password=). Falls back to returning the input unchanged if it can't parse.
    """
    if not url or "://" not in url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rsplit("@", 1)[1]
    query = parts.query
    if query:
        query = urlencode(
            [
                (k, "***" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
                for k, v in parse_qsl(query, keep_blank_values=True)
            ]
        )
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


@app.command()
def config_check(config: ConfigOption = None) -> None:
    """Validate deployment readiness: DB connectivity, migration status, feature flags.

    Read-only. Exits non-zero if the DB is unreachable or migrations are pending, so it
    can gate a deploy/CI step.
    """
    settings = load_settings(config)
    ok = True
    typer.echo(f"database_url={_mask_url(settings.database_url)}")
    typer.echo(f"listen={settings.host}:{settings.port}")

    engine = make_engine(settings)
    db_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
        typer.echo("db: OK")
    except Exception as exc:  # noqa: BLE001 - report any connectivity failure
        ok = False
        typer.echo(f"db: UNREACHABLE ({exc})")

    if db_ok:
        try:
            all_names = [m.name for m in migration_paths()]
            with engine.connect() as conn:
                try:
                    applied = {
                        row[0]
                        for row in conn.execute(text("SELECT version FROM schema_migrations"))
                    }
                except Exception:  # noqa: BLE001 - table may not exist yet
                    applied = set()
            pending = [n for n in all_names if n not in applied]
            if pending:
                ok = False
                typer.echo(f"migrations: {len(pending)} PENDING ({', '.join(pending)})")
            else:
                latest = all_names[-1] if all_names else "none"
                typer.echo(f"migrations: up to date ({latest})")
        except Exception as exc:  # noqa: BLE001
            ok = False
            typer.echo(f"migrations: CHECK FAILED ({exc})")

    flag_fields = sorted(f for f in type(settings).model_fields if f.endswith("_enabled"))
    if flag_fields:
        typer.echo(
            "flags: " + ", ".join(f"{f}={getattr(settings, f)}" for f in flag_fields)
        )

    if ok:
        typer.echo("config-check: OK")
    else:
        typer.echo("config-check: FAILED")
        raise typer.Exit(code=1)


@app.command()
def migrate(config: ConfigOption = None) -> None:
    settings = load_settings(config)
    migrations = migration_paths()
    engine = make_engine(settings)
    attempts = 30
    last_error: OperationalError | None = None
    for attempt in range(1, attempts + 1):
        try:
            for migration in migrations:
                apply_migration(engine, migration.name, migration.read_text())
            return
        except OperationalError as exc:
            last_error = exc
            if attempt == attempts:
                break
            typer.echo(f"database unavailable, retrying migration ({attempt}/{attempts})")
            sleep(1)
    if last_error:
        raise last_error


@app.command("work-once")
def work_once(
    config: ConfigOption = None,
    worker_id: Annotated[str, typer.Option("--worker-id")] = "akasha-cli",
    job_type: Annotated[list[str] | None, typer.Option("--job-type")] = None,
    requeue_failures: Annotated[bool, typer.Option("--requeue-failures")] = False,
    retry_after_seconds: Annotated[int, typer.Option("--retry-after-seconds")] = 60,
) -> None:
    _run_worker_loop(
        config=config,
        worker_id=worker_id,
        job_type=job_type,
        requeue_failures=requeue_failures,
        retry_after_seconds=retry_after_seconds,
        idle_sleep_seconds=1.0,
        max_jobs=1,
        echo_idle=True,
    )


@app.command("work")
def work(
    config: ConfigOption = None,
    worker_id: Annotated[str, typer.Option("--worker-id")] = "akasha-cli",
    job_type: Annotated[list[str] | None, typer.Option("--job-type")] = None,
    requeue_failures: Annotated[bool, typer.Option("--requeue-failures")] = False,
    retry_after_seconds: Annotated[int, typer.Option("--retry-after-seconds")] = 60,
    idle_sleep_seconds: Annotated[float, typer.Option("--idle-sleep-seconds")] = 1.0,
    max_jobs: Annotated[int | None, typer.Option("--max-jobs")] = None,
) -> None:
    _run_worker_loop(
        config=config,
        worker_id=worker_id,
        job_type=job_type,
        requeue_failures=requeue_failures,
        retry_after_seconds=retry_after_seconds,
        idle_sleep_seconds=idle_sleep_seconds,
        max_jobs=max_jobs,
        echo_idle=max_jobs is not None,
    )


@app.command("export")
def export_cmd(
    out: Annotated[Path, typer.Option("--out")],
    config: ConfigOption = None,
) -> None:
    typer.echo("⚠ EXPORTED DATA IS PLAINTEXT SENSITIVE — handle with care", err=True)
    settings = load_settings(config)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        summary = export_database(session, out)
    for table, count in summary.items():
        typer.echo(f"{table}: {count}")


@app.command()
def backup(
    out_dir: Annotated[Path, typer.Option("--out-dir")],
    config: ConfigOption = None,
) -> None:
    """Write a timestamped full backup (export) into out_dir."""
    typer.echo(
        "⚠ BACKUP IS PLAINTEXT SENSITIVE (includes private memories) — handle with care",
        err=True,
    )
    settings = load_settings(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"akasha-backup-{stamp}.json"
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        summary = export_database(session, out_path)
    typer.echo(f"wrote {out_path}")
    for table, count in summary.items():
        typer.echo(f"{table}: {count}")


@app.command("backfill-embeddings")
def backfill_embeddings(
    model: Annotated[str, typer.Option("--model")],
    limit: Annotated[int, typer.Option("--limit")] = 100,
    config: ConfigOption = None,
) -> None:
    """Compute + store embeddings for ACTIVE memories missing them for --model."""
    settings = load_settings(config)
    generator = build_embedding_generator(settings)
    if generator is None:
        typer.echo("no embedding provider configured", err=True)
        raise typer.Exit(code=1)
    from akasha.embedding_ops import backfill_memory_embeddings

    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        n = backfill_memory_embeddings(
            session, generator, embedding_model_id=model, limit=limit
        )
    typer.echo(f"backfilled {n} embeddings for model {model}")


@app.command("import")
def import_cmd(
    in_: Annotated[Path, typer.Option("--in")],
    config: ConfigOption = None,
) -> None:
    typer.echo("⚠ IMPORTED DATA IS PLAINTEXT SENSITIVE — handle with care", err=True)
    settings = load_settings(config)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        summary = import_database(session, in_)
    for table, count in summary.items():
        typer.echo(f"{table}: {count}")


def _run_worker_loop(
    *,
    config: Path | None,
    worker_id: str,
    job_type: list[str] | None,
    requeue_failures: bool,
    retry_after_seconds: int,
    idle_sleep_seconds: float,
    max_jobs: int | None,
    echo_idle: bool,
) -> None:
    if idle_sleep_seconds < 0:
        raise typer.BadParameter("idle sleep must be non-negative")
    if max_jobs is not None and max_jobs < 1:
        raise typer.BadParameter("max jobs must be at least 1")

    settings = load_settings(config)
    embedding_generator = build_embedding_generator(settings)
    provider_required_job_types = sorted(
        EMBEDDING_PROVIDER_JOB_TYPES.intersection(job_type or [])
    )
    if embedding_generator is None and provider_required_job_types:
        job_names = ", ".join(provider_required_job_types)
        verb = "requires" if len(provider_required_job_types) == 1 else "require"
        raise typer.BadParameter(f"{job_names} {verb} an embedding provider")
    claim_job_type = job_type
    if embedding_generator is None and job_type is None:
        claim_job_type = PROVIDERLESS_MEMORY_JOB_TYPES
    factory = make_session_factory(settings)
    completed = 0
    while max_jobs is None or completed < max_jobs:
        try:
            with session_scope(factory) as session:
                job = run_memory_job_once(
                    session,
                    worker_id,
                    claim_job_type,
                    requeue_failures=requeue_failures,
                    retry_after_seconds=retry_after_seconds,
                    embedding_generator=embedding_generator,
                )
        except OperationalError as exc:
            if max_jobs is not None:
                raise
            typer.echo(f"database unavailable, worker retrying: {exc}", err=True)
            sleep(idle_sleep_seconds)
            continue
        except Exception as exc:
            if max_jobs is not None:
                raise
            typer.echo(f"worker error, retrying: {exc}", err=True)
            sleep(idle_sleep_seconds)
            continue

        if job is None:
            if echo_idle:
                typer.echo("no job")
            if max_jobs is not None:
                return
            sleep(idle_sleep_seconds)
            continue

        typer.echo(f"{job.id} {job.job_type} {job.status}")
        if job.status == "failed":
            if job.payload_json.get("last_error"):
                typer.echo(job.payload_json["last_error"], err=True)
            raise typer.Exit(code=1)
        completed += 1
