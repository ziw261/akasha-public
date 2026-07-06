from pathlib import Path

from sqlalchemy import text


def apply_migration(engine, migration_name: str, sql: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
        )
        applied = connection.scalar(
            text("SELECT 1 FROM schema_migrations WHERE version = :version"),
            {"version": migration_name},
        )
        if applied:
            print(f"already applied {migration_name}")
            return
        connection.execute(text(sql))
        connection.execute(
            text("INSERT INTO schema_migrations (version) VALUES (:version)"),
            {"version": migration_name},
        )
    print(f"applied {migration_name}")


def migration_paths() -> list[Path]:
    migrations_dir = _migrations_dir()
    migrations = sorted(migrations_dir.glob("*.sql"))
    if not migrations:
        msg = f"no migrations found in {migrations_dir}"
        raise FileNotFoundError(msg)
    return migrations


def latest_migration_name() -> str:
    return migration_paths()[-1].name


def _migrations_dir() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / "migrations",
        Path(__file__).resolve().parents[1] / "migrations",
        Path.cwd() / "migrations",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    msg = "migrations directory not found"
    raise FileNotFoundError(msg)
