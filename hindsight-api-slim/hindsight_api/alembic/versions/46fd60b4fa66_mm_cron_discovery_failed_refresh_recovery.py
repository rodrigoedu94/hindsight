"""Let the scheduled mental-model scan recover failed automatic refreshes on PostgreSQL

Revision ID: 46fd60b4fa66
Revises: e9f0a1b2c3d4
Create Date: 2026-12-13

A ``refresh_after_consolidation`` model whose refresh failed is paused for
``mental_model_failed_refresh_cooldown_seconds`` and then becomes eligible again.
The maintenance loop's scan re-submits it once the cooldown has elapsed
(``failed_refresh_recovery_due``), which needs ``last_refresh_failed_at`` and
``refresh_after_consolidation`` on each discovery row. Oracle's discovery
(``engine/memories/ora/maintenance_discovery.py``) already returns both; the
PostgreSQL routine ``mental_models_with_cron()`` (``d4f7a2c9e1b5``) did not, so on
PostgreSQL that recovery could never fire from the scan.

Two parts:

- ``mental_models_with_cron()`` returns the two columns and also selects
  ``refresh_after_consolidation`` models that carry a ``last_refresh_failed_at``.
  Its result type changes, which ``CREATE OR REPLACE`` cannot do, so it is dropped
  and recreated; both statements are skipped when the deployment owns the routine
  (``_owned.py``). The maintenance loop reads the new columns with ``.get()``, so
  an owned routine that still returns the old shape keeps its cron schedules.
- ``idx_mental_models_refresh_failed`` — a partial index for the new arm, so a
  tenant with no failed model still costs an empty index scan (``f2a7c9d4b168``).

PostgreSQL only: Oracle has no discovery routine; its scan is plain Python.
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api.alembic._dialect import run_for_dialect
from hindsight_api.alembic._owned import execute_unless_owned
from hindsight_api.config import get_config

revision: str = "46fd60b4fa66"
down_revision: str | Sequence[str] | None = "e9f0a1b2c3d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "idx_mental_models_refresh_failed"
_ROUTINE = "mental_models_with_cron"

# Copied from c8b4e2a71f95, which explains both arms and the lock_timeout.
_LOCK_TIMEOUT = "250ms"
_SKIP_ARMS = """
                EXCEPTION
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
"""

_CRON_COLUMNS = (
    "refresh_cron text, last_refreshed_at timestamptz, full_refresh_cron text, last_full_refreshed_at timestamptz"
)
_CRON_SELECT = (
    "mm.trigger->>'refresh_cron', mm.last_refreshed_at,\n"
    "                               mm.trigger->>'full_refresh_cron', mm.last_full_refreshed_at"
)
_CRON_WHERE = (
    "COALESCE(mm.trigger->>'refresh_cron', '') <> ''\n"
    "                               OR COALESCE(mm.trigger->>'full_refresh_cron', '') <> ''"
)
_RECOVERY_COLUMNS = ", refresh_after_consolidation boolean, last_refresh_failed_at timestamptz"
_RECOVERY_SELECT = (
    ",\n                               COALESCE(mm.trigger->>'refresh_after_consolidation', '') = 'true',"
    " mm.last_refresh_failed_at"
)
# Matches the partial index predicate, so the planner can OR the three partial indexes.
_RECOVERY_WHERE = (
    "\n                               OR (mm.last_refresh_failed_at IS NOT NULL"
    " AND COALESCE(mm.trigger->>'refresh_after_consolidation', '') = 'true')"
)


def _target_schema() -> str | None:
    return context.config.get_main_option("target_schema")


def _prefix(schema: str | None) -> str:
    return f'"{schema}".' if schema else ""


def _is_install_run() -> bool:
    """True for the single run that owns the routines (mirrors c8b4e2a71f95)."""
    target = _target_schema()
    return not target or target == (get_config().database_schema or "public")


def _routine_sql(schema: str, *, with_recovery: bool) -> str:
    columns = _CRON_COLUMNS + (_RECOVERY_COLUMNS if with_recovery else "")
    select = _CRON_SELECT + (_RECOVERY_SELECT if with_recovery else "")
    where = _CRON_WHERE + (_RECOVERY_WHERE if with_recovery else "")
    return f"""
        CREATE OR REPLACE FUNCTION {schema}{_ROUTINE}()
        RETURNS TABLE(schema_name text, bank_id text, mental_model_id text,
                     {columns})
        LANGUAGE plpgsql STABLE
        AS $fn$
        DECLARE
            sch text;
            prev_lock_timeout text;
        BEGIN
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '{_LOCK_TIMEOUT}', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'mental_models' AND c.relkind = 'r'
            LOOP
                BEGIN
                    RETURN QUERY EXECUTE format($q$
                        SELECT %1$L::text, mm.bank_id::text, mm.id::text,
                               {select}
                        FROM %1$I.mental_models mm
                        WHERE ({where})
                          AND NOT EXISTS (
                              SELECT 1 FROM %1$I.async_operations o
                              WHERE o.bank_id = mm.bank_id
                                AND o.operation_type = 'refresh_mental_model'
                                AND o.status IN ('pending', 'processing')
                                AND o.task_payload->>'mental_model_id' = mm.id::text
                          )
                    $q$, sch);
{_SKIP_ARMS}                END;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $fn$;
        """


def _replace_routine(*, with_recovery: bool) -> None:
    if not _is_install_run():
        return
    schema = _prefix(_target_schema())
    execute_unless_owned(_ROUTINE, f"DROP FUNCTION IF EXISTS {schema}{_ROUTINE}()")
    execute_unless_owned(_ROUTINE, _routine_sql(schema, with_recovery=with_recovery))


def _pg_upgrade() -> None:
    schema = _prefix(_target_schema())
    op.execute(
        f"CREATE INDEX IF NOT EXISTS {_INDEX} ON {schema}mental_models (bank_id) "
        "WHERE last_refresh_failed_at IS NOT NULL"
    )
    _replace_routine(with_recovery=True)


def _pg_downgrade() -> None:
    schema = _prefix(_target_schema())
    _replace_routine(with_recovery=False)
    op.execute(f"DROP INDEX IF EXISTS {schema}{_INDEX}")


def upgrade() -> None:
    # Oracle slot intentionally absent: Oracle discovery is a Python scan that
    # already returns the recovery columns (ora/maintenance_discovery.py).
    run_for_dialect(pg=_pg_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade)
