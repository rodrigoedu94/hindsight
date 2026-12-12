"""Unit tests for the Oracle storage optimization migration (LIN-493)."""

import importlib.util
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from alembic.config import Config
from alembic.script import ScriptDirectory

_MIGRATION_PATH = (
    Path(__file__).parent.parent
    / "hindsight_api"
    / "alembic"
    / "versions"
    / "c4d5e6f7a8b9_oracle_drop_memory_units_search_vector.py"
)


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lin493_migration", _MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_drop_search_vector_migration_is_pg_noop() -> None:
    mod = _load_migration()
    executed: list[str] = []
    with (
        patch.object(mod, "run_for_dialect", side_effect=lambda *, pg, oracle: pg()),
        patch.object(mod.op, "execute", side_effect=executed.append),
    ):
        mod.upgrade()
        mod.downgrade()
    assert executed == []


def test_drop_search_vector_migration_oracle_upgrade_and_downgrade() -> None:
    mod = _load_migration()
    upgrade_sql: list[str] = []
    downgrade_sql: list[str] = []
    with (
        patch.object(mod, "run_for_dialect", side_effect=lambda *, pg, oracle: oracle()),
        patch.object(mod.op, "execute", side_effect=upgrade_sql.append),
    ):
        mod.upgrade()
    assert len(upgrade_sql) == 1
    assert "ALTER TABLE memory_units DROP COLUMN search_vector" in upgrade_sql[0]
    assert "SQLCODE != -904" in upgrade_sql[0]

    with (
        patch.object(mod, "run_for_dialect", side_effect=lambda *, pg, oracle: oracle()),
        patch.object(mod.op, "execute", side_effect=downgrade_sql.append),
    ):
        mod.downgrade()
    assert len(downgrade_sql) == 1
    assert "ALTER TABLE memory_units ADD (search_vector CLOB)" in downgrade_sql[0]
    assert "SQLCODE != -1430" in downgrade_sql[0]


def test_alembic_dag_single_head_includes_lin493_migration() -> None:
    cfg = Config()
    cfg.set_main_option("script_location", str(_MIGRATION_PATH.parent.parent))
    script = ScriptDirectory.from_config(cfg)
    heads = script.get_heads()
    assert len(heads) == 1
    revisions = {rev.revision for rev in script.walk_revisions("base", heads[0])}
    assert "c4d5e6f7a8b9" in revisions
