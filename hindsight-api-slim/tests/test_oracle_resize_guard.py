from unittest.mock import Mock

import pytest

from hindsight_api.engine.db.oracle_vector_resize import (
    _drop_empty_oracle_embedding_column,
    _migrate_oracle_embedding_dimension,
    ensure_oracle_embedding_dimension,
    is_resize_guard,
)


@pytest.mark.parametrize("dimension", [-1, 0, 65536, True, 1.5])
def test_invalid_dimension_is_rejected_before_opening_the_database(dimension):
    with pytest.raises(ValueError, match="1 to 65535"):
        ensure_oracle_embedding_dimension("", dimension, None, ("memory_units",))


@pytest.mark.parametrize(
    "name, condition, expected",
    [
        ("MEMORY_UNITS_EMBEDDING_RESIZE", "embedding IS NULL", True),
        ("HS_RESIZE_0123456789ABCDEFABCD", '"EMBEDDING" IS NULL', True),
        ("HS_REIDX_0123456789ABCDEFABCD", "embedding IS NULL", True),
        ("HS_REIDX_0123456789ABCDEFABCD", "id IS NOT NULL", False),
        ("MENTAL_MODELS_EMBEDDING_RESIZE", "embedding IS NULL", False),
        ("MEMORY_UNITS_EMBEDDING_RESIZE", "text IS NOT NULL", False),
        ("HS_RESIZE_0123456789ABCDEFABCD", "embedding IS NULL OR id IS NOT NULL", False),
        ("HS_RESIZE_0123456789ABCDEFABCD", None, False),
        ("HS_RESIZE_DEADBEEF", "embedding IS NULL", False),
        ("CUSTOM_GUARD", "embedding IS NULL", False),
    ],
)
def test_recovery_recognizes_only_its_own_checks(name, condition, expected):
    assert is_resize_guard("memory_units", name, condition) is expected


@pytest.mark.parametrize(
    "error", ["ORA-02264: name already used by an existing constraint", "ORA-02293: check violated"]
)
def test_unconfirmed_resize_guard_never_drops_the_column(error):
    cursor = Mock()
    cursor.execute.side_effect = [RuntimeError(error), None]
    with pytest.raises(RuntimeError, match=error):
        _drop_empty_oracle_embedding_column(cursor, "memory_units")
    assert cursor.execute.call_count == 1
    assert "CHECK (embedding IS NULL)" in cursor.execute.call_args.args[0]


def test_failed_drop_removes_only_the_new_check():
    cursor = Mock()
    cursor.execute.side_effect = [None, RuntimeError("column still in use"), None]
    with pytest.raises(RuntimeError, match="column still in use"):
        _drop_empty_oracle_embedding_column(cursor, "memory_units")
    add, drop, cleanup = [c.args[0] for c in cursor.execute.call_args_list]
    guard = add.split("ADD CONSTRAINT ")[1].split()[0]
    assert drop == "ALTER TABLE memory_units DROP COLUMN embedding"
    assert cleanup == f"ALTER TABLE memory_units DROP CONSTRAINT {guard}"


@pytest.fixture
def interrupted_resize_cursor():
    cursor = Mock()
    index = ("IDX_MU_EMBEDDING_HNSW", "TEST", "TEST", "NEIGHBOR_PARTITIONS_IVF", "NO", "VALID")

    def metadata():
        statement = cursor.execute.call_args.args[0]
        if "all_tab_columns" in statement:
            return [("EMBEDDING", "VECTOR(768, FLOAT32)")]
        if "all_constraints" in statement:
            return [("HS_REIDX_0123456789ABCDEFABCD", "embedding IS NULL")]
        ddl = [call.args[0] for call in cursor.execute.call_args_list]
        built = sum("CREATE VECTOR INDEX" in sql for sql in ddl)
        dropped = sum("DROP COLUMN" in sql for sql in ddl)
        return [index] if built > dropped else []

    cursor.fetchall.side_effect = metadata
    cursor.fetchone.return_value = None
    return cursor


def test_retargeted_restart_only_builds_the_final_index(interrupted_resize_cursor):
    cursor = interrupted_resize_cursor
    _migrate_oracle_embedding_dimension(cursor, "memory_units", 1536)
    sql = [call.args[0].strip().upper() for call in cursor.execute.call_args_list]
    creates = [i for i, statement in enumerate(sql) if statement.startswith("CREATE VECTOR INDEX")]
    add = next(i for i, statement in enumerate(sql) if "ADD (EMBEDDING VECTOR(1536," in statement)
    assert "HS_REIDX_" in sql[add]
    assert len(creates) == 1 and creates[0] > add


def test_conflicting_index_name_blocks_recovery_before_ddl():
    cursor = Mock()
    cursor.fetchall.side_effect = [[("ID", None)], []]
    cursor.fetchone.return_value = ("OTHER_TABLE",)
    with pytest.raises(RuntimeError, match="IDX_MU_EMBEDDING_HNSW"):
        _migrate_oracle_embedding_dimension(cursor, "memory_units", 1536)
    assert all(call.args[0].lstrip().startswith("SELECT") for call in cursor.execute.call_args_list)
