from unittest.mock import Mock

import pytest

from hindsight_api.engine.db.oracle_vector_resize import (
    _drop_empty_oracle_embedding_column,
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
