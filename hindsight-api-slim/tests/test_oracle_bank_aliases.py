"""Tests for Oracle 26ai boolean SQL rewrites, execute_ignoring_dup, and bank_aliases."""

from __future__ import annotations

import types
import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest

from hindsight_api.engine import bank_aliases
from hindsight_api.engine.db import _oracle_helpers
from hindsight_api.engine.db import oracle as oracle_db
from hindsight_api.engine.db.oracle import (
    _EQ_FALSE_RE,
    _EQ_TRUE_RE,
    OracleConnection,
    OracleLiteralStr,
    _convert_arg,
    _rewrite_pg_to_oracle,
)
from hindsight_api.extensions import OperationValidationError

UUID_BANK_A = "550e8400-e29b-41d4-a716-446655440000"
UUID_BANK_B = "660e8400-e29b-41d4-a716-446655440001"
UUID_ALIAS_1 = "770e8400-e29b-41d4-a716-446655440002"
UUID_ALIAS_2 = "880e8400-e29b-41d4-a716-446655440003"


def test_eq_true_false_rewrite_handles_spaces_compact_forms_and_preserves_literals():
    sql = (
        "UPDATE bank_aliases SET is_primary = FALSE "
        "WHERE bank_id = $1 AND is_primary = TRUE AND enabled=true AND active=FALSE "
        "AND note = 'is_primary = TRUE and active = FALSE' "
        "AND alt = q'[flag = TRUE]' "
        "-- keep = TRUE in line comment\n"
        "/* keep = FALSE in block comment */"
    )
    rewritten, _, _ = _rewrite_pg_to_oracle(sql)
    assert "SET is_primary = 0" in rewritten
    assert "AND is_primary = 1" in rewritten
    assert "AND enabled= 1" in rewritten
    assert "AND active= 0" in rewritten
    assert "'is_primary = TRUE and active = FALSE'" in rewritten
    assert "q'[flag = TRUE]'" in rewritten
    assert "-- keep = TRUE in line comment" in rewritten
    assert "/* keep = FALSE in block comment */" in rewritten


def test_eq_true_false_rewrite_preserves_quoted_identifiers():
    sql = (
        'SELECT "Flag = TRUE", "col"" = TRUE", "it\'s = FALSE" '
        'FROM "tbl = FALSE" '
        'WHERE "Flag = TRUE" = TRUE AND "is_primary = FALSE" = FALSE '
        "AND note = 'say \"Flag = TRUE\"' "
        '-- "Flag = TRUE"\n'
        "AND active = TRUE"
    )
    rewritten, _, _ = _rewrite_pg_to_oracle(sql)
    assert 'SELECT "Flag = TRUE", "col"" = TRUE", "it\'s = FALSE"' in rewritten
    assert 'FROM "tbl = FALSE"' in rewritten
    assert 'WHERE "Flag = TRUE" = 1' in rewritten
    assert 'AND "is_primary = FALSE" = 0' in rewritten
    assert "'say \"Flag = TRUE\"'" in rewritten
    assert '-- "Flag = TRUE"' in rewritten
    assert "AND active = 1" in rewritten


def test_eq_true_false_rewrite_does_not_corrupt_plsql_operators():
    plsql = "BEGIN v_flag := TRUE; DBMS_STATS.GATHER_TABLE_STATS(cascade => TRUE); END;"
    rewritten, _, _ = _rewrite_pg_to_oracle(plsql)
    assert "v_flag := TRUE;" in rewritten
    assert "cascade => TRUE" in rewritten
    assert _EQ_TRUE_RE.search("WHERE is_primary = TRUE") is not None
    assert _EQ_FALSE_RE.search("SET is_primary = FALSE") is not None


def test_convert_arg_maps_bool_to_int_and_preserves_literal_str_lists():
    true_val = _convert_arg(True)
    false_val = _convert_arg(False)
    assert true_val == 1 and type(true_val) is int
    assert false_val == 0 and type(false_val) is int

    raw_query, _, _ = _rewrite_pg_to_oracle("SELECT alias FROM bank_aliases WHERE alias = ANY($1::text[])")
    literal_params = {"1": _convert_arg([OracleLiteralStr(UUID_ALIAS_1), OracleLiteralStr("plain")])}
    _, expanded_literal = OracleConnection._expand_any_lists(raw_query, literal_params)
    assert expanded_literal is not None
    assert expanded_literal["any0_0"] == UUID_ALIAS_1
    assert isinstance(expanded_literal["any0_0"], str)

    uuid_params = {"1": _convert_arg([UUID_ALIAS_1])}
    _, expanded_uuid = OracleConnection._expand_any_lists(raw_query, uuid_params)
    assert expanded_uuid is not None
    assert expanded_uuid["any0_0"] == uuid.UUID(UUID_ALIAS_1).bytes


@pytest.mark.asyncio
async def test_execute_ignoring_dup_honors_zero_rowcount_and_ora_00001():
    class _StubCursor:
        def __init__(self, *, rowcount: int | None = 1, error: Exception | None = None):
            self.rowcount = rowcount
            self._error = error

        async def execute(self, _query: str, _params: dict[str, Any]) -> None:
            if self._error is not None:
                raise self._error

    assert await _oracle_helpers.execute_ignoring_dup(_StubCursor(rowcount=1), "INSERT ...", {}) is True
    assert await _oracle_helpers.execute_ignoring_dup(_StubCursor(rowcount=0), "INSERT ...", {}) is False
    assert await _oracle_helpers.execute_ignoring_dup(_StubCursor(rowcount=None), "INSERT ...", {}) is True
    assert (
        await _oracle_helpers.execute_ignoring_dup(
            _StubCursor(error=RuntimeError("ORA-00001: unique constraint violated")), "INSERT ...", {}
        )
        is False
    )
    with pytest.raises(RuntimeError, match="ORA-02291"):
        await _oracle_helpers.execute_ignoring_dup(
            _StubCursor(error=RuntimeError("ORA-02291: integrity constraint violated")), "INSERT ...", {}
        )


class _FakeOutVar:
    def __init__(self) -> None:
        self._values: list[Any] = []

    def set_values(self, values: list[Any]) -> None:
        self._values = values

    def getvalue(self) -> list[Any]:
        return list(self._values)


@dataclass
class _InMemoryOracleAliasDB:
    """Minimal stateful Oracle engine validating rewritten SQL, binds, and constraints."""

    banks: set[str] = field(default_factory=set)
    aliases: dict[str, dict[str, Any]] = field(default_factory=dict)
    executed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    _seq: int = 0

    def snapshot(self) -> tuple[set[str], dict[str, dict[str, Any]]]:
        return set(self.banks), {k: dict(v) for k, v in self.aliases.items()}

    def restore(self, snap: tuple[set[str], dict[str, dict[str, Any]]]) -> None:
        self.banks, self.aliases = set(snap[0]), {k: dict(v) for k, v in snap[1].items()}

    def check_varchar(self, value: Any) -> str:
        assert isinstance(value, str), f"Expected VARCHAR2 str bind, got {type(value).__name__}: {value!r}"
        return value

    def check_flag(self, value: Any) -> int:
        assert type(value) is int and value in (0, 1), f"Expected NUMBER(1) bind, got {type(value).__name__}: {value!r}"
        return value


class _FakeOracleAliasCursor:
    def __init__(self, db: _InMemoryOracleAliasDB, raw_conn: _FakeOracleAliasRawConn) -> None:
        self._db = db
        self._raw_conn = raw_conn
        self.rowcount = 0
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.arraysize = 100
        self.prefetchrows = 100

    def var(self, _db_type: Any, arraysize: int = 1) -> _FakeOutVar:  # noqa: ARG002
        return _FakeOutVar()

    def setinputsizes(self, **_kwargs: Any) -> None:
        pass

    def close(self) -> None:
        pass

    def _exec_savepoint(self, upper: str) -> None:
        if upper.startswith("SAVEPOINT "):
            self._raw_conn.savepoints[upper.split()[1]] = self._db.snapshot()
            return
        self._db.restore(self._raw_conn.savepoints[upper.split()[3]])

    def _exec_insert(self, upper: str, params: dict[str, Any]) -> None:
        assert "FROM DUAL" in upper, f"Oracle ORA-00923: missing FROM DUAL in {upper}"
        alias = self._db.check_varchar(params["1"])
        bank_id = self._db.check_varchar(params["2"])
        if alias in self._db.banks:
            self.rowcount = 0
            return
        if alias in self._db.aliases:
            raise RuntimeError("ORA-00001: unique constraint (PK_BANK_ALIASES) violated")
        if bank_id not in self._db.banks:
            raise RuntimeError("ORA-02291: integrity constraint (FK_BANK_ALIASES_BANK) violated")
        self._db._seq += 1
        self._db.aliases[alias] = {"alias": alias, "bank_id": bank_id, "is_primary": 0, "created_at": self._db._seq}
        self.rowcount = 1

    def _select_bank_by_alias(self, params: dict[str, Any]) -> None:
        row = self._db.aliases.get(self._db.check_varchar(params["1"]))
        self.description = [("BANK_ID",)]
        self._rows = [(row["bank_id"],)] if row else []

    def _select_many_aliases(self, params: dict[str, Any]) -> None:
        wanted = {self._db.check_varchar(v) for k, v in params.items() if k.startswith("any")}
        self.description = [("ALIAS",), ("BANK_ID",)]
        self._rows = [
            (r["alias"], r["bank_id"])
            for r in self._db.aliases.values()
            if r["alias"] in wanted and r["alias"] not in self._db.banks
        ]

    def _select_list_aliases(self, params: dict[str, Any]) -> None:
        bank_id = self._db.check_varchar(params["1"])
        matches = sorted(
            (r for r in self._db.aliases.values() if r["bank_id"] == bank_id),
            key=lambda r: (-r["is_primary"], r["created_at"], r["alias"]),
        )
        self.description = [("ALIAS",), ("IS_PRIMARY",)]
        self._rows = [(r["alias"], r["is_primary"]) for r in matches]

    def _select_primary_aliases(self, _params: dict[str, Any]) -> None:
        self.description = [("BANK_ID",), ("ALIAS",)]
        self._rows = [(r["bank_id"], r["alias"]) for r in self._db.aliases.values() if r["is_primary"] == 1]

    def _select_owned_alias(self, params: dict[str, Any]) -> None:
        row = self._db.aliases.get(self._db.check_varchar(params["1"]))
        bank_id = self._db.check_varchar(params["2"])
        self.description = [("1",)]
        self._rows = [(1,)] if row and row["bank_id"] == bank_id else []

    def _exec_select(self, upper: str, params: dict[str, Any]) -> None:
        handlers = (
            ("SELECT BANK_ID FROM BANK_ALIASES WHERE ALIAS = :1", self._select_bank_by_alias),
            ("SELECT A.ALIAS, A.BANK_ID FROM BANK_ALIASES A", self._select_many_aliases),
            ("SELECT ALIAS, IS_PRIMARY FROM BANK_ALIASES WHERE BANK_ID = :1", self._select_list_aliases),
            ("SELECT BANK_ID, ALIAS FROM BANK_ALIASES WHERE IS_PRIMARY = 1", self._select_primary_aliases),
            ("SELECT 1 FROM BANK_ALIASES WHERE ALIAS = :1 AND BANK_ID = :2", self._select_owned_alias),
        )
        for prefix, handler in handlers:
            if upper.startswith(prefix):
                handler(params)
                return
        raise AssertionError(f"Unhandled SELECT: {upper}")

    @staticmethod
    def _is_other_primary(row: dict[str, Any], bank_id: str, alias: str) -> bool:
        return row["bank_id"] == bank_id and row["is_primary"] == 1 and row["alias"] != alias

    def _exec_demote(self, params: dict[str, Any]) -> None:
        bank_id = self._db.check_varchar(params["1"])
        excluded = self._db.check_varchar(params["2"])
        changed = 0
        for row in self._db.aliases.values():
            if self._is_other_primary(row, bank_id, excluded):
                row["is_primary"] = 0
                changed += 1
        self.rowcount = changed

    def _exec_set_primary(self, params: dict[str, Any]) -> None:
        flag = self._db.check_flag(params["1"])
        alias = self._db.check_varchar(params["2"])
        bank_id = self._db.check_varchar(params["3"])
        if flag == 1 and any(self._is_other_primary(r, bank_id, alias) for r in self._db.aliases.values()):
            raise RuntimeError("ORA-00001: unique constraint (IDX_BANK_ALIASES_ONE_PRIMARY) violated")
        row = self._db.aliases.get(alias)
        if row and row["bank_id"] == bank_id:
            row["is_primary"] = flag
            self.rowcount = 1
            return
        self.rowcount = 0

    def _exec_delete(self, params: dict[str, Any]) -> None:
        alias = self._db.check_varchar(params["1"])
        bank_id = self._db.check_varchar(params["2"])
        row = self._db.aliases.get(alias)
        out_var = params["ret_0"]
        if row and row["bank_id"] == bank_id:
            del self._db.aliases[alias]
            out_var.set_values([alias])
            self.rowcount = 1
            return
        out_var.set_values([])
        self.rowcount = 0

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        bound = dict(params or {})
        self._db.executed.append((query, bound))
        upper = " ".join(query.split()).upper()
        assert " = TRUE" not in upper and " = FALSE" not in upper, f"Untranslated boolean literal: {query}"
        assert "ON CONFLICT" not in upper, f"Untranslated ON CONFLICT: {query}"

        dispatch = (
            (("SAVEPOINT ", "ROLLBACK TO SAVEPOINT "), lambda: self._exec_savepoint(upper)),
            (("INSERT INTO BANK_ALIASES",), lambda: self._exec_insert(upper, bound)),
            (("SELECT ",), lambda: self._exec_select(upper, bound)),
            (
                ("UPDATE BANK_ALIASES SET IS_PRIMARY = 0 WHERE BANK_ID = :1 AND IS_PRIMARY = 1",),
                lambda: self._exec_demote(bound),
            ),
            (
                ("UPDATE BANK_ALIASES SET IS_PRIMARY = :1 WHERE ALIAS = :2 AND BANK_ID = :3",),
                lambda: self._exec_set_primary(bound),
            ),
            (
                ("DELETE FROM BANK_ALIASES WHERE ALIAS = :1 AND BANK_ID = :2 RETURNING ALIAS INTO :RET_0",),
                lambda: self._exec_delete(bound),
            ),
        )
        for prefixes, handler in dispatch:
            if upper.startswith(prefixes):
                handler()
                return
        raise AssertionError(f"Unhandled Oracle SQL in test stub: {query}")

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeOracleAliasRawConn:
    def __init__(self, db: _InMemoryOracleAliasDB) -> None:
        self._db = db
        self.version = "23.26.4.1.0"
        self.savepoints: dict[str, tuple[set[str], dict[str, dict[str, Any]]]] = {}

    def cursor(self) -> _FakeOracleAliasCursor:
        return _FakeOracleAliasCursor(self._db, self)


class _FakeOraclePool:
    def __init__(self, db: _InMemoryOracleAliasDB) -> None:
        self._db = db

    async def acquire(self) -> OracleConnection:
        return OracleConnection(_FakeOracleAliasRawConn(self._db))

    async def release(self, _conn: OracleConnection) -> None:
        pass


@pytest.mark.asyncio
async def test_bank_aliases_full_lifecycle_on_oracle_with_uuid_ids(monkeypatch):
    fake_oracledb = types.SimpleNamespace(
        DB_TYPE_VARCHAR="VARCHAR",
        DB_TYPE_NUMBER="NUMBER",
        DB_TYPE_CLOB="CLOB",
        DB_TYPE_TIMESTAMP_TZ="TIMESTAMP_TZ",
    )
    monkeypatch.setattr(oracle_db, "_import_oracledb", lambda: fake_oracledb)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    db = _InMemoryOracleAliasDB(banks={UUID_BANK_A, UUID_BANK_B})
    pool = _FakeOraclePool(db)

    await bank_aliases.create_alias(pool, UUID_BANK_A, UUID_ALIAS_1, primary=True)
    assert await bank_aliases._lookup(pool, UUID_ALIAS_1) == UUID_BANK_A
    assert await bank_aliases.list_aliases(pool, UUID_BANK_A) == [
        bank_aliases.BankAlias(alias=UUID_ALIAS_1, primary=True)
    ]
    assert await bank_aliases.primary_aliases(pool, [UUID_BANK_A, UUID_BANK_B]) == {UUID_BANK_A: UUID_ALIAS_1}

    with pytest.raises(OperationValidationError) as exc_bank:
        await bank_aliases.create_alias(pool, UUID_BANK_A, UUID_BANK_B)
    assert exc_bank.value.status_code == 409

    with pytest.raises(OperationValidationError) as exc_dup:
        await bank_aliases.create_alias(pool, UUID_BANK_B, UUID_ALIAS_1)
    assert exc_dup.value.status_code == 409

    await bank_aliases.create_alias(pool, UUID_BANK_A, UUID_ALIAS_2)
    assert await bank_aliases.set_primary(pool, UUID_BANK_A, UUID_ALIAS_2, True) is True
    assert await bank_aliases.list_aliases(pool, UUID_BANK_A) == [
        bank_aliases.BankAlias(alias=UUID_ALIAS_2, primary=True),
        bank_aliases.BankAlias(alias=UUID_ALIAS_1, primary=False),
    ]
    assert await bank_aliases.primary_aliases(pool, [UUID_BANK_A]) == {UUID_BANK_A: UUID_ALIAS_2}
    assert await bank_aliases.set_primary(pool, UUID_BANK_B, UUID_ALIAS_2, True) is False

    resolved = await bank_aliases.resolve_many(pool, [UUID_ALIAS_1, UUID_BANK_B, "unknown-id"])
    assert resolved == [UUID_BANK_A, UUID_BANK_B, "unknown-id"]

    assert await bank_aliases.delete_alias(pool, UUID_BANK_B, UUID_ALIAS_1) is False
    assert await bank_aliases.delete_alias(pool, UUID_BANK_A, UUID_ALIAS_1) is True
    assert await bank_aliases._lookup(pool, UUID_ALIAS_1) is None


@pytest.mark.asyncio
async def test_bank_aliases_create_keeps_postgresql_sql_unchanged(monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: False)
    seen: list[tuple[str, tuple[Any, ...]]] = []

    class _PgConn:
        backend_type = "postgresql"

        async def fetchval(self, query: str, *args: Any) -> Any:
            seen.append((query, args))
            return args[0]

    class _PgPool:
        async def acquire(self) -> _PgConn:
            return _PgConn()

        async def release(self, _conn: _PgConn) -> None:
            pass

    await bank_aliases.create_alias(_PgPool(), "bank-1", "alias-1")
    assert len(seen) == 1
    sql, args = seen[0]
    assert "FROM DUAL" not in sql
    assert "ON CONFLICT (alias) DO NOTHING" in sql
    assert "RETURNING alias" in sql
    assert args == ("alias-1", "bank-1")
