"""Connection selection for rename-bank. Updated 2026-12-26 21:24 UTC by Codex (LIN-547)."""

import re
from urllib.parse import SplitResult, parse_qs, unquote, urlsplit

from ..config import DEFAULT_DATABASE_SCHEMA, HindsightConfig
from ..db_url import is_oracle_url


class RenameBankError(Exception):
    """A rename-bank precondition failed; nothing was changed."""


def _oracle_url(value: str, variable: str) -> SplitResult:
    if not value.lower().startswith(("oracle://", "oracle+oracledb://")):
        raise RenameBankError(f"{variable} must point to Oracle.")
    try:
        url = urlsplit(value)
        if url.port == 0:
            raise ValueError
        return url
    except ValueError:
        raise RenameBankError(f"Invalid {variable}.") from None


def _oracle_user(value: str, variable: str) -> str:
    url = _oracle_url(value, variable)
    destination = parse_qs(url.query).get("dsn", [url.hostname or ""])[0]
    if not destination.strip():
        raise RenameBankError(f"{variable} requires an explicit Oracle host or dsn.")
    return _direct_login(unquote(url.username or ""))


def _direct_login(user: str) -> str:
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_$#]*", user):
        return user.upper()
    if quoted := re.fullmatch(r'"([A-Za-z][A-Za-z0-9_$#]*)"', user):
        return quoted[1]
    return ""


def _check_oracle_target(runtime: str, migration: str, schema: str) -> None:
    runtime_user = _oracle_user(runtime, "HINDSIGHT_API_DATABASE_URL")
    migration_user = _oracle_user(migration, "HINDSIGHT_API_MIGRATION_DATABASE_URL")
    if schema not in ("", DEFAULT_DATABASE_SCHEMA):
        return
    if runtime_user and runtime_user == migration_user:
        return
    raise RenameBankError(
        "Set --schema or HINDSIGHT_API_DATABASE_SCHEMA explicitly when the Oracle logins differ or are unknown."
    )


def rename_database_url(config: HindsightConfig, schema: str) -> str:
    migration = config.migration_database_url
    try:
        if not migration or not is_oracle_url(config.database_url):
            return config.database_url
    except ValueError:
        raise RenameBankError("Invalid HINDSIGHT_API_DATABASE_URL.") from None
    _check_oracle_target(config.database_url, migration, schema)
    return migration
