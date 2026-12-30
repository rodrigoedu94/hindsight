"""Opt-in validator for text retains."""

import re

from hindsight_api.engine.llm_wrapper import sanitize_text
from hindsight_api.extensions import (
    OperationValidatorExtension,
    RecallContext,
    ReflectContext,
    RetainContext,
    ValidationResult,
)
from hindsight_api.extensions.memory_defense import CREDENTIAL_PATTERNS

_START = r"(?<![A-Za-z0-9])"
_FIELD_NAME = (
    r"(?:password|passwd|senha|api[-_ ]?key|(?:access|refresh|auth)[-_ ]?token|token|(?:client[-_ ]?)?secret"
    r"|(?:secret|private)[-_ ]?access[-_ ]?key)"
)
_FIELD = re.compile(rf"{_START}(?:{_FIELD_NAME}|authorization)\s*$", re.IGNORECASE)
_SEPARATOR = r"""["']?\s*[:=]\s*"""
_VALUE = r"""(?:"[^"]|'[^']|[^\s"'])"""
_ASSIGNMENT = re.compile(rf"{_START}{_FIELD_NAME}{_SEPARATOR}{_VALUE}", re.IGNORECASE)
_AUTHORIZATION = re.compile(rf"""{_START}authorization{_SEPARATOR}["']?(?:Bearer|Basic)[ \t]+\S""", re.IGNORECASE)
_PATTERNS = (_ASSIGNMENT, _AUTHORIZATION, *CREDENTIAL_PATTERNS)


def _sensitive_field(key: object, value: object) -> bool:
    field = sanitize_text(key) if isinstance(key, str) else None
    if field and _FIELD.search(field):
        return value not in (None, "") or _sensitive(key)
    return _sensitive(key) or _sensitive(value)


def _sensitive(value: object) -> bool:
    if isinstance(value, str):
        text = sanitize_text(value) or ""
        return any(pattern.search(text) for pattern in _PATTERNS)
    if isinstance(value, dict):
        return any(_sensitive_field(key, item) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(map(_sensitive, value))
    return False


class CredentialGuard(OperationValidatorExtension):
    """Reject recognized credentials before processing or enqueueing a retain group.

    Configure HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION with
    hindsight_api.extensions.builtin.credentials:CredentialGuard to opt in.
    This uses the single validator slot. Preserve any existing authorization checks.
    Retain audit events keep their metadata but omit both bodies, even on success.
    """

    omit_retain_audit_bodies = True

    async def validate_retain(self, ctx: RetainContext) -> ValidationResult:
        if _sensitive((ctx.contents, ctx.document_id, ctx.document_tags, ctx.strategy)):
            return ValidationResult.reject("Credentials are not allowed in retain requests", status_code=422)
        return ValidationResult.accept()

    async def validate_recall(self, ctx: RecallContext) -> ValidationResult:
        return ValidationResult.accept()

    async def validate_reflect(self, ctx: ReflectContext) -> ValidationResult:
        return ValidationResult.accept()
