import pytest

from hindsight_api.engine.memory_engine import MentalModelRefreshError
from hindsight_api.engine.providers.openai_compatible_llm import ProviderResponseError
from hindsight_api.engine.remote_retry import is_transient_remote_error, jittered_backoff


def test_jittered_backoff_grows_caps_and_jitters():
    assert 0.8 <= jittered_backoff(0, 1.0, 10.0) <= 1.2
    assert 1.6 <= jittered_backoff(1, 1.0, 10.0) <= 2.4
    assert 8.0 <= jittered_backoff(10, 1.0, 10.0) <= 12.0  # capped at max_backoff, then jittered


def test_is_transient_remote_error_honors_provider_retryable_marker():
    transient = ProviderResponseError("generation failed", retryable=True, served_by="openrouter-upstream")
    permanent = ProviderResponseError("content_filter refusal", retryable=False, served_by="openrouter-upstream")
    assert is_transient_remote_error(transient) is True
    assert is_transient_remote_error(permanent) is False


class _RejectedRequest(Exception):
    status_code = 400


class _Overloaded(Exception):
    status_code = 503


@pytest.mark.parametrize(
    ("cause", "transient"),
    [
        (_RejectedRequest("bad request"), False),
        (_Overloaded("overloaded"), True),
        (ProviderResponseError("empty reply", retryable=True), True),
        (None, False),
    ],
)
def test_a_refresh_error_takes_the_verdict_of_what_it_wraps(cause, transient):
    """``MentalModelRefreshError.retryable`` is True by default and means "run the job again"."""
    error = MentalModelRefreshError("refresh failed", outcome="refresh_failed_error", reason="no_answer")
    error.__cause__ = cause
    assert is_transient_remote_error(error) is transient
