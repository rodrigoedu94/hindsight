"""Only the configured API endpoint may receive credentials or acknowledge a request."""

import threading
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import hindsight_hermes as plugin
import pytest
from hindsight_hermes.sessions import SessionLink, SessionOptions


@contextmanager
def _endpoint(requests, *, status=200, location=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            requests.append(
                (
                    self.command,
                    self.path,
                    self.headers.get("Authorization"),
                    self.rfile.read(int(self.headers.get("Content-Length", 0))),
                )
            )
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_session_redirect_never_reaches_another_origin(status):
    original, redirected = [], []
    with _endpoint(redirected) as target, _endpoint(original, status=status, location=target) as api:
        link = SessionLink(
            api_url=api,
            bank_id="team",
            session_id="s",
            api_key="fixture-key",
            options=SessionOptions(document_id="doc"),
        )
        messages = [{"id": "1", "role": "user", "content": "fixture message"}]
        with pytest.raises(urllib.error.HTTPError) as error:
            link.append(messages, turn_end=True)
        error.value.close()
        assert error.value.code == status
        assert not link.finish_turn(messages)  # Neither attempt confirmed a session save.
    assert redirected == []
    request, first, retry = original
    assert first == retry == request
    assert request[:3] == ("POST", "/v1/default/banks/team/sessions/s", "Bearer fixture-key")
    assert b"fixture message" in request[3]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_version_redirects_never_reach_another_origin(status):
    original, redirected = [], []
    with _endpoint(redirected) as target, _endpoint(original, status=status, location=target) as api:
        # A login redirect is not evidence of an old API.
        with pytest.raises(plugin._VersionProbeUnreachable):
            plugin._fetch_hindsight_api_version(api, "fixture-key")
    assert original == [
        ("GET", path, "Bearer fixture-key", b"") for path in ("/v1/version", "/version", "/api/version")
    ]
    assert redirected == []
