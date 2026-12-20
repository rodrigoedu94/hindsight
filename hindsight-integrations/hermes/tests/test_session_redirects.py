"""A session append is acknowledged only by the configured endpoint."""

import threading
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from hindsight_hermes.sessions import SessionLink, SessionOptions


@contextmanager
def _endpoint(requests, *, status=200, location=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            requests.append(
                (
                    self.command,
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
        with pytest.raises(urllib.error.HTTPError) as error:
            link.append([{"id": "1", "role": "user", "content": "fixture message"}], turn_end=True)
        error.value.close()
        assert error.value.code == status
    assert redirected == []
    (request,) = original
    assert request[:2] == ("POST", "Bearer fixture-key")
    assert b"fixture message" in request[2]
