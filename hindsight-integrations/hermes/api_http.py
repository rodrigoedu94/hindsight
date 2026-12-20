"""HTTP requests that must be answered by the configured Hindsight API."""

import urllib.request


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs) -> None:
        # Never let a login page supply a version or acknowledge a session append.
        return None


_opener = urllib.request.build_opener(_RejectRedirects)


def open_request(request: urllib.request.Request, *, api_key: str | None, timeout: float):
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    return _opener.open(request, timeout=timeout)
