"""The disposable Autonomous container runner (tests/oracle_container.py), without a database."""

import re
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests import oracle_container


class _Container:
    """Answers as a container without an OCI identity, and refuses statements matching ``refused``."""

    def __init__(self, refused):
        self.refused = refused
        self.users = set()

    def secret(self, name):
        return name

    def url(self, user, password):
        return user

    def connect(self, user, password):
        return nullcontext(SimpleNamespace(cursor=lambda: self))

    def execute(self, sql):
        if re.match(self.refused, sql):
            raise RuntimeError("refused")
        if match := re.match(r"(CREATE|DROP) USER (\w+)", sql):
            (self.users.add if match[1] == "CREATE" else self.users.remove)(match[2])
        return self

    def fetchone(self):
        return (None,)


@pytest.mark.parametrize("refused", ["ALTER USER", "GRANT CREATE", "GRANT SELECT"])
def test_an_owner_that_could_not_be_set_up_is_dropped(refused):
    pytest.importorskip("oracledb")
    container = _Container(refused)
    with pytest.raises(RuntimeError, match="refused"):
        with oracle_container.disposable_owner(container):
            pass
    assert container.users == set()


@pytest.mark.parametrize(
    ("reason", "expected"), [("Difference: x", AssertionError), ("Missing on Oracle: x", KeyError)]
)
def test_a_known_difference_only_excuses_the_error_it_causes(reason, expected):
    marks = []
    oracle_container._mark(SimpleNamespace(nodeid="tests/t.py::t", add_marker=marks.append), reason)
    [mark] = marks
    assert mark.name == "xfail" and mark.kwargs["strict"] and mark.kwargs["raises"] is expected
