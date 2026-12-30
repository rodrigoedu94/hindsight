import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from adb_canary_stage import _check_drained
from adb_runtime import _runtime_account


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.container = MagicMock()
        self.cursor = self.container.connect.return_value.__enter__.return_value.cursor.return_value
        self.cursor.execute.return_value.fetchall.return_value = [(None,)]
        self.enterContext(patch.dict(sys.modules, {"tests.oracle_container": SimpleNamespace(IDENTITY="identity")}))

    def test_cloud_identity_prevents_ddl(self):
        self.cursor.execute.return_value.fetchall.return_value = [("cloud",)]
        with self.assertRaisesRegex(ValueError, "cloud identity"), _runtime_account(self.container):
            self.fail("unexpected runtime account")
        self.cursor.execute.assert_called_once_with("identity")

    def test_runtime_cleanup_even_after_failed_restore(self):
        self.cursor.execute.return_value.fetchone.side_effect = [(91,), None]
        with self.assertRaisesRegex(RuntimeError, "restore failed"), _runtime_account(self.container) as account:
            raise RuntimeError("restore failed")
        calls = self.cursor.execute.call_args_list
        self.assertEqual(calls[-2].args, (f"DROP USER {account.name} CASCADE",))
        self.assertEqual(calls[-1].kwargs, {"u": account.name, "n": 91})

    def test_unconfirmed_cleanup_fails(self):
        self.cursor.execute.return_value.fetchone.side_effect = [(91,), (1,)]
        with self.assertRaisesRegex(RuntimeError, "remains"), _runtime_account(self.container):
            pass

    def test_each_rollback_precondition_is_required(self):
        for position in range(3):
            self.cursor.execute.return_value.fetchone.side_effect = [(0,)] * position + [(1,)]
            with self.assertRaisesRegex(RuntimeError, "Unsafe application rollback"):
                _check_drained(self.cursor)
