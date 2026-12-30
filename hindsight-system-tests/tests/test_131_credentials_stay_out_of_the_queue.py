"""Credential checks precede queued and direct text retains."""

import asyncio
import json
from collections.abc import Iterator
from uuid import uuid4

import pytest
from hindsight_client import Hindsight
from hindsight_client_api.exceptions import ApiException

from hindsight_system_tests.payloads import consolidation, extracted, fact
from hindsight_system_tests.server import DATABASE_URL, HindsightServer, start_hindsight_server
from hindsight_system_tests.waiting import wait_until_settled

pytestmark = pytest.mark.asyncio

MARKER = "ghp_" + "Z" * 36
REFUSED_VALUES = (MARKER, "A" * 40, "fixture-password", "fixture-bearer", "abc[123]xy")


def _split_conversation(**fields: str) -> list[dict[str, str]]:
    return [
        {**fields, "content": "[" + json.dumps({"role": "user", "content": "ordinary"}) + ","},
        {**fields, "content": json.dumps({"role": "assistant", "content": "abc\n" + MARKER}) + "]"},
    ]


def _refused_requests(text: str):
    document = {"document_id": "agenda", "content": text}
    anonymous = [{"content": "password:"}, {"content": ";fixture-password"}]
    turn = {"role": "user", "content": "abc\n" + MARKER}
    first = json.dumps({"content": "one\u2028two"}, ensure_ascii=False)
    scan = [{"content": first}, {"content": "ordinary " * 10_010 + "password:"}, {"content": ";fixture-password"}]
    empty_id = [
        {"document_id": "\x00", "content": "password:"},
        {"document_id": "\x00", "content": ";fixture-password"},
    ]
    return [
        ([{**document, "content": MARKER}], ["lab"]),
        ([{"content": "page1⟦hs-att:000000000000⟧" + MARKER}], ["lab"]),
        ([{"content": [{"type": "text", "text": "page1"}, {"type": "text", "text": MARKER}]}], ["lab"]),
        ([{**document, "content": "page1\f" + MARKER}], ["lab"]),
        ([*empty_id, document, document], ["lab"]),
        ([{**document, "content": json.dumps(turn)}], ["lab"]),
        ([{**document, "content": json.dumps("abc[123]\n" + MARKER)}], ["lab"]),
        ([{**document, "content": "notes: " + json.dumps(turn)}], ["lab"]),
        ([{**document, "content": 'Monitor 15" notes: ' + json.dumps(turn)}], ["lab"]),
        ([{**document, "content": "postgresql://test:" + "abc[123]xy" + "@db.invalid/test"}], ["lab"]),
        ([{**document, "content": json.dumps(turn, indent=2)}], ["lab"]),
        ([{**document, "content": '{"session":123}\n' + json.dumps(turn)}], ["lab"]),
        ([{**document, "content": first + "\n" + json.dumps(turn)}], ["lab"]),
        ([{**document, "content": first + "\u2028" + json.dumps(turn)}], ["lab"]),
        (scan, ["lab"]),
        ([document], [MARKER]),
        ([{**document, "metadata": {"aws_secret_access_key": "A" * 40}}], ["lab"]),
        ([{**document, "content": 'password=";fixture-password"'}], ["lab"]),
        ([{**document, "content": 'export PROMPT="> " PASSWORD=";fixture-password"'}], ["lab"]),
        ([{**document, "content": r'export PS1="\$ " PASSWORD=";fixture-password"'}], ["lab"]),
        ([{**document, "content": 'export GREETING="Hello "$USER PASSWORD=";fixture-password"'}], ["lab"]),
        ([{**document, "content": 'export GREETING=$USER" " PASSWORD="fixture-password"'}], ["lab"]),
        ([{**document, "content": 'size=15" label=" " PASSWORD="fixture-password"'}], ["lab"]),
        ([{**document, "content": 'export PASSWORD=""fixture-password'}], ["lab"]),
        ([{**document, "content": "export PASSWORD=''fixture-password"}], ["lab"]),
        ([{**document, "content": "凭证为Authorization: Bearer fixture-bearer"}], ["lab"]),
        (anonymous, ["lab"]),
        (_split_conversation(), ["lab"]),
        (_split_conversation(document_id="agenda"), ["lab"]),
        ([*anonymous, {"document_id": "other", "content": "unrelated " * 12_000}], ["lab"]),
    ]


@pytest.fixture(scope="module")
def guarded_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[HindsightServer]:
    database = (
        {"HINDSIGHT_API_DATABASE_BACKEND": "oracle"}
        if DATABASE_URL.startswith("oracle")
        else {"HINDSIGHT_API_DATABASE_SCHEMA": "systest_credentials"}
    )
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("guarded-server") / "server.log",
        extra_env={
            "HINDSIGHT_API_ACCESS_LOG": "true",
            **database,
            "HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION": "hindsight_api.extensions.builtin.credentials:CredentialGuard",
        },
    )
    try:
        yield server
    finally:
        server.stop()
        logs = server.log_path.read_text()
        assert '/memories HTTP/1.1" 422' in logs
        assert not any(value in logs for value in REFUSED_VALUES)


@pytest.mark.parametrize("deferred", [False, True])
async def test_only_the_corrected_request_reaches_the_bank(guarded_server, llm, deferred):
    client = Hindsight(base_url=guarded_server.url)
    bank = f"guard-{uuid4().hex}"
    text = 'The password policy was discussed in Lisbon. Monitor 15" notes: ' + json.dumps(
        {"content": "Digite sua senha:", "notes": "postgresql://localhost:5432\nsupport@example.invalid"}
    )
    operation_id = str(uuid4()) if deferred else None
    try:
        await client.acreate_bank(bank_id=bank)
        await client.banks.update_bank_config(bank, {"updates": {"audit_log_enabled": True}})
        refused = _refused_requests(text)
        for items, tags in refused:
            with pytest.raises(ApiException) as error:
                await client.aretain_batch(
                    bank_id=bank,
                    items=items,
                    document_tags=tags,
                    retain_async=deferred,
                    operation_id=operation_id,
                )
            assert error.value.status == 422
            assert not any(value in str(error.value) for value in REFUSED_VALUES)
            assert (await client.operations.list_operations(bank)).total == 0

        llm.on_step("extract_facts").returns(extracted(fact(text, entities=["Lisbon"])))
        llm.on_step("consolidate").returns(consolidation())
        await client.aretain(
            bank_id=bank, content=text, document_id="agenda", retain_async=deferred, operation_id=operation_id
        )
        await wait_until_settled(client, bank)
        assert (await client.documents.get_document(bank, "agenda")).original_text == text

        expected_events = len(refused) + 1
        for _ in range(50):
            events = await client.audit.list_audit_logs(bank, action="retain")
            if events.total == expected_events:
                break
            await asyncio.sleep(0.1)
        assert len(events.items) == expected_events
        for event in events.items:
            entry = await client.audit.get_audit_log(bank, event.id)
            assert entry.request is None and entry.response is None
            assert not any(value in str(entry) for value in REFUSED_VALUES)
    finally:
        await client.banks.delete_bank(bank)
        await client.aclose()
